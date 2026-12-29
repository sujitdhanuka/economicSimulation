"""Forecast a country's economy up to ten years ahead:  python -m model4.forecast India"""
import argparse
import sys
from dataclasses import fields

import pandas as pd

from ..data import BY_NAME, DataError, load_country, recent
from ..engine.policy import SPENDING_TESTED
from ..models import DEFAULT, MODELS, testing, with_estimates
from . import past_errors
from .forecast import forecast
from .scenarios import LIMITS, PRESETS, Scenario
from .unemployment import forecast_unemployment, policy_effects

MEASURED = ("observed", "user", "calculated")
LARGE = ("population",)


def _number(name, x):
    if pd.isna(x):
        return "-"
    return f"{x / 1e6:,.1f}m" if name in LARGE else f"{x:,.0f}" if name == "gdp_per_head" else f"{x:,.1f}"


def _label(name):
    v = BY_NAME[past_errors.RESULTS[name][0]]
    return f"{v.label}, {v.unit}" if name not in LARGE else v.label


NO_GROWTH_EFFECT = "In this model, trade, government consumption that is paid for and budgets change who spends and who owes, but not growth."


def largest_gap(f, normal):
    """The year in which GDP is furthest from the normal forecast, and by how much in %"""
    gap = 100 * (f.table.gdp_real / normal.table.gdp_real - 1)
    year = int(gap.abs().idxmax())
    return year, gap[year]


def show_policy(country, f, scenario, overrides=None, estimates=False):
    """What the short-term policies do, year by year, with likely ranges"""
    data = load_country(country, with_estimates(country, overrides) if estimates else overrides, until=f.start)
    e = policy_effects(data, f.end - f.start, scenario)
    print("\nShort-term effect of the policies, compared with no policy change. The ranges cover published studies and our own test on past policy changes:")
    def cell(*values):
        middle, low, high = (f"{round(x, 1) + 0.0:+.1f}" for x in values)
        return f"{middle} ({low} to {high})"

    print(pd.DataFrame({"GDP, %": [cell(r.gdp, r.gdp_low, r.gdp_high) for r in e.itertuples()],
                        "unemployment, points": [cell(r.unemployment, r.unemployment_low, r.unemployment_high) for r in e.itertuples()]}, index=e.index + f.start).to_string())
    jobs = forecast_unemployment(data, f.start, f.end - f.start, scenario)
    if jobs is not None:
        year = int((jobs.forecast - jobs.normal).abs().idxmax())
        print(f"Unemployment: {jobs.forecast[year]:.1f}% in {year} instead of {jobs.normal[year]:.1f}%.")
    if scenario.spending and data.code not in SPENDING_TESTED:
        print(f"{f.name} was not among the {len(SPENDING_TESTED)} countries in the spending test, so its effect is less certain.")
    print("No reliable effect on inflation was found, so none is included.")


def show(f, normal, estimates=False):
    print(f"{f.name}: forecast from {f.start} to {f.end}\n")
    if estimates:
        print(f"The {f.start} values are IMF estimates, published on {recent.dates()['published']}, not measured. The ranges don't include doubts about them.\n")
    middle, low, high = f.growth()
    print(f"GDP growth, average per year: {middle:.1f}%, 80% range " + (f"{low:.1f}% to {high:.1f}%" if pd.notna(low) else "not available (too few past forecasts to learn from)"))
    if len(f.models) > 1:
        years = f.end - f.start
        print("By model: " + ", ".join(f"{MODELS[m][0].lower()} {100 * ((t.gdp_real[f.end] / t.gdp_real[f.start]) ** (1 / years) - 1):.1f}%" for m, t in f.models.items()))
    if f.actual is not None and f.end in f.actual.index:
        print(f"What really happened: {100 * ((f.actual.gdp_real[f.end] / f.actual.gdp_real[f.start]) ** (1 / (f.end - f.start)) - 1):.1f}%")
    half = f.start + (f.end - f.start) // 2
    rows = {}
    for n in past_errors.RESULTS:
        if n == "gdp_real":
            continue
        span = "-" if pd.isna(f.low[n][f.end]) else f"{_number(n, f.low[n][f.end])} to {_number(n, f.high[n][f.end])}"
        row = {str(f.start): _number(n, f.table[n][f.start])}
        if half > f.start:
            row[str(half)] = _number(n, f.table[n][half])
        row |= {str(f.end): _number(n, f.table[n][f.end]), f"80% range in {f.end}": span}
        if normal is not None:
            row["without the change"] = _number(n, normal.table[n][f.end])
        if f.actual is not None and f.end in f.actual.index:
            row[f"actual {f.end}"] = _number(n, f.actual[n][f.end])
        rows[_label(n)] = row
    print("\n" + pd.DataFrame.from_dict(rows, orient="index").to_string())
    if pd.notna(f.official_population):
        print(f"\nThe World Bank projects a population of {f.official_population / 1e6:,.1f}m in {f.end}.")
    if normal is not None:
        gain = 100 * (f.table.gdp_real[f.end] / normal.table.gdp_real[f.end] - 1)
        year, gap = largest_gap(f, normal)
        print(f"\nGDP compared with the normal forecast: {gain:+.1f}% in {f.end}, and at most {gap:+.1f}% (in {year}). {NO_GROWTH_EFFECT}"
              "\nThe ranges don't include doubts about the effect of the change itself.")
    guessed = [_label(n) for n, (source, _) in past_errors.RESULTS.items() if f.quality[source] not in MEASURED]
    if guessed:
        print(f"\nNo measured {f.start} value, so these start from estimates and are less certain than their ranges show: " + "; ".join(guessed))


def compare_presets(a):
    normal = forecast(a.country, a.start, a.years, a.data, models=a.models, estimates=a.latest)
    rows = {"normal forecast": (normal, "")}
    rows |= {name: (forecast(a.country, a.start, a.years, a.data, s, a.models, estimates=a.latest), text) for name, (text, s) in PRESETS.items()}
    print(f"{normal.name}: what-if scenarios, {normal.start} to {normal.end}\n")
    out = {}
    for name, (f, text) in rows.items():
        end = f.table.loc[f.end]
        out[name] = {"growth %/year": f.growth()[0], "GDP vs normal %": 100 * (end.gdp_real / normal.table.gdp_real[f.end] - 1), "largest gap %": largest_gap(f, normal)[1], "consumption": end.household_consumption,
                     "investment": end.fixed_investment, "exports": end.exports, "government debt": end.government_debt, "inflation %": end.inflation}
    print(pd.DataFrame.from_dict(out, orient="index").round(1).add(0.0).to_string())
    print(f"\nConsumption, investment, exports and debt are in % of GDP in {normal.end}. {NO_GROWTH_EFFECT}\n")
    for name, (text, _) in PRESETS.items():
        print(f"  {name:<16} {text}")


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.forecast", description=__doc__)
    parser.add_argument("country", nargs="?", help="name or three-letter code")
    parser.add_argument("--years", type=int, default=past_errors.YEARS, help="1 to 10")
    parser.add_argument("--from", dest="start", type=int, metavar="YEAR", help="forecast from an earlier year, using only what was known then, and show what happened")
    parser.add_argument("--latest", action="store_true", help="start from the IMF's estimates for this year instead of the last measured year")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT), help=f"one or more of {', '.join(MODELS)}. The forecast is their average")
    parser.add_argument("--scenario", action="append", choices=PRESETS, default=[], help="a ready-made what-if. Repeat to combine several")
    parser.add_argument("--compare", action="store_true", help="show all ready-made scenarios side by side")
    parser.add_argument("--data", metavar="FILE", help="CSV with your own values: year,variable,value,note")
    parser.add_argument("--export", metavar="FILE", help="save the yearly forecast and ranges to a CSV")
    parser.add_argument("--check", action="store_true", help="show how often reality fell inside the 80%% ranges")
    changes = parser.add_argument_group("your own what-if", "changes compared with the normal forecast, such as --investment 5")
    units = {"productivity": "points of growth a year", "investment": "points of GDP", "government": "consumption, points of GDP", "budget": "balance, points of GDP",
             "schooling": "%% faster", "trade": "%% a year faster", "world": "growth in the first two years, points", "oil": "price, %%",
             "spending": "extra government spending paid for by borrowing, points of GDP", "rate": "central bank interest rate in the first year, points"}
    for f in fields(Scenario):
        changes.add_argument(f"--{f.name}", type=float, default=0.0, metavar="X", help=f"{units[f.name]}, {LIMITS[f.name][0]} to {LIMITS[f.name][1]}")
    a = parser.parse_args()

    if a.check:
        testing.show_coverage(a.models)
        return
    if not a.country:
        parser.error("give a country, or use --check")
    if a.compare:
        compare_presets(a)
        return
    scenario = Scenario(**{f.name: getattr(a, f.name) for f in fields(Scenario)})
    for name in a.scenario:
        scenario += PRESETS[name][1]
    result = forecast(a.country, a.start, a.years, a.data, scenario, a.models, estimates=a.latest)
    show(result, forecast(a.country, a.start, a.years, a.data, models=a.models, estimates=a.latest) if scenario != Scenario() else None, a.latest)
    if scenario.spending or scenario.rate:
        show_policy(a.country, result, scenario, a.data, a.latest)
    if a.export:
        pd.concat([result.table, result.low.add_suffix("_low"), result.high.add_suffix("_high")], axis=1).to_csv(a.export)
        print("\nSaved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
