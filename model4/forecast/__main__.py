"""Forecast a country's economy up to ten years ahead:  python -m model4.forecast India"""
import argparse
import sys
from dataclasses import fields

import pandas as pd

from ..data import BY_NAME, DataError
from . import past_errors
from .forecast import forecast
from .ranges import coverage, check_unseen
from .scenarios import LIMITS, PRESETS, Scenario

MEASURED = ("observed", "user", "calculated")
LARGE = ("population",)


def _number(name, x):
    if pd.isna(x):
        return "-"
    return f"{x / 1e6:,.1f}m" if name in LARGE else f"{x:,.0f}" if name == "gdp_per_head" else f"{x:,.1f}"


def _label(name):
    v = BY_NAME[past_errors.RESULTS[name][0]]
    return f"{v.label}, {v.unit}" if name not in LARGE else v.label


NO_GROWTH_EFFECT = "In this model, trade, government spending and budgets change who spends and who owes, but not growth."


def largest_gap(f, normal):
    """The year in which GDP is furthest from the normal forecast, and by how much in %"""
    gap = 100 * (f.table.gdp_real / normal.table.gdp_real - 1)
    year = int(gap.abs().idxmax())
    return year, gap[year]


def show(f, normal):
    print(f"{f.name}: forecast from {f.start} to {f.end}\n")
    middle, low, high = f.growth()
    print(f"GDP growth, average per year: {middle:.1f}%, 80% range " + (f"{low:.1f}% to {high:.1f}%" if pd.notna(low) else "not available (too few past forecasts to learn from)"))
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
    normal = forecast(a.country, a.start, a.years, a.data)
    rows = {"normal forecast": (normal, "")}
    rows |= {name: (forecast(a.country, a.start, a.years, a.data, s), text) for name, (text, s) in PRESETS.items()}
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
    parser.add_argument("--scenario", action="append", choices=PRESETS, default=[], help="a ready-made what-if. Repeat to combine several")
    parser.add_argument("--compare", action="store_true", help="show all ready-made scenarios side by side")
    parser.add_argument("--data", metavar="FILE", help="CSV with your own values: year,variable,value,note")
    parser.add_argument("--export", metavar="FILE", help="save the yearly forecast and ranges to a CSV")
    parser.add_argument("--check", action="store_true", help="show how often reality fell inside the 80%% ranges")
    parser.add_argument("--rebuild", action="store_true", help="repeat all past forecasts behind the ranges, after changing the model (takes several minutes)")
    changes = parser.add_argument_group("your own what-if", "changes compared with the normal forecast, such as --investment 5")
    units = {"productivity": "points of growth a year", "investment": "points of GDP", "government": "consumption, points of GDP", "budget": "balance, points of GDP",
             "schooling": "%% faster", "trade": "%% a year faster", "world": "growth in the first two years, points", "oil": "price, %%"}
    for f in fields(Scenario):
        changes.add_argument(f"--{f.name}", type=float, default=0.0, metavar="X", help=f"{units[f.name]}, {LIMITS[f.name][0]} to {LIMITS[f.name][1]}")
    a = parser.parse_args()

    if a.rebuild:
        from ..calibration.groups import FINAL_TEST, TRAINING
        past_errors.save(past_errors.collect(TRAINING + FINAL_TEST))
        print("Saved", past_errors.FILE)
    if a.check:
        errors = past_errors.load()
        for text, until in (("Every country tested with ranges made from the other countries", None), ("The same, using only errors known by 2010 for forecasts made in 2010 or later", 2010)):
            print(f"\n{text}. Reality inside the 80% range, in %\n")
            print(coverage(check_unseen(errors, until)).round(0).to_string(na_rep="-"))
    if a.rebuild or a.check:
        return
    if not a.country:
        parser.error("give a country, or use --check or --rebuild")
    if a.compare:
        compare_presets(a)
        return
    scenario = Scenario(**{f.name: getattr(a, f.name) for f in fields(Scenario)})
    for name in a.scenario:
        scenario += PRESETS[name][1]
    result = forecast(a.country, a.start, a.years, a.data, scenario)
    show(result, forecast(a.country, a.start, a.years, a.data) if scenario != Scenario() else None)
    if a.export:
        pd.concat([result.table, result.low.add_suffix("_low"), result.high.add_suffix("_high")], axis=1).to_csv(a.export)
        print("\nSaved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
