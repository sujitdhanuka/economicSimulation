"""Would the small economy make model 4's forecast better?  python -m model5.forecast_test

The rules were fixed before the first result was seen:
- Forecasts of GDP growth, inflation and unemployment for 1 to 5 years from 1995, 2000 ... 2020, knowing nothing later.
- Three behaviours, and the weight of the small economy in the average, are chosen on a third of the training countries only.
- The result is counted in the 36 countries that model 4 also keeps apart for its final test.
- It is used only if the average with it misses by less than model 4 alone in at least 90% of random draws of those countries,
  for GDP and inflation together. Unemployment is compared in the same way with "it stays where it is", which is model 4's forecast.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model4.calibration.groups import FINAL_TEST, TRAINING
from model4.data import DataError, load_country
from model4.forecast.past_errors import from_scale, to_scale
from model4.models.panel import NAMES

from .countries import MEASURED, Tuned, balanced, run_country, start_values, yearly_forecast
from .experiments import pool

STARTS = (1995, 2000, 2005, 2010, 2015, 2020)
AHEAD, RUNS, HOUSEHOLDS = 5, 4, 500
WEIGHTS = (0.0, 0.15, 0.33, 0.5)
PASS = 0.9
FOLDER = Path(__file__).parent
FILE, SUMMARY = FOLDER / "forecast_test.csv", FOLDER / "forecast_test.json"
SOME = [c for i, c in enumerate(sorted(TRAINING)) if i % 3 == 0]  # a third of the training countries, to choose with
CANDIDATES = [Tuned(r, c, m) for r, c, m in ((0.5, 0.02, 0.1), (0.2, 0.02, 0.1), (0.8, 0.02, 0.1), (0.5, 0.005, 0.1), (0.5, 0.06, 0.1), (0.5, 0.02, 0.03), (0.5, 0.02, 0.4))]


def case(job):
    """Forecasts and reality for one country and start year: a row for each year ahead"""
    code, start, tuned = job
    try:
        begin = start_values(code, start, tuned, HOUSEHOLDS)
    except (DataError, KeyError):
        return []
    settings = balanced(begin.settings, 150, 1)
    ours = np.mean([yearly_forecast(run_country((begin, seed, AHEAD, tuned, settings))[0]) for seed in range(RUNS)], axis=0)
    full = load_country(code)
    v, q = full.values, full.quality
    real = lambda n, y: float(v[n].get(y, np.nan)) if y in v.index and q[n].get(y) in MEASURED else np.nan
    saved = np.load(Path(__file__).parents[1] / "model4" / "models" / "past_errors.npz")
    miss = np.full((AHEAD, len(NAMES)), np.nan)
    if code in saved["countries"]:  # reality minus model 4's standard forecast: the average of the economic model and boosted trees
        models = [list(saved["models"]).index(m) for m in ("economic", "boosted")]
        miss = saved["errors"][models, list(saved["countries"]).index(code), list(saved["starts"]).index(start), :AHEAD].astype(float).mean(axis=0)
    past = 100 * np.log(v.gdp_real[start] / v.gdp_real[start - 5]) / 5
    rows, level = [], np.cumsum(ours[:, 0])
    for h in range(1, AHEAD + 1):
        y = start + h
        gdp = 100 * np.log(real("gdp_real", y) / v.gdp_real[start])
        prices = real("inflation", y)
        rows.append(dict(country=code, start=start, ahead=h, gdp=gdp, gdp_abm=level[h - 1], gdp_model4=gdp - 100 * miss[h - 1, NAMES.index("gdp_real")], gdp_same=past * h,
                         inflation=prices, inflation_abm=ours[h - 1, 1], inflation_model4=float(from_scale("inflation", to_scale("inflation", prices) - miss[h - 1, NAMES.index("inflation")])),
                         inflation_same=real("inflation", start),
                         unemployment=real("unemployment", y), unemployment_abm=ours[h - 1, 2], unemployment_model4=real("unemployment", start), unemployment_same=real("unemployment", start)))
    return rows


def run(countries, starts, tuned):
    jobs = [(c, s, tuned) for c in countries for s in starts]
    return pd.DataFrame([row for rows in pool().map(case, jobs, chunksize=1) for row in rows])


def misses(table, name, weight=None, other="model4"):
    """Average miss for each country, on model 4's scale. GDP misses are divided by the years ahead. Only cases that all forecasts cover"""
    t = table.dropna(subset=[name, f"{name}_abm", f"{name}_model4", f"{name}_same"])
    scale = (lambda x: x / t.ahead) if name == "gdp" else (lambda x: pd.Series(100 * to_scale("inflation", x), x.index)) if name == "inflation" else (lambda x: x)
    guess = scale(t[f"{name}_{other}"]) if weight is None else (1 - weight) * scale(t[f"{name}_model4"]) + weight * scale(t[f"{name}_abm"])
    return (guess - scale(t[name])).abs().groupby(t.country).mean()


def score(table, weight, names):
    """Miss of the average compared with model 4 alone (1 = the same), by country"""
    return sum(misses(table, n, weight) / misses(table, n).mean() for n in names) / len(names)


def draws(table, weight, names, count=4000):
    """Part of random draws of countries in which the average with the small economy misses by less"""
    gain = (score(table, 0.0, names) - score(table, weight, names)).dropna().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(gain), (count, len(gain)))
    return float((gain[pick].mean(axis=1) > 0).mean())


def tune():
    """Try each set of behaviours on a third of the training countries"""
    for t in CANDIDATES:
        table = run(SOME, (2000, 2010, 2015), t)
        alone = {n: misses(table, n, other="abm").mean() / misses(table, n).mean() for n in ("gdp", "inflation", "unemployment")}
        print(t, {k: round(x, 3) for k, x in alone.items()}, "together", round(sum(alone.values()) / 3, 3), flush=True)


def report(table):
    train, final = table[table.country.isin(TRAINING)], table[table.country.isin(FINAL_TEST)]
    out = dict(countries=int(final.dropna(subset=["gdp", "gdp_model4"]).country.nunique()), cases=int(len(final.dropna(subset=["gdp", "gdp_model4"])) / AHEAD), results={}, tests={})
    for n in ("gdp", "inflation", "unemployment"):
        out["results"][n] = {k: round(float(misses(final, n, other=k).mean()), 3) for k in ("abm", "model4", "same")}
    for title, names in (("GDP and inflation", ("gdp", "inflation")), ("Unemployment", ("unemployment",))):
        weight = min(WEIGHTS[1:], key=lambda w: score(train, w, names).mean())
        chance = draws(final, weight, names)
        out["tests"][title] = dict(weight=weight, training=round(float(score(train, weight, names).mean()), 3), final=round(float(score(final, weight, names).mean()), 3), better=round(chance, 3), passed=chance >= PASS)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m model5.forecast_test", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true", help="try the behaviours on training countries")
    parser.add_argument("--rebuild", action="store_true", help="make all forecasts again, about 20 minutes. Otherwise the saved ones are used")
    a = parser.parse_args()
    if a.tune:
        tune()
    else:
        if a.rebuild or not FILE.exists():
            run([*SOME, *sorted(FINAL_TEST)], STARTS, Tuned()).round(4).to_csv(FILE, index=False)
        found = report(pd.read_csv(FILE))
        SUMMARY.write_text(json.dumps(found, indent=1))
        print(json.dumps(found, indent=1))
