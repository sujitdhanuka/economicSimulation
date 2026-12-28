"""Simulate with chosen models, training years and number of runs:  python -m model4.models India --train 1975 2000"""
import argparse
import sys

import numpy as np
import pandas as pd

from ..data import BY_NAME, DataError, load_country
from ..engine.history import actual_values
from ..forecast.past_errors import RESULTS
from . import DEFAULT, MODELS, simulate_future, simulate_past, testing


def _number(x):
    return "-" if not np.isfinite(x) else f"{x / 1e6:,.1f}m" if abs(x) >= 1e6 else f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.1f}"


def _show(simulation, actual=None):
    end, rows = simulation.end, {}
    for name, (source, _) in RESULTS.items():
        if name == "gdp_real":
            continue
        v = BY_NAME[source]
        row = {str(simulation.start): _number(simulation.table[name][simulation.start])}
        if actual is not None:
            row[f"actual {end}"] = _number(actual[name][end])
        row[f"simulated {end}"] = _number(simulation.table[name][end])
        row["80% range"] = f"{_number(simulation.low[name][end])} to {_number(simulation.high[name][end])}"
        rows[f"{v.label}, {v.unit}"[:48]] = row
    print(pd.DataFrame(rows).T.to_string())


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.models", description=__doc__)
    parser.add_argument("country", nargs="?")
    parser.add_argument("--train", nargs=2, type=int, metavar=("FIRST", "LAST"), help="training years. The years after them are simulated and compared with reality. Without this: a forecast")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT), help=f"one or more of {', '.join(MODELS)}. The result is their average")
    parser.add_argument("--runs", type=int, default=500, help="number of simulated futures")
    parser.add_argument("--guided", action="store_true", help="use the actual world growth and oil price")
    parser.add_argument("--export", metavar="FILE", help="save every year to a CSV")
    parser.add_argument("--check", action="store_true", help="show how often the 80%% ranges were right for these models")
    parser.add_argument("--rebuild", action="store_true", help="measure the errors of all models again (about 6 minutes)")
    a = parser.parse_args()
    if a.rebuild:
        testing.rebuild()
        print("Saved the past errors of all models")
        return
    if a.check:
        inside, cases = testing.coverage(a.models)
        table = pd.DataFrame({f"{h} years": 100 * inside[h - 1] / np.maximum(cases[h - 1], 1) for h in (1, 5, 10, 20, 30, 40)}, index=list(RESULTS))
        print("Reality inside the 80% range, in %. Each country is tested with ranges made from the others\n\n" + table.round().to_string())
        print(f"\nAll together: {100 * inside.sum() / cases.sum():.0f}%")
        return
    if not a.country:
        parser.error("give a country")
    if a.guided and not a.train:
        parser.error("--guided needs --train, because the future of the world economy is not known")
    data = load_country(a.country)
    if a.train:
        s = simulate_past(a.country, *a.train, models=a.models, runs=a.runs, guided=a.guided)
        actual = actual_values(data.values)
        print(f"{data.name}: trained on {a.train[0]}-{a.train[1]}, simulated {s.start}-{s.end} with {a.runs} runs\n")
        real = data.values.gdp_real
        print(f"GDP growth per year: actual {100 * ((real[s.end] / real[s.start]) ** (1 / (s.end - s.start)) - 1):.1f}%", end=", ")
    else:
        s, actual = simulate_future(a.country, models=a.models, runs=a.runs), None
        print(f"{data.name}: forecast {s.start}-{s.end} with {a.runs} runs\n\nGDP growth per year:", end=" ")
    print(f"simulated {s.growth():.1f}%, 80% range {s.growth(s.low):.1f}% to {s.growth(s.high):.1f}%")
    if len(s.models) > 1:
        print("By model: " + ", ".join(f"{MODELS[m][0].lower()} {s.growth(t):.1f}%" for m, t in s.models.items()))
    print()
    _show(s, actual)
    if a.export:
        parts = {"simulated": s.table, "low": s.low, "high": s.high, **{f"model {m}": t for m, t in s.models.items()}, **{f"run {i + 1}": pd.DataFrame(r, s.table.index, s.table.columns) for i, r in enumerate(s.runs)}}
        if actual is not None:
            parts["actual"] = actual[list(RESULTS)].loc[s.start:s.end]
        pd.concat(parts, names=["line", "year"]).to_csv(a.export)
        print("\nSaved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
