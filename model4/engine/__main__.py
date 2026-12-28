"""Simulate a country's past and compare it with reality:  python -m model4.engine India 1975"""
import argparse
import sys

import pandas as pd

from ..data import BY_NAME, DataError
from .economy import balance_sheets
from .growth import INPUTS
from .history import ECONOMY, compare

MEASURED = ("observed", "user", "calculated")


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.engine", description=__doc__)
    parser.add_argument("country", help="name or three-letter code")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int, nargs="?", help="the latest year with data if left out")
    parser.add_argument("--data", metavar="FILE", help="CSV with your own values: year,variable,value,note")
    parser.add_argument("--export", metavar="FILE", help="save the yearly results of every run to a CSV")
    a = parser.parse_args()
    c = compare(a.country, a.start, a.end, a.data)

    print(f"{c.name}, {c.start} to {c.end}\n")
    print("  blind     knows nothing after the start year\n  guided    also knows the actual path of world growth and the oil price\n  inputs    is given the actual investment, workers and skills")
    if c.baseline is not None:
        print("  baseline  GDP keeps growing at its past rate")
    gdp = c.gdp()
    step = max((c.end - c.start) // 5, 1)
    years = sorted({*range(c.start, c.end + 1, step), c.end})
    print(f"\nReal GDP, {c.start} = 100\n" + gdp.loc[years].round(0).astype(int).to_string())
    print("\nAverage GDP growth, % per year\n" + c.growth().round(2).to_string())
    print("\nWhere growth came from, percentage points per year\n" + c.sources_of_growth().round(2).to_string())
    columns = ["gdp_per_head", "population", "working_age_share", "fertility", "life_expectancy", "investment_share", "skills"]
    end = {"actual": c.actual.loc[c.end, columns], "blind": c.blind.loc[c.end, columns]}
    print(f"\nIn {c.end}\n{'':<20}{'actual':>16}{'blind':>16}")
    for n in columns:
        print(f"{n:<20}" + "".join(f"{end[k][n]:>16,.{0 if n in ('gdp_per_head', 'population') else 2}f}" for k in end))
    table = c.economy().astype(float).round(1)
    print(f"\nThe economy, % of GDP (jobs in % of jobs, inflation and lending rate in % per year)\n" + table.to_string(na_rep="-"))
    print(f"\nWho owns and owes what in {c.end}, blind run, % of GDP\n" + balance_sheets(c.blind.loc[c.end]).round(1).add(0.0).to_string())
    print(f"\nLargest imbalance in the accounts: {c.largest_imbalance():.6f}% of GDP")
    guessed = [BY_NAME[n].label for n in dict.fromkeys(INPUTS + ECONOMY) if c.quality[n] not in MEASURED]
    if guessed:
        print(f"\nNote: no measured {c.start} value for: " + ", ".join(guessed) + ". The blind run used estimates.")
    for warning in c.warnings:
        print("Note:", warning)
    if a.export:
        runs = {"actual": c.actual, "blind": c.blind, "guided": c.guided, "inputs": c.inputs}
        tables = [t.assign(run=name).set_index("run", append=True) for name, t in runs.items()]
        pd.concat(tables).to_csv(a.export)
        print("Saved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
