"""Show a country's starting data:  python -m model4.data India 1975"""
import argparse
import sys

import pandas as pd

from . import sources
from .country import DataError, load_country
from .variables import VARIABLES


def _number(x):
    return "-" if pd.isna(x) else f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.data", description=__doc__)
    parser.add_argument("country", nargs="?", help="name or three-letter code; leave out to use only your own data")
    parser.add_argument("year", nargs="?", type=int)
    parser.add_argument("--data", metavar="FILE", help="CSV with your own values: year,variable,value,note")
    parser.add_argument("--export", metavar="FILE", help="save every year to a CSV")
    parser.add_argument("--refresh", action="store_true", help="download the data again")
    parser.add_argument("--variables", action="store_true", help="list the variable names you can use")
    parser.add_argument("--download-all", action="store_true", help="save every country for offline use (several minutes; with --refresh also those already saved)")
    a = parser.parse_args()
    if a.download_all:
        failed = sources.download_all(a.refresh)
        for code, reason in failed.items():
            print(f"{code}: {reason}")
        print("All countries are saved" if not failed else f"{len(failed)} countries could not be saved")
        return
    if a.variables:
        for v in VARIABLES:
            print(f"{v.name:<26}{v.label} ({v.unit})")
        return
    if a.country and a.country.isdigit() and a.year is None:
        a.country, a.year = None, int(a.country)
    if a.year is None or not (a.country or a.data):
        parser.error("give a country and a year, or --data and a year")
    data = load_country(a.country, a.data, a.refresh)
    start = data.starting_point(a.year)
    print(f"{data.name}, {a.year}" + (f"  (downloaded {data.downloaded})" if data.downloaded else ""))
    for block, rows in start.groupby("block", sort=False):
        print(f"\n{block}")
        for r in rows.itertuples():
            mark = " " if r.quality in ("observed", "user", "calculated") else "*"
            print(f" {mark} {r.label:<42.42}{_number(r.value):>20}  {r.unit:<32.32}{r.quality:<13}{r.note}")
    print("\n* not measured directly for this year\n" + ", ".join(f"{n} {q}" for q, n in start.quality.value_counts().items()))
    for w in data.warnings(a.year):
        print("Note:", w)
    if a.export:
        data.to_csv(a.export)
        print("Saved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
