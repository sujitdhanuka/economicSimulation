"""Show a country's starting data:  python -m model4.data India 1975"""
import argparse
import sys

import pandas as pd

from . import recent, sources
from .country import DataError, load_country
from .variables import VARIABLES


def _number(x):
    return "-" if pd.isna(x) else f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def show_latest(country, export=None):
    dates = recent.dates()
    if not country:
        print(f"Saved on {dates['downloaded']}. The IMF published its outlook on {dates['published']}. Add a country to see its figures")
        return
    code, name = sources.find_country(country)
    table, actual = recent.outlook(code)
    year = recent.this_year()
    print(f"{name}: IMF, {dates['published']}. " + (f"Measured up to {actual}, later years are estimates\n" if actual else "The IMF doesn't say which years were measured\n"))
    shown = [n for n in recent.OUTLOOK if n not in recent.HIDDEN]
    rows = {f"{recent.OUTLOOK[n][1]}, {recent.OUTLOOK[n][2]}": [_number(table[n].get(y)) for y in range(year - 2, year + 2)] for n in shown}
    print(pd.DataFrame.from_dict(rows, orient="index", columns=range(year - 2, year + 2)).to_string())
    quarters = recent.quarters(code)
    print("\nBy quarter\n" if len(quarters) else "\nNo quarterly figures")
    if len(quarters):
        last = quarters.tail(8)
        print(pd.DataFrame({q: [_number(x) for x in last.loc[q]] for q in last.index}, index=[", ".join(recent.QUARTERLY[n]) for n in last]).to_string())
        if export:
            quarters.to_csv(export)
            print("\nSaved all quarters in", export)


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.data", description=__doc__)
    parser.add_argument("country", nargs="?", help="name or three-letter code; leave out to use only your own data")
    parser.add_argument("year", nargs="?", type=int)
    parser.add_argument("--data", metavar="FILE", help="CSV with your own values: year,variable,value,note")
    parser.add_argument("--export", metavar="FILE", help="save every year to a CSV")
    parser.add_argument("--refresh", action="store_true", help="download the data again")
    parser.add_argument("--variables", action="store_true", help="list the variable names you can use")
    parser.add_argument("--download-all", action="store_true", help="save every country for offline use (several minutes; with --refresh also those already saved)")
    parser.add_argument("--latest", action="store_true", help="show the IMF's newest yearly and quarterly figures (with --refresh: download them again, for all countries)")
    a = parser.parse_args()
    if a.latest:
        if a.refresh:
            recent.download()
        show_latest(a.country, a.export)
        return
    if a.download_all:
        if a.refresh:
            recent.download()
        recent.dates()  # downloads the newest figures if they are not saved yet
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
