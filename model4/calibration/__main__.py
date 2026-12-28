"""Measure or improve the model's accuracy:  python -m model4.calibration"""
import argparse
import sys

from ..data import DataError, sources
from .accuracy import errors, summary
from .fitting import fit
from .groups import FINAL_TEST


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.calibration", description=__doc__)
    parser.add_argument("country", nargs="?", help="show the errors for one country instead of the 36 test countries")
    parser.add_argument("--fit", action="store_true", help="look for better settings, using results up to 2005 (takes a few minutes)")
    parser.add_argument("--export", metavar="FILE", help="save the errors of every run to a CSV")
    a = parser.parse_args()
    if a.fit:
        print(fit().round(4).to_string())
        print("\nSuggestions are not applied. To use one, change the default in engine/growth.py, then run this command without --fit.")
        return
    if a.country:
        code, name = sources.find_country(a.country)
        table = errors([code])
        if table.empty:
            raise DataError(f"There isn't enough measured data to test {name}")
        table = table[table.end - table.start == 18]
        print(f"{name}: errors after 18 years, from start years {', '.join(map(str, sorted(table.start.unique())))}\n")
        print(summary(table).drop(columns=["typical error", "typical guess"]).round(2).to_string())
    else:
        table = errors(FINAL_TEST)
        for years in (18, 48):
            print(f"\n{len(FINAL_TEST)} test countries, errors after {years} years\n")
            print(summary(table[table.end - table.start == years]).round(2).to_string())
    print("\nThe guess: past growth continues for GDP, and nothing changes for everything else.")
    if a.export:
        table.to_csv(a.export, index=False)
        print("Saved", a.export)


if __name__ == "__main__":
    try:
        main()
    except DataError as error:
        sys.exit(f"Error: {error}")
