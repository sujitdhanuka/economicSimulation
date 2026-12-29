"""Test the short-term policy effects on past policy changes:  python -m model4.calibration.policy

Needs two files that are not part of this project, because their owners publish them. Save them in model4/data/cache/evidence:
  fiscal.xlsx  Adler, Allen, Ganelli and Leigh (2024), IMF Working Paper 24/210, "Link to data for this title" on its page at imf.org
  rates.xlsx   Choi, Willems and Yoo (2024), "Monetary policy shock data" on the page of
               "Revisiting the monetary transmission mechanism through an industry-level differential approach" at bankofengland.co.uk
Reading them needs the package openpyxl.

How the test works. After each policy change, the change in GDP and unemployment is compared with the same country's usual growth and with
other countries in the same year. The size of the effect is estimated on four fifths of the countries and used to predict the rest. A policy
passes if that beats "no effect" in at least 90% of random draws of countries, with the expected sign. GDP and unemployment are scored
together, because in the model one change in demand drives both.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from ..data import DataError, sources
from ..engine.policy import RATE, SPENDING, jobs_effect

FOLDER = sources.CACHE / "evidence"
YEARS_AFTER = 5
PASS = 0.9
TAX_SHAPE = (0.5, 0.8, 1, 1, 0.8, 0.6)  # studies find that taxes work more slowly than spending
LARGEST_RATE = 5  # points. Larger surprises come from currency crises
OTHER_NAMES = {"Czech Republic": "CZE", "Macao SAR": "MAC", "Micronesia": "FSM", "Turkey": "TUR", "Vietnam": "VNM"}


def read_fiscal(path):
    """The tables stand side by side on the sheets, so every row is searched for: country code, year, total, tax, spending"""
    found = {}
    for sheet in pd.read_excel(path, sheet_name=None, header=None).values():
        for row in sheet.itertuples(index=False):
            cells = [c for c in row if pd.notna(c)]
            for i in range(len(cells) - 4):
                code, year, *amounts = cells[i:i + 5]
                if isinstance(code, str) and len(code.strip()) == 3 and all(isinstance(x, (int, float)) for x in (year, *amounts)):
                    found[code.strip(), int(year)] = amounts[1:]
    table = pd.DataFrame.from_dict(found, orient="index", columns=["tax", "spending"])
    table.index = pd.MultiIndex.from_tuples(table.index, names=["country", "year"])
    return table.astype(float)


def read_rates(path):
    table = pd.read_excel(path, sheet_name="data_CWY_annual").dropna(subset=["MPS"])
    names = sources.countries().set_index("name").code.to_dict() | OTHER_NAMES
    wide = table.assign(code=table.country.map(names)).dropna(subset=["code"]).pivot_table(index="year", columns="code", values="MPS")
    wide = wide.where(wide.abs() < LARGEST_RATE)
    return wide.loc[:, wide.notna().sum() >= 10]


def _panel():
    data = {f.stem: sources.country_series(f.stem)[0][["gdp_real", "unemployment"]] for f in sorted((sources.CACHE / "countries").glob("*.csv"))}
    data = pd.concat(data, names=["country", "year"])
    return 100 * np.log(data.gdp_real.unstack(0)), data.unemployment.unstack(0)


def _follow_up(result, changes, first, last):
    """For each policy and country: how the result moved after a change, by years since. Row = year, columns = (moved together, size of the change)"""
    names, out = list(changes), {}
    countries = [c for c in changes[names[0]] if c in result]
    for h in range(YEARS_AFTER + 1):
        parts = []
        for c in countries:
            growth = result[c].diff()
            x = {"after": result[c].shift(-h) - result[c].shift(1), "growth1": growth.shift(1), "growth2": growth.shift(2)}
            for n in names:
                move = changes[n][c].reindex(result.index)
                # earlier moves, and later ones up to the year looked at, are held constant
                x |= {n: move} | {f"{n}{j}": move.shift(j) for j in (*range(-h, 0), 1, 2)}
            parts.append(pd.DataFrame(x).assign(country=c, year=result.index).query("@first <= year <= @last"))
        table = pd.concat(parts, ignore_index=True).dropna()
        columns = [c for c in table if c not in ("country", "year")]
        for _ in range(30):  # take off each country's and each year's average
            for by in ("country", "year"):
                table[columns] -= table.groupby(by)[columns].transform("mean")
        for n in names:
            others = table[[c for c in columns if c not in ("after", n)]].to_numpy()
            y, x = (v - others @ np.linalg.lstsq(others, v, rcond=None)[0] for v in (table["after"].to_numpy(), table[n].to_numpy()))
            for c, rows in table.groupby("country").indices.items():
                out.setdefault((n, c), np.zeros((YEARS_AFTER + 1, 2)))[h] = np.array([x[rows] @ y[rows], x[rows] @ x[rows]]) / y.var()
    return out


def test(name, shape, sign, gdp, unemployment, seed=0):
    """name: the policy in the results of _follow_up. sign: of the effect on GDP"""
    group = sources.countries().set_index("code").income_group.to_dict()
    shape = np.array(shape[:YEARS_AFTER + 1], float)
    moved, size = [], []
    for (n, c), g in gdp.items():
        if n != name:
            continue
        u = unemployment.get((n, c), np.zeros_like(g))
        jobs = -jobs_effect(group.get(c)) * shape
        moved.append(shape @ g[:, 0] + jobs @ u[:, 0])
        size.append(shape ** 2 @ g[:, 1] + jobs ** 2 @ u[:, 1])
    moved, size, random, repeats = np.array(moved), np.array(size), np.random.default_rng(seed), 100
    gain = np.zeros(len(moved))
    for _ in range(repeats):
        order = random.permutation(len(moved))
        for fold in range(5):
            out = order[fold::5]
            kept = np.setdiff1d(order, out)
            effect = moved[kept].sum() / size[kept].sum()
            gain[out] += (2 * effect * moved[out] - effect ** 2 * size[out]) / repeats
    draws = random.integers(0, len(moved), (5000, len(moved)))
    effects = moved[draws].sum(1) / size[draws].sum(1)
    beats = float((gain[draws].sum(1) > 0).mean())
    effect = moved.sum() / size.sum()
    return {"countries": len(moved), "peak effect on GDP, %": effect, "80% low": np.quantile(effects, 0.1), "80% high": np.quantile(effects, 0.9),
            "beats no effect": beats, "passes": beats >= PASS and np.sign(effect) == sign}


def results():
    for name in ("fiscal.xlsx", "rates.xlsx"):
        if not (FOLDER / name).exists():
            raise DataError(f"{FOLDER / name} is missing. The start of model4/calibration/policy.py says where to get it")
    gdp, unemployment = _panel()
    fiscal, rates = read_fiscal(FOLDER / "fiscal.xlsx"), read_rates(FOLDER / "rates.xlsx")
    # the file lists budget cuts, so a positive number is a rise in taxes or a cut in spending
    budget = {n: fiscal[n].unstack(0).reindex(gdp.index).fillna(0) for n in ("tax", "spending")}
    after_budget = [_follow_up(r, budget, 1978, 2019) for r in (gdp, unemployment)]
    after_rates = [_follow_up(r, {"rate": rates}, 1973, 2019) for r in (gdp, unemployment)]
    return pd.DataFrame({"Government spending cut by 1% of GDP": test("spending", SPENDING.shape, -1, *after_budget),
                         "Taxes raised by 1% of GDP": test("tax", TAX_SHAPE, -1, *after_budget),
                         "Interest rate raised by 1 point": test("rate", RATE.shape, -1, *after_rates)}).T


if __name__ == "__main__":
    argparse.ArgumentParser(prog="python -m model4.calibration.policy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    try:
        table = results()
    except DataError as error:
        sys.exit(f"Error: {error}")
    print(table.map(lambda x: f"{x:.2f}" if isinstance(x, float) else ("yes" if x else "no") if isinstance(x, (bool, np.bool_)) else x).to_string())
