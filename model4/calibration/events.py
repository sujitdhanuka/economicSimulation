"""Test the effects of defaults, trade agreements and corruption on past cases:  python -m model4.calibration.events

Needs two files that are not part of this project, because others publish them. Save them in model4/data/cache/evidence:
  defaults.xlsx   Bank of Canada and Bank of England, Sovereign Default Database (2026), linked on bankofcanada.ca/2023/07/technical-report-124
  agreements.zip  World Bank, Content of Deep Trade Agreements, "pta-bilateral-observations", at datacatalog.worldbank.org/search/dataset/0039575
Reading them needs the package openpyxl. The second file is large, so the first run takes a few minutes longer.

A default starts when bonds and bank loans of at least 0.5% of GDP are in default abroad, after two years without. The size and timing tests work
as in model4.calibration.policy, with timings taken from published studies beforehand. Sanctions are not here: the databases of past
sanctions can only be had by registering or accepting terms.
"""
import argparse
import re
import sys
import zipfile
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..data import DataError, sources
from ..engine import debt
from ..engine.policy import DEFAULT
from .policy import FOLDER, PASS, _follow_up, test

LARGE_ENOUGH = 0.5  # % of GDP
AHEAD = 3  # years after the warning signs
AGREEMENT_SHAPE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # studies find that trade agreements take about ten years to work


def read_defaults(path):
    """US$ millions of bonds and bank loans in default, by country and year"""
    raw = pd.read_excel(path, sheet_name="Debt_2026.csv", header=None)
    names = raw.index[raw[4].eq("DEBT_YEAR")][0]
    table = raw.loc[names + 1:].set_axis(raw.loc[names], axis=1)
    number = {n: pd.to_numeric(table[n], errors="coerce") for n in ("DEBT_YEAR", "DEBT_FC_BANK_LOANS_2026", "DEBT_FC_BONDS_2026")}
    amount = number["DEBT_FC_BANK_LOANS_2026"].fillna(0) + number["DEBT_FC_BONDS_2026"].fillna(0)
    return pd.DataFrame({"country": table.iloc[:, 1].astype(str).str[:3], "year": number["DEBT_YEAR"], "amount": amount}).dropna().groupby(["country", "year"]).amount.max()


def read_agreements(path):
    """The first year in which each pair of countries has an agreement"""
    saved = path.with_suffix(".csv")
    if not saved.exists():
        with zipfile.ZipFile(path) as outer, outer.open(outer.namelist()[0]) as inner, zipfile.ZipFile(inner) as book:
            space = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            words = ["".join(t.text or "" for t in item.iter(f"{space}t")) for item in ElementTree.parse(book.open("xl/sharedStrings.xml")).getroot()]
            rows = []
            for _, row in ElementTree.iterparse(book.open(next(n for n in book.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)))):
                if row.tag != f"{space}row":
                    continue
                cells = {}
                for cell in row[:5]:
                    value = cell.findtext(f"{space}v")
                    if value is not None:
                        cells[re.match("[A-Z]+", cell.get("r")).group()] = words[int(value)] if cell.get("t") == "s" else value
                rows.append([cells.get(c) for c in "BDE"])
                row.clear()
        table = pd.DataFrame(rows[1:], columns=["one", "two", "year"]).dropna()
        table.year = table.year.astype(float).astype(int)
        table.groupby(["one", "two"]).year.min().reset_index().to_csv(saved, index=False)
    table = pd.read_csv(saved)
    both = pd.concat([table, table.rename(columns={"one": "two", "two": "one"})])
    return both[both.one != both.two].groupby(["one", "two"]).year.min().reset_index()


def _panel():
    names = ["gdp_real", "gdp_usd", "exports", "imports", "fixed_investment", "reserves"]
    data = {f.stem: sources.country_series(f.stem)[0][names] for f in sorted((sources.CACHE / "countries").glob("*.csv"))}
    return pd.concat(data, names=["country", "year"])


def default_cases(panel, defaults):
    """Every country and year with what was known then, and whether a default started or was going on"""
    p = panel[panel.index.get_level_values("country").isin(defaults.index.get_level_values(0))].join(defaults)
    p = p.join(sources.risk_figures().set_index(["country", "year"]).debt_service)
    by = p.groupby("country")
    p["months"] = 12 * p.reserves / (p.gdp_usd * p.imports / 100)
    p["growth"] = 100 * np.log(p.gdp_real / by.gdp_real.shift(3)) / 3
    p["on"] = (100 * p.amount * 1e6 / p.gdp_usd >= LARGE_ENOUGH).astype(int)
    on = p.groupby("country").on
    p["starts"] = (p.on.eq(1) & on.shift(1).fillna(0).eq(0) & on.shift(2).fillna(0).eq(0)).astype(int)
    p["soon"] = sum(p.groupby("country").starts.shift(-k).fillna(0) for k in range(1, AHEAD + 1)).clip(upper=1)
    return p


def warning_signs(cases, repeats=10):
    """How well the three signs told apart countries that went on to default, always estimated on other countries"""
    year = cases.index.get_level_values("year")
    known = cases[(year >= 1975) & (year <= 2022) & cases.on.eq(0)][["debt_service", "months", "growth", "soon"]].replace([np.inf, -np.inf], np.nan).dropna()
    x = np.column_stack([np.log(known.debt_service.clip(*debt.SERVICE_LIMITS)), np.log(known.months.clip(*debt.RESERVE_LIMITS)), known.growth.clip(*debt.GROWTH_LIMITS)])
    y, who = known.soon.astype(int).to_numpy(), known.index.get_level_values("country")
    names, random, chance = who.unique(), np.random.default_rng(0), np.zeros(len(y))
    for _ in range(repeats):
        fold = who.map(dict(zip(random.permutation(names), np.arange(len(names)) % 5))).to_numpy()
        for k in range(5):
            chance[fold == k] += LogisticRegression(C=1e6).fit(x[fold != k], y[fold != k]).predict_proba(x[fold == k])[:, 1] / repeats
    fit, high = LogisticRegression(C=1e6).fit(x, y), chance >= debt.LEVELS[1][0] / 100
    return pd.Series({"countries": len(names), "years followed by a default": int(y.sum()), "ranking score (0.5 = chance, 1 = perfect)": roc_auc_score(y, chance),
                      "defaults flagged as high risk": high[y == 1].mean(), "false alarms": high[y == 0].mean(),
                      "said, when high": chance[high].mean(), "came true, when high": y[high].mean(),
                      "constant": fit.intercept_[0], "debt payments": fit.coef_[0][0], "reserves": fit.coef_[0][1], "growth": fit.coef_[0][2]}, dtype=object)


def after_events(panel, cases, pairs):
    gdp, trade = 100 * np.log(panel.gdp_real.unstack(0)), 100 * np.log((panel.exports + panel.imports).unstack(0))
    investment, size = panel.fixed_investment.unstack(0), panel.gdp_usd.unstack(0).interpolate(limit_area="inside")
    defaults = cases.starts.unstack(0).reindex(gdp.index).fillna(0).astype(float)
    pairs = pairs.assign(part=[100 * size[b].get(y, np.nan) / size.loc[y].sum() if b in size and y in size.index else np.nan for b, y in zip(pairs.two, pairs.year)])
    covered = (pairs.groupby(["year", "one"]).part.sum().unstack("one").clip(upper=30) / 10).reindex(gdp.index).fillna(0)
    covered = covered[[c for c in covered if c in gdp]]
    jobs = {"GDP after a default, %": (gdp, defaults, DEFAULT.shape, -1, 1973, 2019), "Investment after a default, points of GDP": (investment, defaults, DEFAULT.shape, -1, 1973, 2019),
            "Trade after agreements with 10% of the world economy, %": (trade, covered, AGREEMENT_SHAPE, 1, 1965, 2015),
            "GDP after agreements with 10% of the world economy, %": (gdp, covered, AGREEMENT_SHAPE, 1, 1965, 2015)}
    table = pd.DataFrame({name: test("x", shape, sign, _follow_up(result, {"x": change}, first, last), {}) for name, (result, change, shape, sign, first, last) in jobs.items()}).T
    return table.rename(columns={"peak effect on GDP, %": "peak effect"})


def corruption_range(years=10, repeats=2000):
    """Is the lower end of the GDP range too narrow for the third of countries with the weakest control of corruption? Ranges come from other countries"""
    from ..models import DEFAULT as MODELS
    from ..models.panel import NAMES
    from ..models.runs import PastErrors, load_errors
    saved, column = load_errors(), NAMES.index("gdp_real")
    errors = np.mean([saved["errors"][saved["models"].index(m)] for m in MODELS], axis=0)[:, :, :years, column]
    errors = errors / PastErrors(MODELS).factor(saved["swing"])[:, :, None, column]
    score = np.array([[sources.risk_figure(c, "control_of_corruption", int(y), 4) if y >= 2000 else np.nan for y in saved["starts"]] for c in saved["countries"]])
    limits = [np.nanquantile(s, 1 / 3) if np.isfinite(s).any() else np.nan for s in np.where(np.isfinite(errors[:, :, 0]), score, np.nan).T]
    weak = score <= np.array(limits)
    known, random = np.isfinite(score), np.random.default_rng(0)
    fold, gain, below = random.permutation(len(score)) % 10, np.zeros(len(score)), []
    for k in range(10):
        for h in range(years):
            def low(rows):
                x = errors[fold != k, :, h][rows[fold != k]]
                return np.quantile(x[np.isfinite(x)], 0.1)
            everyone, own = low(known), np.where(weak, low(weak), low(known & ~weak))
            for i in np.flatnonzero(fold == k):
                x, use = errors[i, :, h], known[i] & np.isfinite(errors[i, :, h])
                miss = [((x - limit) * (0.1 - (x < limit)))[use].sum() for limit in (np.full(len(x), everyone), own[i])]
                gain[i] += miss[0] - miss[1]
                below += list(x[use & weak[i]] < everyone)
    draws = random.integers(0, len(gain), (repeats, len(gain)))
    beats = (gain[draws].sum(1) > 0).mean()
    return pd.Series({"fell below the range, instead of 10%": np.mean(below), "a wider range beats the usual one": beats, "passes": beats >= PASS}, dtype=object)


def results():
    for name in ("defaults.xlsx", "agreements.zip"):
        if not (FOLDER / name).exists():
            raise DataError(f"{FOLDER / name} is missing. The start of model4/calibration/events.py says where to get it")
    panel = _panel()
    cases = default_cases(panel, read_defaults(FOLDER / "defaults.xlsx"))
    return warning_signs(cases), after_events(panel, cases, read_agreements(FOLDER / "agreements.zip")), corruption_range()


def _shown(x):
    return ("yes" if x else "no") if isinstance(x, (bool, np.bool_)) else f"{x:.2f}" if isinstance(x, float) else str(x)


if __name__ == "__main__":
    argparse.ArgumentParser(prog="python -m model4.calibration.events", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    try:
        signs, after, weak = results()
    except DataError as error:
        sys.exit(f"Error: {error}")
    print("Warning signs of a default\n" + signs.map(_shown).to_string())
    print("\nWhat followed\n" + after.map(_shown).to_string())
    print("\nWeak control of corruption and the GDP range\n" + weak.map(_shown).to_string())
