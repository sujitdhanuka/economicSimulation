"""Chooses the engine's settings on results up to 2005.

A new value must reduce the error in all four groups (two halves of the countries, early and late start years). It is then
only moved halfway, because a gain on past data is usually partly luck.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pandas as pd

from ..engine.growth import Settings
from .accuracy import GROWTH, country_errors
from .groups import TRAINING

FIT_RUNS = {1970: (1985,), 1975: (1990,), 1980: (1995,), 1985: (2000,), 1990: (2005,)}
LATE = 1980
MINIMUM_GAIN = 0.01
# setting -> (results it should improve, values to try)
CANDIDATES = {
    "schooling_boost": (["skills"], [0.75, 1.25, 1.5]),
    "own_schooling_weight": (["skills"], [0.0, 0.25, 0.75]),
    "job_growth": (["workers"], [0.005, 0.01, 0.02]),
    "investment_speed": (["fixed_investment"], [0.03, 0.05, 0.1]),
    "government_speed": (["government_consumption"], [0.0, 0.03, 0.05]),
    "budget_speed": (["government_balance"], [0.0, 0.08, 0.15]),
    "trade_growth": (["exports", "imports"], [0.0, 0.005, 0.015]),
    "inflation_speed": (["inflation"], [0.05, 0.15, 0.2]),
    "long_run_inflation": (["inflation"], [2.0, 3.0, 6.0]),
    "finance_growth": (["private_credit", "broad_money"], [0.0, 0.005, 0.01]),
    "productivity_weight": ([GROWTH], [0.0, 0.125, 0.375, 0.5]),
    "own_trend_weight": ([GROWTH], [0.15, 0.3, 0.5]),
}


def _job(country):
    rows = []
    trials = [(None, None, Settings())] + [(name, x, replace(Settings(), **{name: x})) for name, (_, values) in CANDIDATES.items() for x in values]
    for name, value, settings in trials:
        wanted = CANDIDATES[name][0] if name else None
        rows += [(name or "", value, *r[:5]) for r in country_errors(country, FIT_RUNS, settings) if wanted is None or r[3] in wanted]
    return rows


def choose(current, trials):
    """Pick a value. current: errors by group now. trials: value -> errors by group"""
    passed = {x: e.mean() for x, e in trials.items() if (e < current).all() and e.mean() < (1 - MINIMUM_GAIN) * current.mean()}
    return min(passed, key=passed.get) if passed else None


def fit(countries=TRAINING, workers=None):
    """Try every candidate value. Returns a table with the errors and the suggested settings"""
    with ProcessPoolExecutor(workers or max((os.cpu_count() or 2) // 2, 1)) as pool:
        rows = [r for part in pool.map(_job, countries) for r in part]
    table = pd.DataFrame(rows, columns=["setting", "value", "country", "start", "end", "result", "error"])
    half = {c: i % 2 for i, c in enumerate(sorted(countries))}
    table = table.assign(half=table.country.map(half), late=table.start >= LATE, size=table.error.abs())

    def score(part, results):
        groups = part[part.result.isin(results)].groupby(["half", "late"])["size"]
        return groups.median() if results == ["inflation"] else groups.mean()  # a few hyperinflations would decide the average

    report = []
    for name, (results, values) in CANDIDATES.items():
        now = score(table[table.setting == ""], results)
        trials = {x: score(table[(table.setting == name) & (table.value == x)], results) for x in values}
        best, current = choose(now, trials), getattr(Settings(), name)
        report.append(dict(setting=name, now=current, error_now=now.mean(), tried=", ".join(f"{x:g}: {e.mean():.2f}" for x, e in trials.items()),
                           suggested=current if best is None else (best + current) / 2))
    return pd.DataFrame(report).set_index("setting")
