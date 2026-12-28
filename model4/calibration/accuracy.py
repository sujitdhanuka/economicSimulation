"""Measures how far simulations end up from reality, compared with simple guesses."""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import DataError, load_country
from ..engine.growth import Settings, simulate
from ..engine.history import BASELINE_MINIMUM, BASELINE_YEARS, actual_values

GROWTH = "gdp_growth"
# result -> (name in the data, label, unit). "%" results are compared as percentage differences
MEASURES = {
    GROWTH: ("gdp_real", "GDP growth", "points per year"),
    "population": ("population", "Population", "%"),
    "workers": ("employment", "Workers", "%"),
    "skills": ("human_capital", "Skills", "%"),
    "fertility": ("fertility", "Fertility", "births per woman"),
    "life_expectancy": ("life_expectancy", "Life expectancy", "years"),
    "fixed_investment": ("fixed_investment", "Investment", "% of GDP"),
    "household_consumption": ("household_consumption", "Household consumption", "% of GDP"),
    "government_consumption": ("government_consumption", "Government consumption", "% of GDP"),
    "exports": ("exports", "Exports", "% of GDP"),
    "imports": ("imports", "Imports", "% of GDP"),
    "current_account": ("current_account", "Current account", "% of GDP"),
    "government_balance": ("government_balance", "Budget balance", "% of GDP"),
    "inflation": ("inflation", "Inflation", "points"),
    "lending_rate": ("lending_rate", "Lending rate", "points"),
    "private_credit": ("private_credit", "Private credit", "% of GDP"),
    "broad_money": ("broad_money", "Broad money", "% of GDP"),
    "agriculture": ("agriculture", "Agriculture", "% of GDP"),
    "services": ("services", "Services", "% of GDP"),
    "agriculture_jobs": ("agriculture_jobs", "Jobs in agriculture", "% of jobs"),
}
TEST_RUNS = {1975: (1993, 2023), 1985: (2003,), 1995: (2013,), 2005: (2023,)}  # start year -> end years


@lru_cache(maxsize=2)
def _load(country, starts):
    full = load_country(country)
    known = {}
    for start in starts:
        try:
            full.starting_point(start)
            known[start] = load_country(country, until=start)
        except DataError:
            pass  # no data for this start year
    return full, known


def country_errors(country, runs, settings=Settings()):
    """One row per run and result: the simulation's error and the error of a simple guess.

    The guess is that past growth continues for GDP, and that nothing changes for everything else.
    Only values that were measured in both years are compared.
    """
    full, known = _load(country, tuple(runs))
    real, rows = actual_values(full.values), []
    for start, data in known.items():
        result = simulate(data, start, max(runs[start]), settings)
        before = data.values
        for end in runs[start]:
            for name, (source, _, unit) in MEASURES.items():
                if full.quality.at[end, source] != "observed" or data.quality.at[start, source] != "observed":
                    continue
                if name == GROWTH:
                    def rate(series, first, last):
                        return 100 * np.log(series[last] / series[first]) / (last - first)
                    past = before.gdp_real.loc[start - BASELINE_YEARS:start].dropna()
                    if len(past) <= BASELINE_MINIMUM:
                        continue
                    truth = rate(real.gdp_real, start, end)
                    error, guess = rate(result.gdp_real, start, end) - truth, rate(past, past.index[0], past.index[-1]) - truth
                elif unit == "%":
                    error, guess = (100 * (x / real[name][end] - 1) for x in (result[name][end], before[source][start]))
                else:
                    error, guess = result[name][end] - real[name][end], before[source].loc[start - 4:start].mean() - real[name][end]
                rows.append((country, start, end, name, error, guess))
    return rows


def _job(task):
    return country_errors(*task)


def errors(countries, runs=None, settings=Settings(), workers=None):
    """Errors for many countries, calculated in parallel"""
    tasks = [(c, runs or TEST_RUNS, settings) for c in countries]
    if len(tasks) == 1:
        rows = _job(tasks[0])
    else:
        with ProcessPoolExecutor(workers or max((os.cpu_count() or 2) // 2, 1)) as pool:
            rows = [r for part in pool.map(_job, tasks) for r in part]
    return pd.DataFrame(rows, columns=["country", "start", "end", "result", "error", "guess_error"])


def summary(table):
    """Typical (middle) and average error for each result, next to the simple guess"""
    t = table.assign(size=table.error.abs(), guess=table.guess_error.abs())
    t["better"] = 100.0 * (t["size"] < t.guess)
    g = t.groupby("result")
    out = pd.DataFrame({"runs": g.size(), "typical error": g["size"].median(), "typical guess": g.guess.median(),
                        "average error": g["size"].mean(), "average guess": g.guess.mean(), "bias": g.error.mean(), "better than guess %": g.better.mean()})
    out = out.reindex([n for n in MEASURES if n in out.index])
    out.insert(0, "unit", [MEASURES[n][2] for n in out.index])
    return out.rename(index={n: MEASURES[n][1] for n in out.index})
