"""How fertility and life expectancy usually change, learned from all countries' earlier years."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..data import BY_NAME, sources

WINDOW = 5  # years
MIN_CASES = 60
LOWEST_FERTILITY, HIGHEST_LIFE_EXPECTANCY = 1.2, 88.0


@dataclass(frozen=True)
class DemographicRule:
    """Yearly changes, which depend on the level already reached and on income per head"""
    fertility_effects: tuple  # constant, log fertility, log income, life expectancy -> change in log fertility
    life_effects: tuple  # constant, life expectancy, log income -> change in life expectancy
    cases: int

    def next(self, fertility, life, income):
        f, i = np.log(fertility), np.log(income)
        new_fertility = np.exp(f + np.dot(self.fertility_effects, (1, f, i, life)))
        new_life = life + np.dot(self.life_effects, (1, life, i))
        # a country already below the limit stays where it is
        return (float(max(new_fertility, min(LOWEST_FERTILITY, fertility))), float(min(new_life, max(HIGHEST_LIFE_EXPECTANCY, life))))


@lru_cache(maxsize=None)
def _history():
    return tuple(sources.all_countries(BY_NAME[n]) for n in ("fertility", "life_expectancy", "gdp_per_head"))


def _fit(columns, change):
    ok = np.isfinite(np.column_stack([*columns, change])).all(axis=1)
    change = np.clip(change[ok], *np.quantile(change[ok], [0.02, 0.98]))  # stop wars and data errors from dominating
    effects, *_ = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), *(c[ok] for c in columns)]), change, rcond=None)
    return tuple(float(x) for x in effects)


@lru_cache(maxsize=None)
def fit_demography(year):
    """Fit the rule on five-year periods in every country, using nothing after the given year"""
    fertility, life, income = _history()
    fertility, income = np.log(fertility), np.log(income)
    life, income = life.reindex_like(fertility), income.reindex_like(fertility)
    year = min(year, int(fertility.index.max()))
    starts = range(year - WINDOW, int(fertility.index.min()) - 1, -WINDOW)
    if not len(starts):
        return DemographicRule((0, 0, 0, 0), (0, 0, 0), 0)

    def gather(table, shift=0):
        return np.concatenate([table.loc[y + shift].to_numpy(float) for y in starts])

    f, l, i = gather(fertility), gather(life), gather(income)
    f_change, l_change = (gather(fertility, WINDOW) - f) / WINDOW, (gather(life, WINDOW) - l) / WINDOW
    cases = int(np.isfinite(np.column_stack([f, l, i, f_change, l_change])).all(axis=1).sum())
    if cases < MIN_CASES:
        return DemographicRule((0, 0, 0, 0), (0, 0, 0), cases)
    return DemographicRule(_fit([f, i, l], f_change), _fit([l, i], l_change), cases)
