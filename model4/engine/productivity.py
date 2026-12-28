"""What past data from all countries says about productivity and schooling growth."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..data import sources

WINDOW = 10  # years
MIN_CASES = 60
SLOWEST, FASTEST = -0.01, 0.04  # limits on simulated productivity growth per year


def skills_index(schooling):
    """Human capital index for average years of schooling. The returns used by the Penn World Table (Psacharopoulos)"""
    s = np.asarray(schooling, float)
    return np.exp(0.134 * np.minimum(s, 4) + 0.101 * np.clip(s - 4, 0, 4) + 0.068 * np.maximum(s - 8, 0))


def schooling_from_skills(index):
    """The years of schooling that give a human capital index: the reverse of skills_index"""
    years = np.linspace(0, 20, 2001)
    return np.interp(index, skills_index(years), years)


@dataclass(frozen=True)
class ProductivityRule:
    """Yearly growth = base + gap_effect * log(US productivity / own) + skills_effect * log(human capital index)"""
    base: float
    gap_effect: float
    skills_effect: float
    us_growth: float  # recent productivity growth of the US, which moves the frontier
    cases: int

    def growth(self, gap, skills, weight):
        full = self.base + self.gap_effect * gap + self.skills_effect * np.log(skills)
        return float(np.clip(weight * full, SLOWEST, FASTEST))


@lru_cache(maxsize=None)
def _tables():
    data = sources.penn_world_table()
    return {c: data.pivot(index="year", columns="countrycode", values=c) for c in ("rtfpna", "ctfp", "hc")}



@lru_cache(maxsize=None)
def fit_rule(year):
    """Fit the rule on ten-year periods in every country, using nothing after the given year"""
    t = _tables()
    level, gap, skills = np.log(t["rtfpna"]), -np.log(t["ctfp"]), np.log(t["hc"])
    year = min(year, int(level.index.max()))
    rows = [np.column_stack([(level.loc[y + WINDOW] - level.loc[y]) / WINDOW, gap.loc[y], skills.loc[y]]) for y in range(year - WINDOW, 1949, -5)]
    cases = np.concatenate(rows) if rows else np.empty((0, 3))
    cases = cases[np.isfinite(cases).all(axis=1)]
    us = level["USA"].loc[max(year - 20, 1950):year].dropna()
    us_growth = float((us.iloc[-1] - us.iloc[0]) / max(len(us) - 1, 1))
    if len(cases) < MIN_CASES:  # too little history to learn from: assume no growth
        return ProductivityRule(0, 0, 0, us_growth, len(cases))
    low, high = np.quantile(cases, [0.02, 0.98], axis=0)  # stop a few extreme cases from dominating
    cases = np.clip(cases, low, high)
    (base, gap_effect, skills_effect), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(cases)), cases[:, 1:]]), cases[:, 0], rcond=None)
    return ProductivityRule(float(base), float(gap_effect), float(skills_effect), us_growth, len(cases))


@lru_cache(maxsize=None)
def world_schooling_pace(year):
    """Typical yearly rise in average schooling across countries over the ten years before the given year"""
    skills = _tables()["hc"]
    year = min(year, int(skills.index.max()))
    before = max(year - WINDOW, int(skills.index.min()))
    if before >= year:
        return 0.05
    pair = skills.loc[[before, year]].dropna(axis=1)
    return float(np.median((schooling_from_skills(pair.loc[year]) - schooling_from_skills(pair.loc[before])) / (year - before)))
