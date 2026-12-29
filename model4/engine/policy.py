"""Effects on output that fade or end: government spending, interest rates, a default and sanctions.

A policy moves demand, and with it output and unemployment, for a few years. Then the effect fades. The sizes were estimated on past
policy changes and checked on countries left out of the estimate (python -m model4.calibration.policy). Taxes, and any effect on
inflation, did not pass that check, so they are not here. The loss after a default was tested as well (model4.calibration.events). The effect of
sanctions comes from published studies.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .events import ONCE


@dataclass(frozen=True)
class Effect:
    size: float  # % of GDP at the peak, for spending of 1% of GDP or a rate 1 point higher
    low: float  # likely range: the widest of our own estimates and published studies
    high: float
    shape: tuple  # part of the peak effect in each year, starting with the year of the change
    after: tuple = None  # the same once the change ends. Without it, the end works like the start


SPENDING = Effect(0.9, 0.0, 1.6, (1, 1, 0.6, 0.4, 0.2, 0.1))
RATE = Effect(-0.8, -1.4, -0.25, (0.2, 0.7, 1, 0.8, 0.5, 0.3, 0.15))
# Per default. Our own estimate and published studies, which find more when banks fail too
DEFAULT = Effect(-5.2, -9.5, -3.3, (0.4, 0.7, 0.9, 1, 1, 0.9, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1))
# For average sanctions. From published studies, not tested here. It lasts while they do, and for the first three years afterwards
SANCTIONS = Effect(-2.8, -6.0, -0.75, (0.5,) + (1,) * 11, (0, 0, 0, 0.25, 0.5, 0.75) + (1,) * 6)
EFFECTS = {"spending": SPENDING, "rate": RATE, "default": DEFAULT, "sanctions": SANCTIONS}
RATE_FADE = 0.6  # part of the higher policy rate that is left a year later
PASS_THROUGH = 0.8  # part of a change in the policy rate that reaches bank loans
# Points of unemployment for every % that output is below normal
JOBS_RICH, JOBS_OTHER = 0.45, 0.2

# Where the spending effect was tested. The interest rate was tested in 171 countries
SPENDING_TESTED = frozenset("ARG AUS AUT BEL BOL BRA CAN CHL COL CRI DEU DNK DOM ECU ESP FIN FRA GBR GTM IRL ITA JAM JPN MEX NLD PER PRT PRY SWE URY USA".split())


def _path(shape, years):
    return np.array([shape[i] if i < len(shape) else 0.0 for i in range(years)], float)


def response(effect, on):
    """Part of the peak effect in each year, for a change that is on in some years"""
    years, total = len(on), np.zeros(len(on))
    turns = np.diff(np.concatenate([[0], np.asarray(on, int)]))
    for spot in np.flatnonzero(turns):
        shape = effect.shape if turns[spot] > 0 or effect.after is None else effect.after
        total[spot:] += turns[spot] * _path(shape, years - spot)
    return total


def _windows(plan):
    """The changes with an estimated effect: (its size, the effect, part of the peak in each year after the start)"""
    for name, effect in EFFECTS.items():
        amount = plan.size(name)
        if amount:
            on = plan.on(name)[1:]
            if name in ONCE:  # what happened stays so, and only the effect fades
                on = np.arange(len(on)) >= int(np.argmax(on))
            yield (1.0 if name == "default" else amount), effect, response(effect, on) * plan.strength.get(name, 1.0)


def demand(plan):
    """The change in output in each year after the start, in %"""
    return sum((amount * effect.size * path for amount, effect, path in _windows(plan)), np.zeros(plan.years))


def policy_rate(plan):
    """Points on top of the normal policy rate in each year after the start"""
    first = int(np.argmax(plan.on("rate")[1:]))
    return np.where(np.arange(plan.years) >= first, plan.size("rate") * RATE_FADE ** np.maximum(np.arange(plan.years, dtype=float) - first, 0), 0.0)


def jobs_effect(income_group):
    return JOBS_RICH if income_group == "High income" else JOBS_OTHER


def effects(plan, income_group=None):
    """Change in GDP (%) and unemployment (points) compared with no policy change, with likely ranges. One row per year after the start"""
    middle, below, above, years = demand(plan), 0.0, 0.0, plan.years
    for amount, effect, path in _windows(plan):
        ends = np.sort([amount * effect.low, amount * effect.high])
        lower, upper = (amount * effect.size - ends[0]) * path, (ends[1] - amount * effect.size) * path
        # the doubts about different changes are separate, so they don't simply add up. After a change ends, the path can turn negative
        below, above = below + np.where(path < 0, upper, lower) ** 2, above + np.where(path < 0, lower, upper) ** 2
    low, high, jobs = middle - np.sqrt(below), middle + np.sqrt(above), jobs_effect(income_group)
    return pd.DataFrame({"gdp": middle, "gdp_low": low, "gdp_high": high, "unemployment": -jobs * middle, "unemployment_low": -jobs * high, "unemployment_high": -jobs * low},
                        index=range(1, years + 1)).round(6) + 0.0  # no "-0"
