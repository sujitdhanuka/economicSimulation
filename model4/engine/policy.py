"""Short-term effects of policy: extra government spending and higher interest rates.

A policy moves demand, and with it output and unemployment, for a few years. Then the effect fades. The sizes were estimated on past
policy changes and checked on countries left out of the estimate (python -m model4.calibration.policy). Taxes, and any effect on
inflation, did not pass that check, so they are not here.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Effect:
    size: float  # % of GDP at the peak, for spending of 1% of GDP or a rate 1 point higher
    low: float  # likely range: the widest of our own estimates and published studies
    high: float
    shape: tuple  # part of the peak effect in each year, starting with the year of the change


SPENDING = Effect(0.9, 0.0, 1.6, (1, 1, 0.6, 0.4, 0.2, 0.1))
RATE = Effect(-0.8, -1.4, -0.25, (0.2, 0.7, 1, 0.8, 0.5, 0.3, 0.15))
RATE_FADE = 0.6  # part of the higher policy rate that is left a year later
PASS_THROUGH = 0.8  # part of a change in the policy rate that reaches bank loans
# Points of unemployment for every % that output is below normal
JOBS_RICH, JOBS_OTHER = 0.45, 0.2

# Where the spending effect was tested. The interest rate was tested in 171 countries
SPENDING_TESTED = frozenset("ARG AUS AUT BEL BOL BRA CAN CHL COL CRI DEU DNK DOM ECU ESP FIN FRA GBR GTM IRL ITA JAM JPN MEX NLD PER PRT PRY SWE URY USA".split())


def _path(shape, years):
    return np.array([shape[i] if i < len(shape) else 0.0 for i in range(years)], float)


def demand(spending, rate, years):
    """The change in output in each year after the start, in %"""
    return spending * SPENDING.size * _path(SPENDING.shape, years) + rate * RATE.size * _path(RATE.shape, years)


def policy_rate(rate, years):
    """Points on top of the normal policy rate in each year after the start"""
    return rate * RATE_FADE ** np.arange(years)


def jobs_effect(income_group):
    return JOBS_RICH if income_group == "High income" else JOBS_OTHER


def effects(spending, rate, years, income_group=None):
    """Change in GDP (%) and unemployment (points) compared with no policy change, with likely ranges. One row per year after the start"""
    middle, below, above = demand(spending, rate, years), 0.0, 0.0
    for amount, effect in ((spending, SPENDING), (rate, RATE)):
        ends = np.sort([amount * effect.low, amount * effect.high])
        path = _path(effect.shape, years)
        # the doubts about the two policies are separate, so they don't simply add up
        below, above = below + ((amount * effect.size - ends[0]) * path) ** 2, above + ((ends[1] - amount * effect.size) * path) ** 2
    low, high, jobs = middle - np.sqrt(below), middle + np.sqrt(above), jobs_effect(income_group)
    return pd.DataFrame({"gdp": middle, "gdp_low": low, "gdp_high": high, "unemployment": -jobs * middle, "unemployment_low": -jobs * high, "unemployment_high": -jobs * low},
                        index=range(1, years + 1)).round(6) + 0.0  # no "-0"
