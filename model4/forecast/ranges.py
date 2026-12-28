"""Turns past forecast errors into uncertainty ranges, and checks how often the ranges are right."""
import numpy as np
import pandas as pd

from .past_errors import RESULTS, from_scale, to_scale, usual_swing

COVERAGE = 0.8
MINIMUM_CASES = 60
SWING_LIMITS = (0.4, 2.5)  # a country's swings compared with the typical country's
# Chosen on the training countries. It didn't help for these two
SWING_WEIGHT = {name: 0.0 if name in ("government_debt", "lending_rate") else 0.5 for name in RESULTS}


class Ranges:
    """Ranges learned from a table of past errors.

    until: use only errors that were already known in that year.
    swing_weight: result -> how much wider ranges get for countries where that result usually swings more. 0 = not at all, 1 = fully
    """

    def __init__(self, errors, until=None, coverage=COVERAGE, swing_weight=None):
        if until is not None:
            errors = errors[errors.start + errors.years <= until]
        self.weight = SWING_WEIGHT if swing_weight is None else swing_weight
        self.typical, self.limits = {}, {}
        for name, part in errors.groupby("result"):
            swings = part.drop_duplicates(["country", "start"]).swing
            self.typical[name] = float(swings.median()) if swings.notna().any() else np.nan
            scaled, ahead = part.error.to_numpy() / self._factor(name, part.swing), part.years.to_numpy()
            low, high = [], []
            for years in range(1, int(part.years.max()) + 1):
                e = scaled[ahead == years]
                if len(e) < MINIMUM_CASES:
                    break
                bottom, top = np.quantile(e, [(1 - coverage) / 2, (1 + coverage) / 2])
                low.append(min(bottom, 0.0))
                high.append(max(top, 0.0))
            if low:  # uncertainty never shrinks further ahead
                self.limits[name] = np.minimum.accumulate(low), np.maximum.accumulate(high)

    def _factor(self, name, swing):
        ratio = pd.Series(np.atleast_1d(swing), dtype=float) / self.typical[name]
        factor = ratio.fillna(1.0).clip(*SWING_LIMITS) ** self.weight.get(name, 0.0)
        return factor.to_numpy()

    def of(self, name, values, swing=np.nan):
        """Low and high for forecast values 1, 2, 3... years ahead. NaN where there are too few past errors"""
        values = np.asarray(values, float)
        low, high = np.full(len(values), np.nan), np.full(len(values), np.nan)
        if name in self.limits:
            a, b = self.limits[name]
            n, factor, middle = min(len(a), len(values)), self._factor(name, swing)[0], to_scale(name, values)
            low[:n], high[:n] = from_scale(name, middle[:n] + a[:n] * factor), from_scale(name, middle[:n] + b[:n] * factor)
        return low, high

    def inside(self, errors):
        """For every past error: was reality inside the range? Also gives the width of the range"""
        parts = []
        for name, part in errors.groupby("result"):
            if name not in self.limits:
                continue
            a, b = self.limits[name]
            part = part[part.years <= len(a)]
            factor, k = self._factor(name, part.swing), part.years.to_numpy() - 1
            low, high = a[k] * factor, b[k] * factor
            miss = np.maximum(low - part.error, 0) + np.maximum(part.error - high, 0)
            parts.append(part.assign(inside=(part.error >= low) & (part.error <= high), above=part.error > high, below=part.error < low,
                                     width=high - low, score=high - low + miss * 2 / (1 - COVERAGE)))
        return pd.concat(parts)


def for_country(ranges, data, start, table):
    """Low and high tables for a whole forecast"""
    ahead = table.loc[start + 1:]
    low, high = {}, {}
    for name in RESULTS:
        low[name], high[name] = ranges.of(name, ahead[name], usual_swing(data, start, name))
    return pd.DataFrame(low, index=ahead.index), pd.DataFrame(high, index=ahead.index)


GROUPS = 8


def check_unseen(errors, until=None):
    """Test every past forecast with ranges made without that country: one row per error, saying whether reality was inside.

    until: also make the ranges only from errors known by that year, and test only forecasts that start then or later.
    """
    group = errors.country.map({c: i % GROUPS for i, c in enumerate(sorted(errors.country.unique()))})
    parts = []
    for g in range(GROUPS):
        tested = errors[group == g]
        if until is not None:
            tested = tested[tested.start >= until]
        parts.append(Ranges(errors[group != g], until).inside(tested))
    return pd.concat(parts)


def coverage(tested):
    """How often reality fell inside the range, by result and years ahead, in %"""
    parts = {f"{y} year{'s' if y > 1 else ''}": 100 * tested[tested.years == y].groupby("result").inside.mean() for y in (1, 5, 10)}
    by_result = tested.groupby("result")
    parts["all years"] = 100 * by_result.inside.mean()
    parts["above range"], parts["below range"] = 100 * by_result.above.mean(), 100 * by_result.below.mean()
    parts["forecasts"] = tested.drop_duplicates(["country", "start", "result"]).groupby("result").size()
    table = pd.DataFrame(parts)
    return table.reindex([n for n in RESULTS if n in table.index])
