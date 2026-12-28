"""Repeated runs: the central path plus ups and downs like those that really separated past simulations from reality."""
import io
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..forecast.past_errors import RESULTS
from .panel import FIRST, NAMES

FILE = Path(__file__).parent / "past_errors.npz"
MINIMUM_CASES = 60
COVERAGE = 0.8
SWING_LIMITS = (0.4, 2.5)  # a country's swings compared with the typical country's
# Chosen on the training countries. It didn't help for these two
SWING_WEIGHT = {name: 0.0 if name in ("government_debt", "lending_rate") else 0.5 for name in RESULTS}
WINDOWS = (10, 15, 25, 40)  # lengths of the training period for which the extra error was measured
PERIODS = ((1, 5), (6, 15), (16, 50))  # years ahead
MOST_WIDER = 2.0
WEIGHT = np.array([SWING_WEIGHT[n] for n in NAMES])
POOL = 2000


@lru_cache(maxsize=1)
def load_errors():
    """errors: model x country x start x years ahead x result, reality minus simulation. swing: country x start x result"""
    with np.load(FILE) as saved:
        return dict(models=list(saved["models"]), countries=list(saved["countries"]), starts=list(saved["starts"]), errors=saved["errors"].astype(np.float32),
                    swing=saved["swing"].astype(float), groups=list(saved["groups"]), wider=saved["wider"].astype(float))


def save_errors(models, countries, starts, errors, swing, groups, wider):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, models=models, countries=countries, starts=starts, errors=errors.astype(np.float16), swing=swing.astype(np.float32),
                        groups=groups, wider=wider.astype(np.float32))
    FILE.write_bytes(buffer.getvalue())


def wider(models, first, start, years):
    """How much larger the errors are than after training on all years since 1960. Year ahead x result, 1 = the same"""
    saved, name = load_errors(), "+".join(models)
    if name not in saved["groups"] or first <= FIRST:  # the economic model alone doesn't depend on the training years
        return np.ones((years, len(NAMES)))
    table, longest = saved["wider"][saved["groups"].index(name)], start - FIRST
    use = [i for i, w in enumerate(WINDOWS) if w < longest]
    if not use:
        return np.ones((years, len(NAMES)))
    spots, length = np.log([*(WINDOWS[i] for i in use), longest]), np.log(start - first)
    known = np.concatenate([table[use], np.ones_like(table[:1])])  # training length x period x result
    now = np.array([[np.interp(length, spots, known[:, p, j]) for j in range(known.shape[2])] for p in range(len(PERIODS))])
    middle = [np.sqrt(a * b) for a, b in PERIODS]
    return np.column_stack([np.interp(np.log(np.arange(1, years + 1)), np.log(middle), now[:, j]) for j in range(now.shape[1])])


class PastErrors:
    """The errors of the average of some models, in all countries but the ones left out"""

    def __init__(self, models, leave_out=(), saved=None):
        saved = saved or load_errors()
        keep = [i for i, c in enumerate(saved["countries"]) if c not in leave_out]
        # the average of the models misses by the average of their errors
        errors = np.mean([saved["errors"][saved["models"].index(m)][keep] for m in models], axis=0)
        swing = saved["swing"][keep]
        self.typical = np.nanmedian(swing.reshape(-1, swing.shape[-1]), axis=0)
        errors = errors / self.factor(swing)[:, :, None, :]
        self.errors = errors.reshape(-1, *errors.shape[2:])  # past simulation x years ahead x result
        self._limits()
        self._steps()

    def factor(self, swing):
        """How much wider the errors are where a result usually swings more"""
        ratio = np.where(np.isfinite(swing), swing, self.typical) / self.typical
        return np.clip(ratio, *SWING_LIMITS) ** WEIGHT

    def _limits(self):
        e = self.errors
        enough = np.isfinite(e).sum(axis=0) >= MINIMUM_CASES
        self.low, self.high = np.zeros(e.shape[1:]), np.zeros(e.shape[1:])
        for j in range(e.shape[2]):
            last = int(np.argmin(enough[:, j])) if not enough[:, j].all() else len(enough)
            for h in range(e.shape[1]):
                if h < last:
                    x = e[:, h, j]
                    low, high = np.quantile(x[np.isfinite(x)], [(1 - COVERAGE) / 2, (1 + COVERAGE) / 2])
                    self.low[h, j], self.high[h, j] = min(low, 0), max(high, 0)
                elif last:  # too few past cases this far ahead: uncertainty keeps growing with the square root of time
                    self.low[h, j], self.high[h, j] = (limit[last - 1, j] * np.sqrt((h + 1) / last) for limit in (self.low, self.high))
        self.low, self.high = np.minimum.accumulate(self.low), np.maximum.accumulate(self.high)

    def _steps(self):
        """Year to year changes of every past error, without gaps, and how many years each one lasts"""
        e = np.concatenate([np.zeros_like(self.errors[:, :1]), self.errors], axis=1)
        years = np.arange(e.shape[1])
        self.steps, self.length = np.zeros_like(self.errors), np.zeros((e.shape[0], e.shape[2]), int)
        for i in range(e.shape[0]):
            for j in range(e.shape[2]):
                known = np.flatnonzero(np.isfinite(e[i, :, j]))
                if len(known) > 5 and np.diff(known).max() <= 5:
                    n = known[-1]
                    self.steps[i, :n, j] = np.diff(np.interp(years[:n + 1], known, e[i, known, j]))
                    self.length[i, j] = n

    def _draw(self, count, years, rng):
        """Error paths: a whole past error, followed by another one if more years are needed"""
        total = np.zeros((count, years, self.steps.shape[2]))
        position, first = np.zeros((count, self.steps.shape[2]), int), True
        while (position < years).any():
            shared = rng.integers(len(self.steps), size=count)  # the same past case for all results, so that they move together
            for j in range(total.shape[2]):
                usable = np.flatnonzero(self.length[:, j])
                if not len(usable):
                    position[:, j] = years
                    continue
                other = usable[rng.integers(len(usable), size=count)]
                source = np.where(self.length[shared, j] > 0, shared, other)
                spot = np.arange(years)[None] - position[:, j][:, None]
                inside = (spot >= 0) & (spot < self.length[source, j][:, None])
                rows, columns = np.nonzero(inside)
                total[rows, columns, j] = self.steps[source[rows], spot[rows, columns], j]
                position[:, j] = np.minimum(position[:, j] + self.length[source, j], years)
        return np.cumsum(total, axis=1)

    def limits(self, years, swing):
        """The middle 80% of errors for each year ahead"""
        have = len(self.low)
        grow = np.sqrt(np.maximum(np.arange(1, years + 1) / have, 1))[:, None]
        spot = np.minimum(np.arange(years), have - 1)
        return self.low[spot] * grow * self.factor(swing), self.high[spot] * grow * self.factor(swing)

    def sample(self, count, years, swing, seed=0):
        """Random error paths, run x year x result, scaled so that 80% fall inside the limits"""
        low, high = self.limits(years, swing)
        pool = self._draw(POOL, years, np.random.default_rng(12345))
        below, above = np.quantile(pool, [(1 - COVERAGE) / 2, (1 + COVERAGE) / 2], axis=0)
        paths = self._draw(count, years, np.random.default_rng(seed))
        down, up = (np.clip(limit / np.where(np.abs(raw) < 1e-6, np.inf, raw), 0, 5) for limit, raw in ((low, below), (high, above)))
        return paths * np.where(paths < 0, down, up)
