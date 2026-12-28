"""Models that learn from what all countries did in the training years, without any economic rules."""
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from ..data import sources
from .panel import FIRST, NAMES, fill_between, load_panel, stamp

VERSION = 1  # raise this after changing a model, so that saved ones are trained again
MOST_SAVED = 40
THREADS = 4
AHEAD = np.array([1, 2, 3, 5, 7, 10, 15, 20])  # years ahead the models are trained for
LOOK_BACK = (1, 3, 5, 10)
SHORTEST_HISTORY = 5  # years of history before each training example
MOST_ROWS = 12000
GDP, HEAD, PEOPLE = (NAMES.index(n) for n in ("gdp_real", "gdp_per_head", "population"))


def features(block):
    """What a model sees of each country: levels, recent changes and how much GDP growth has swung. block ends in the current year"""
    now, years = block[:, -1], block.shape[1] - 1
    parts = [np.delete(now, GDP, axis=1)]  # GDP in local currency says nothing by itself
    for back in LOOK_BACK:
        parts.append((now - block[:, -1 - back]) / back if years >= back else np.full(now.shape, np.nan))
    growth = np.diff(block[:, -11:, GDP], axis=1)
    count = np.isfinite(growth).sum(axis=1)
    mean = np.nansum(growth, axis=1) / np.maximum(count, 1)
    swing = np.sqrt(np.nansum((growth - mean[:, None]) ** 2, axis=1) / np.maximum(count, 1))
    return np.column_stack([*parts, np.where(count > 2, swing, np.nan)])


class Examples:
    """Training examples: the features of a country in one year, and how fast each result changed in the years after"""

    def __init__(self, first, last):
        panel = load_panel()
        block = fill_between(panel.values[:, first - FIRST:last - FIRST + 1])
        years = last - first
        self.ahead = AHEAD[AHEAD <= max(years - SHORTEST_HISTORY, 1)]
        pairs = [(now, k) for now in range(min(SHORTEST_HISTORY, years - 1), years) for k in self.ahead if now + k <= years]
        x, y, k_all, who = [], [], [], []
        seen = {now: features(block[:, :now + 1]) for now in {p[0] for p in pairs}}
        for now, k in pairs:
            change = (block[:, now + k] - block[:, now]) / k
            ok = np.isfinite(change[:, GDP])
            x.append(seen[now][ok]); y.append(change[ok]); k_all.append(np.full(ok.sum(), k)); who.append(np.flatnonzero(ok))
        x, y, k_all = np.concatenate(x), np.concatenate(y), np.concatenate(k_all)
        if len(x) > MOST_ROWS:
            keep = np.random.default_rng(0).choice(len(x), MOST_ROWS, replace=False)
            x, y, k_all = x[keep], y[keep], k_all[keep]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # results nobody measured yet
            self.low, self.high = np.nan_to_num(np.nanquantile(y, [0.01, 0.99], axis=0))
            y = np.clip(y, self.low, self.high)
            self.middle, self.spread = np.nan_to_num(np.nanmean(y, axis=0)), np.nan_to_num(np.nanstd(y, axis=0)) + 1e-9
            self.x_middle = np.nan_to_num(np.nanmedian(x, axis=0))
            self.x_spread = np.nan_to_num(np.nanstd(np.clip(x, *np.nanquantile(x, [0.02, 0.98], axis=0)), axis=0)) + 1e-9
        self.years = k_all
        self.x = self.scaled(x)
        self.y = (y - self.middle) / self.spread

    def scaled(self, x):
        return np.clip((x - self.x_middle) / self.x_spread, -4, 4)


class Learned:
    """Common part: fits on construction. rates(x, k) gives the yearly change of every result over the next k years"""

    def __init__(self, first, last):
        self.e = Examples(first, last)
        self.fit()
        if not isinstance(self, SimilarCountries):
            del self.e.x, self.e.y, self.e.years  # only needed for training

    def rates(self, x, k):
        e = self.e
        return np.clip(self.guess(e.scaled(x), k) * e.spread + e.middle, e.low, e.high)

    def _inputs(self, x, k):
        return np.column_stack([np.nan_to_num(x), np.full(len(x), np.log(k)) if np.isscalar(k) else np.log(k)])


class SimilarCountries(Learned):
    """Finds the past situations most like this one and follows what happened next"""
    NEIGHBOURS = 60

    def fit(self):
        self.groups = {k: np.flatnonzero(self.e.years == k) for k in self.e.ahead}

    def guess(self, x, k):
        rows = self.groups[k]
        a, y = self.e.x[rows], self.e.y[rows]
        out = np.zeros((len(x), y.shape[1]))
        filled, there = np.nan_to_num(a), np.isfinite(a)
        for i, b in enumerate(x):
            both = there & np.isfinite(b)
            shared = both.sum(axis=1)
            distance = (((filled - np.nan_to_num(b)) ** 2) * both).sum(axis=1) / np.maximum(shared, 1) + 50 * (shared < 0.6 * np.isfinite(b).sum())
            near = np.argsort(distance, kind="stable")[:self.NEIGHBOURS]
            weight = (1 / (distance[near] + 0.1))[:, None] * np.isfinite(y[near])
            out[i] = (weight * np.nan_to_num(y[near])).sum(axis=0) / np.maximum(weight.sum(axis=0), 1e-9)
        return out


class NeuralNetwork(Learned):
    """The average of five small neural networks"""

    def fit(self):
        from sklearn.neural_network import MLPRegressor
        x, y = self._inputs(self.e.x, self.e.years), np.nan_to_num(self.e.y)

        def train_one(seed):
            with threadpool_limits(1):
                return MLPRegressor((64, 32), alpha=1.0, learning_rate_init=2e-3, batch_size=min(512, len(x)), max_iter=12, random_state=seed).fit(x, y)

        with warnings.catch_warnings(), ThreadPoolExecutor(THREADS) as pool:
            warnings.simplefilter("ignore")  # training stops early on purpose, which prevents overfitting
            self.models = list(pool.map(train_one, range(5)))

    def guess(self, x, k):
        inputs = self._inputs(x, k)
        return np.mean([m.predict(inputs) for m in self.models], axis=0)


class BoostedTrees(Learned):
    """Many small decision trees, each correcting the ones before"""

    def fit(self):
        from sklearn.ensemble import HistGradientBoostingRegressor
        x, y = np.column_stack([self.e.x, self.e.years]), self.e.y

        def train_one(j):
            ok = np.isfinite(y[:, j])
            if ok.sum() < 200:  # hardly anyone measured this yet: assume the average change
                return None
            with threadpool_limits(1):
                return HistGradientBoostingRegressor(loss="absolute_error", max_iter=60, learning_rate=0.1, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=5,
                                                     max_bins=64, early_stopping=False, random_state=0).fit(x[ok], y[ok, j])

        with ThreadPoolExecutor(THREADS) as pool:
            self.models = list(pool.map(train_one, range(y.shape[1])))

    def guess(self, x, k):
        x = np.column_stack([x, np.full(len(x), k)])
        return np.column_stack([np.zeros(len(x)) if m is None else m.predict(x) for m in self.models])


KINDS = {"boosted": BoostedTrees, "neural": NeuralNetwork, "similar": SimilarCountries}


@lru_cache(maxsize=12)
def train(kind, first, last):
    """A model trained on the years first to last in all countries. Saved, so that each period is only trained once"""
    import sklearn
    folder = sources.CACHE / "trained"
    file = folder / f"{kind}-{first}-{last}-{VERSION}-{sklearn.__version__}-{np.__version__}-{stamp()}.pickle"
    try:
        return pickle.loads(file.read_bytes())
    except FileNotFoundError:
        pass
    except Exception:  # a damaged file can fail in many ways. The model is simply trained again
        pass
    model = KINDS[kind](first, last)
    if kind != "similar":  # takes a moment to make and is large to save
        sources._save(file, pickle.dumps(model))
        for old in sorted(folder.glob("*.pickle"), key=lambda f: f.stat().st_mtime)[:-MOST_SAVED]:
            old.unlink(missing_ok=True)
    return model


def path(model, block, years, stage=10):
    """Changes from the last year of the block for the next years. After each stage the model looks at the country again as it then is"""
    block = fill_between(block)
    total, done = np.zeros((len(block), years + 1, block.shape[2])), 0
    ahead = model.e.ahead[model.e.ahead <= stage]
    while done < years:
        x = features(block)
        points = np.stack([np.zeros((len(block), block.shape[2]))] + [model.rates(x, k) * k for k in ahead], axis=1)
        length = min(int(ahead[-1]), years - done)
        steps = np.arange(1, length + 1)
        spots = np.r_[0, ahead]
        right = np.clip(np.searchsorted(spots, steps), 1, len(spots) - 1)
        w = ((steps - spots[right - 1]) / (spots[right] - spots[right - 1]))[None, :, None]
        change = points[:, right - 1] * (1 - w) + points[:, right] * w
        total[:, done + 1:done + length + 1] = total[:, done:done + 1] + change
        block = np.concatenate([block, block[:, -1:] + change], axis=1)
        done += length
    return total
