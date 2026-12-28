"""Simulates a country quarter by quarter. The models learn from the quarterly figures of all countries since 2010.

It is separate from the yearly simulation: there are too few quarterly figures for the economic model, which needs capital, skills and accounts.
Measure the past errors again after changing a model:  python -m model4.models.quarterly --rebuild"""
import argparse
import io
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..data import DataError, recent, sources

VERSION = 1  # raise this after changing a model, so that saved ones are trained again
FILE = Path(__file__).parent / "quarterly_errors.npz"
RESULTS = ["growth_year", "inflation", "unemployment", "lending_rate", "household_consumption", "fixed_investment", "government_consumption", "exports", "imports", "current_account"]
SQUASHED = np.array([n in ("growth_year", "inflation", "lending_rate") for n in RESULTS])  # these can become extremely high
CAN_BE_NEGATIVE = np.array([n in ("growth_year", "inflation", "current_account") for n in RESULTS])
MODELS = {
    "boosted": ("Boosted trees", "Machine learning: many small decision trees, each correcting the ones before"),
    "linear": ("Linear model", "Machine learning: a weighted sum of recent levels and changes"),
    "steady": ("Return to normal", "A simple rule: values drift halfway back to the country's five-year average"),
}
AHEAD = np.array([1, 2, 3, 4, 6, 8, 12, 16, 20])  # quarters
LONGEST = 20  # quarters that are simulated at most
CARRY = 4  # a missing value is replaced by one from up to so many quarters earlier
HISTORY = 8  # quarters before each training example
SHORTEST_TRAINING = 24
HALF_LIFE = 4.0  # quarters, of the return to normal
MOST_ROWS = 15000
MINIMUM_CASES = 60
EXAMPLES = 5
SWING_WEIGHT, SWING_LIMITS = 0.5, (0.4, 2.5)


def to_scale(x):
    return np.where(SQUASHED, np.sign(x) * np.log1p(np.abs(x) / 10) * 10, x)


def from_scale(x):
    x = np.where(SQUASHED, np.sign(x) * np.expm1(np.minimum(np.abs(x), 120) / 10) * 10, x)
    return np.where(CAN_BE_NEGATIVE, x, np.maximum(x, 0))


@dataclass
class Block:
    codes: list
    quarters: list
    real: np.ndarray  # country x quarter x result, on the scale. NaN where nothing was measured
    filled: np.ndarray  # the same, with the last known value where one is missing


@lru_cache(maxsize=2)
def _load(folder, mark):
    table = recent._load(folder)[1]
    table = table[table["name"].isin(RESULTS)]
    quarters = [str(q) for q in pd.period_range(recent.FIRST_QUARTER.replace("-", ""), table.quarter.max(), freq="Q")]
    codes = sorted(table.country.unique())
    wide = [table[table["name"] == n].pivot(index="country", columns="quarter", values="value").reindex(index=codes, columns=quarters) for n in RESULTS]
    real = to_scale(np.stack([w.to_numpy(float) for w in wide], axis=-1))
    filled = np.stack([pd.DataFrame(real[:, :, j]).ffill(axis=1, limit=CARRY).to_numpy() for j in range(len(RESULTS))], axis=-1)
    return Block(codes, quarters, real, filled)


def load_block():
    return _load(sources.CACHE / "recent", recent.dates()["downloaded"])


def _features(past):
    """What the models see of each country at the last quarter of past: all levels and changes, and how each result compares with its own past.

    Returns the common part, and a part for each result"""
    now, count = past[:, -1], past.shape[1]
    common = [now] + [now - past[:, -1 - k] if count > k else np.full(now.shape, np.nan) for k in (1, 2, 4, 8)]
    world = np.nanmedian(now, axis=0)
    own = [np.nanmean(past[:, -n:], axis=1) - now for n in (4, 8, 16, 40)] + [np.nanstd(past[:, -16:], axis=1), np.broadcast_to(world, now.shape), now - world]
    return np.concatenate(common, axis=1), np.stack(own, axis=-1)


class Trained:
    """The models for forecasts from quarter number `now`. They only see what happened up to then"""

    def __init__(self, now):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        block = load_block()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # countries without any values
            seen = {t: _features(block.filled[:, :t + 1]) for t in range(HISTORY, now + 1)}
            self.normal = np.nanmean(block.filled[:, max(0, now - 19):now + 1], axis=1)
        self.now = block.filled[:, now]
        self.ahead = AHEAD[AHEAD <= now - HISTORY - 4]

        def train(j):
            x, y, k_all = [], [], []
            for k in self.ahead:
                for t in range(HISTORY, now - k + 1):
                    change = block.real[:, t + k, j] - block.filled[:, t, j]
                    ok = np.isfinite(change)
                    x.append(np.column_stack([seen[t][0], seen[t][1][:, j]])[ok]); y.append(change[ok]); k_all.append(np.full(ok.sum(), k))
            x, y, k_all = np.concatenate(x), np.concatenate(y), np.concatenate(k_all)
            here = np.column_stack([seen[now][0], seen[now][1][:, j]])
            trees, linear = np.full((2, len(here), len(self.ahead)), np.nan)
            if len(y) < 1000:
                return trees, linear
            limits = {k: np.quantile(y[k_all == k], [0.01, 0.99]) if (k_all == k).any() else (0, 0) for k in self.ahead}
            y = np.clip(y, *np.array([limits[k] for k in k_all]).T)
            middle, spread = np.nan_to_num(np.nanmedian(x, axis=0)), np.nan_to_num(np.nanstd(x, axis=0)) + 1e-9
            scaled = lambda a: np.clip(np.nan_to_num((a - middle) / spread), -4, 4)
            use = np.random.default_rng(0).permutation(len(y))[:MOST_ROWS]
            with threadpool_limits(1):
                boosted = HistGradientBoostingRegressor(loss="absolute_error", max_iter=80, learning_rate=0.1, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=5,
                                                        max_bins=64, early_stopping=False, random_state=0).fit(np.column_stack([x, k_all])[use], y[use])
                for i, k in enumerate(self.ahead):
                    trees[:, i] = np.clip(boosted.predict(np.column_stack([here, np.full(len(here), k)])), *limits[k])
                    linear[:, i] = np.clip(Ridge(100).fit(scaled(x[k_all == k]), y[k_all == k]).predict(scaled(here)), *limits[k])
            return trees, linear

        with warnings.catch_warnings(), ThreadPoolExecutor(4) as pool:
            warnings.simplefilter("ignore", RuntimeWarning)
            done = list(pool.map(train, range(len(RESULTS))))
        self.points = {m: np.stack([d[i] for d in done], axis=-1) for i, m in enumerate(("boosted", "linear"))}  # country x ahead x result

    def change(self, model, count, half_life=HALF_LIFE):
        """Change since now for the next quarters: country x quarter x result, starting with 0"""
        steps = np.arange(count + 1)
        if model == "steady":
            return (self.normal - self.now)[:, None] * 0.5 * (1 - 0.5 ** (steps / half_life))[None, :, None]
        spots = np.r_[0, self.ahead]
        points = np.concatenate([np.zeros_like(self.points[model][:, :1]), self.points[model]], axis=1)
        right = np.clip(np.searchsorted(spots, steps), 1, len(spots) - 1)
        w = np.minimum((steps - spots[right - 1]) / (spots[right] - spots[right - 1]), 1)[None, :, None]  # stays the same after the last one
        return points[:, right - 1] * (1 - w) + points[:, right] * w


@lru_cache(maxsize=12)
def _train(now, mark):
    import sklearn
    file = sources.CACHE / "trained" / f"quarterly-{now}-{VERSION}-{sklearn.__version__}-{np.__version__}-{mark}.pickle"
    try:
        return pickle.loads(file.read_bytes())
    except Exception:  # not saved yet, or damaged
        pass
    model = Trained(now)
    sources._save(file, pickle.dumps(model))
    return model


def train(now):
    return _train(now, recent.dates()["downloaded"])


def swings(now):
    """How much each result usually moves within a year: country x result, known at the time"""
    past = load_block().real[:, max(0, now - 23):now + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        step = past[:, 4:] - past[:, :-4]
        out = np.sqrt(np.nanmean(step ** 2, axis=1))
    out[np.isfinite(step).sum(axis=1) < 6] = np.nan
    return out


@lru_cache(maxsize=1)
def load_errors():
    with np.load(FILE) as saved:
        return dict(models=list(saved["models"]), countries=list(saved["countries"]), origins=list(saved["origins"]), errors=saved["errors"].astype(float), swing=saved["swing"].astype(float))


def _factor(swing, typical, weight=SWING_WEIGHT):
    ratio = np.where(np.isfinite(swing), swing, typical) / typical
    return np.clip(ratio, *SWING_LIMITS) ** weight


def past_errors(models, code, swing, weight=SWING_WEIGHT):
    """Errors of the average of the models in other countries, fitted to how much this country swings. Past case x quarter ahead x result"""
    saved = load_errors()
    keep = [i for i, c in enumerate(saved["countries"]) if c != code]
    typical = np.nanmedian(saved["swing"].reshape(-1, len(RESULTS)), axis=0)
    errors = np.mean([saved["errors"][saved["models"].index(m)][keep] for m in models], axis=0)
    errors = errors / _factor(saved["swing"][keep], typical, weight)[:, :, None]
    return errors.reshape(-1, *errors.shape[2:]) * _factor(swing, typical, weight)


@dataclass
class Simulation:
    start: str
    table: pd.DataFrame  # quarter x result, the average of the chosen models
    low: pd.DataFrame  # in 80% of past cases, reality was between low and high
    high: pd.DataFrame
    models: dict
    runs: list  # a few examples of how reality could depart from the average
    carried: dict  # result -> the earlier quarter its starting value is from


def check_models(models):
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise DataError(f"Unknown quarterly model '{unknown[0]}'. Choose from {', '.join(MODELS)}")
    if not models:
        raise DataError("Choose at least one model")
    return [m for m in MODELS if m in models]


def last_quarter(code):
    """Number of a country's last quarter with any figures"""
    block = load_block()
    known = np.flatnonzero(np.isfinite(block.real[block.codes.index(code)]).any(axis=1)) if code in block.codes else []
    if len(known) == 0 or known[-1] < SHORTEST_TRAINING:
        raise DataError(f"The IMF has too few quarterly figures for {sources.find_country(code)[1]}. Use the yearly simulation")
    return int(known[-1])


def simulate(code, now, count, models=tuple(MODELS), seed=0):
    """Simulate count quarters after quarter number now, knowing nothing later"""
    models, block = check_models(models), load_block()
    if not SHORTEST_TRAINING <= now <= last_quarter(code):
        raise DataError(f"Choose a quarter from {block.quarters[SHORTEST_TRAINING]} to {block.quarters[last_quarter(code)]}")
    if not 1 <= count <= LONGEST:
        raise DataError(f"The simulation can be 1 to {LONGEST} quarters long")
    i, trained = block.codes.index(code), train(now)
    names = [str(q) for q in pd.period_range(block.quarters[now], periods=count + 1, freq="Q")]
    begin, usable = block.filled[i, now], np.isfinite(block.filled[i, now])
    paths = {m: begin + trained.change(m, count)[i] for m in models}
    middle = np.mean(list(paths.values()), axis=0)
    errors = past_errors(models, code, swings(now)[i])[:, :count]
    low, high = np.full((2, count + 1, len(RESULTS)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        enough = np.isfinite(errors).sum(axis=0) >= MINIMUM_CASES
        low[1:], high[1:] = (np.where(enough, middle[1:] + q, np.nan) for q in np.nanquantile(errors, [0.1, 0.9], axis=0))
    rng, runs = np.random.default_rng(seed), []
    whole = [np.flatnonzero(np.isfinite(errors[:, :, j]).all(axis=1)) for j in range(len(RESULTS))]
    together = np.flatnonzero(np.isfinite(errors[:, :, usable]).all(axis=(1, 2)))  # the same past case for all results, if there are enough
    for _ in range(EXAMPLES):
        path, case = middle.copy(), rng.choice(together) if len(together) >= MINIMUM_CASES else None
        for j in np.flatnonzero(usable):
            path[1:, j] = path[1:, j] + errors[case if case is not None else rng.choice(whole[j]), :, j] if case is not None or len(whole[j]) else np.nan
        runs.append(path)
    frame = lambda a: pd.DataFrame(from_scale(a), names, RESULTS).loc[:, usable]
    carried = {}
    for j in np.flatnonzero(usable & ~np.isfinite(block.real[i, now])):
        carried[RESULTS[j]] = block.quarters[int(np.flatnonzero(np.isfinite(block.real[i, :now, j]))[-1])]
    return Simulation(names[0], frame(middle), frame(low), frame(high), {m: frame(p) for m, p in paths.items()}, [frame(p) for p in runs], carried)


def measured(code):
    """What really happened: quarter x result, on the normal scale"""
    block = load_block()
    return pd.DataFrame(from_scale(block.real[block.codes.index(code)]), block.quarters, RESULTS)


# ---------- measuring the past errors
def _errors_from(now):
    block, trained = load_block(), Trained(now)
    count = min(LONGEST, len(block.quarters) - 1 - now)
    out = np.full((len(MODELS), len(block.codes), LONGEST, len(RESULTS)), np.nan)
    for m, name in enumerate(MODELS):
        out[m, :, :count] = block.real[:, now + 1:now + count + 1] - (block.filled[:, now][:, None] + trained.change(name, count)[:, 1:])
    return out, swings(now)


def measure():
    """Simulate every country from every second quarter since 2016, and save how far reality was away"""
    block = load_block()
    origins = list(range(SHORTEST_TRAINING, len(block.quarters) - 1, 2))
    with ProcessPoolExecutor(6) as pool:
        found = list(pool.map(_errors_from, origins))
    errors, swing = np.stack([f[0] for f in found], axis=2), np.stack([f[1] for f in found], axis=1)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, models=list(MODELS), countries=block.codes, origins=[block.quarters[o] for o in origins], errors=errors.astype(np.float16), swing=swing.astype(np.float32))
    sources._save(FILE, buffer.getvalue())
    load_errors.cache_clear()


def report():
    """Average misses compared with 'nothing changes', and the share of real values inside the 80% ranges of a country that was left out"""
    saved, block = load_errors(), load_block()
    average, rows = saved["errors"].mean(axis=0), {}
    origins = [block.quarters.index(o) for o in saved["origins"]]
    still = np.full(average.shape, np.nan)
    for a, o in enumerate(origins):
        count = min(LONGEST, len(block.quarters) - 1 - o)
        still[:, a, :count] = block.real[:, o + 1:o + count + 1] - block.filled[:, o][:, None]
    inside = np.full(average.shape, np.nan)
    typical = np.nanmedian(saved["swing"].reshape(-1, len(RESULTS)), axis=0)
    factor = _factor(saved["swing"], typical)[:, :, None]
    for c in range(len(saved["countries"])):
        others = np.delete(average / factor, c, axis=0).reshape(-1, LONGEST, len(RESULTS))
        low, high = np.nanquantile(others, [0.1, 0.9], axis=0)
        own = average[c] / factor[c]
        inside[c] = np.where(np.isfinite(own), (own >= low) & (own <= high), np.nan)
    for j, n in enumerate(RESULTS):
        row = {"countries": int(np.isfinite(average[..., j]).any(axis=(1, 2)).sum())}
        for h in (1, 4, 8, 12, 20):
            ok = np.isfinite(average[:, :, h - 1, j])
            base = np.abs(still[:, :, h - 1, j][ok]).mean()
            row[f"{h}q"] = f"{100 * (np.abs(average[:, :, h - 1, j][ok]).mean() / base - 1):+.0f}%"
        rows[n] = row | {"inside": f"{100 * np.nanmean(inside[..., j]):.0f}%"}
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.models.quarterly", description="Forecast a country quarter by quarter. Without a country: how good the models were in the past")
    parser.add_argument("country", nargs="?")
    parser.add_argument("--from", dest="start", help="forecast from an earlier quarter, such as 2023Q1, knowing nothing later")
    parser.add_argument("--quarters", type=int, default=8, help=f"1 to {LONGEST} (default 8)")
    parser.add_argument("--models", nargs="+", default=list(MODELS), help=f"one or more of: {', '.join(MODELS)}")
    parser.add_argument("--rebuild", action="store_true", help="measure the past errors again, about two minutes")
    a = parser.parse_args()
    if a.rebuild:
        measure()
    if not a.country:
        print("Average miss compared with assuming that nothing changes, by quarters ahead. Inside: share of real values inside the 80% range\n")
        print(report().to_string())
        return
    code, name = sources.find_country(a.country)
    last, quarters = last_quarter(code), load_block().quarters
    if a.start and a.start not in quarters:
        raise DataError(f"There are no figures for {a.start}. Choose a quarter from {quarters[SHORTEST_TRAINING]} to {quarters[last]}")
    s, real = simulate(code, quarters.index(a.start) if a.start else last, a.quarters, a.models), measured(code)
    end, rows = s.table.index[-1], {}
    for n in s.table:
        span = "-" if np.isnan(s.low[n][end]) else f"{s.low[n][end]:.1f} to {s.high[n][end]:.1f}"
        rows[", ".join(recent.QUARTERLY[n])] = {q: f"{s.table[n][q]:.1f}" for q in s.table.index[::max(1, a.quarters // 4)]} | {end: f"{s.table[n][end]:.1f}", f"80% range in {end}": span}
        if end in real.index:
            rows[", ".join(recent.QUARTERLY[n])][f"actual {end}"] = "-" if np.isnan(real[n][end]) else f"{real[n][end]:.1f}"
    print(f"{name}: quarterly forecast from {s.start} to {end}\n\n{pd.DataFrame.from_dict(rows, orient='index').to_string()}")
    if s.carried:
        print(f"\nNot published yet for {s.start}, so an earlier quarter is used: " + ", ".join(f"{recent.QUARTERLY[n][0].lower()} ({q})" for n, q in s.carried.items()))


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    from model4.models import quarterly  # so that saved models belong to the module, not to this script
    try:
        quarterly.main()
    except DataError as error:
        sys.exit(f"Error: {error}")
