"""Measures how wrong each model has been in the past. Every model only sees data up to the start of each simulation."""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..calibration.groups import FINAL_TEST, TRAINING
from ..data import DataError, load_country
from ..engine.growth import simulate
from ..forecast.past_errors import FORECAST, RESULTS, usual_swing
from . import learned
from .panel import FIRST, NAMES, fill_between, load_panel
from .runs import MOST_WIDER, PERIODS, WINDOWS, PastErrors, load_errors, save_errors
from .simulator import MODELS, _scaled, add_up, check_models

STARTS = list(range(1975, 2021, 5))
AHEAD = 50


def _economic(country):
    """Errors and usual swings of one country in the economic model"""
    errors, swings = np.full((len(STARTS), AHEAD, len(NAMES)), np.nan), np.full((len(STARTS), len(NAMES)), np.nan)
    begin = np.full((len(STARTS), len(NAMES)), np.nan)
    full, panel = load_country(country), load_panel()
    real = panel.values[panel.codes.index(country)]
    for i, start in enumerate(STARTS):
        try:
            full.starting_point(start)
            known = load_country(country, until=start)
            last = min(full.last_data_year, start + AHEAD)
            result = _scaled(simulate(known, start, last, FORECAST))
        except DataError:
            continue  # not enough data for this start year
        measured = np.array([known.quality.at[start, RESULTS[n][0]] in ("observed", "calculated") for n in NAMES])
        begin[i] = result[0]
        errors[i, :last - start] = np.where(measured, real[start - FIRST + 1:last - FIRST + 1] - result[1:], np.nan)
        swings[i] = [usual_swing(known, start, n) for n in NAMES]
    return errors, swings, begin


def _learned(job):
    kind, start, first, countries = job
    panel = load_panel()
    rows = [panel.codes.index(c) for c in countries]
    last = min(FIRST + panel.values.shape[1] - 1, start + AHEAD)
    change = learned.path(learned.train(kind, first, start) if first == FIRST else learned.KINDS[kind](first, start),
                          fill_between(panel.values[rows, first - FIRST:start - FIRST + 1]), last - start)
    change[:, :, learned.HEAD] = change[:, :, learned.GDP] - change[:, :, learned.PEOPLE]
    out = np.full((len(rows), AHEAD + 1, len(NAMES)), np.nan)
    out[:, :last - start + 1] = change
    return out


def _run_learned(jobs, begin, real):
    """The error of each job: country x years ahead x result"""
    with ProcessPoolExecutor(4) as pool:
        changes = pool.map(_learned, jobs)
        at = [STARTS.index(start) for _, start, _, _ in jobs]
        return [real[:, i] - add_up(begin[:, i, None] + change)[:, 1:] for i, change in zip(at, changes)]


def extra_error(errors, short, countries=None):
    """How much wider ranges must be after training on fewer years: group of models x training length x period x result.

    errors: model x country x start x years ahead x result. short: the same for the learned models, with a training length in front"""
    learners, groups = [m for m in MODELS if m != "economic"], []
    keep = slice(None) if countries is None else countries
    out = []
    for size in range(1, len(MODELS) + 1):
        for group in itertools.combinations(MODELS, size):
            if group == ("economic",):
                continue
            full = np.mean([errors[list(MODELS).index(m)][keep] for m in group], axis=0)
            rows = []
            for w in range(len(WINDOWS)):
                part = np.mean([errors[0][keep] if m == "economic" else short[w, learners.index(m)][keep] for m in group], axis=0)
                both = np.isfinite(part) & np.isfinite(full)
                a, b = (np.where(both, np.abs(x), np.nan) for x in (part, full))
                rows.append([np.nanquantile(a[:, :, p - 1:q], 0.8, axis=(0, 1, 2)) / np.nanquantile(b[:, :, p - 1:q], 0.8, axis=(0, 1, 2)) for p, q in PERIODS])
            groups.append("+".join(group))
            out.append(rows)
    return groups, np.clip(np.nan_to_num(np.array(out), nan=1.0), 1, MOST_WIDER)


def measure_short(errors, begin, real, countries):
    """Errors of the learned models after training on fewer years"""
    learners = [m for m in MODELS if m != "economic"]
    jobs = [(kind, start, start - w, countries) for w in WINDOWS for kind in learners for start in STARTS if start - w > FIRST]
    short = np.full((len(WINDOWS), len(learners), *errors.shape), np.nan, np.float32)
    for (kind, start, first, _), e in zip(jobs, _run_learned(jobs, begin, real)):
        i = STARTS.index(start)
        short[WINDOWS.index(start - first), learners.index(kind), :, i] = np.where(np.isfinite(errors[:, i]), e, np.nan)
    return short


def rebuild(workers=None):
    """Simulate the past of 112 countries with every model and save the errors"""
    countries = TRAINING + FINAL_TEST
    load_panel()
    with ProcessPoolExecutor(workers or max((os.cpu_count() or 2) // 2, 1)) as pool:
        economic = list(pool.map(_economic, countries))
    errors, swing, begin = (np.stack([e[k] for e in economic]) for k in range(3))
    panel, real = load_panel(), np.full(errors.shape, np.nan)
    rows = [panel.codes.index(c) for c in countries]
    for i, start in enumerate(STARTS):
        part = panel.values[rows, start - FIRST + 1:start - FIRST + 1 + AHEAD]
        real[:, i, :part.shape[1]] = part
    parts, kinds = [errors], [m for m in MODELS if m != "economic"]
    jobs = [(kind, start, FIRST, countries) for kind in kinds for start in STARTS]
    results = _run_learned(jobs, begin, real)
    for kind in kinds:
        made = np.stack([r for r, job in zip(results, jobs) if job[0] == kind], axis=1)
        parts.append(np.where(np.isfinite(errors), made, np.nan))  # the same cases for every model
    every, short = np.stack(parts), measure_short(errors, begin, real, countries)
    save_errors(["economic", *kinds], countries, STARTS, every, swing, *extra_error(every, short))
    load_errors.cache_clear()
    return every, short


def accuracy(models, countries=FINAL_TEST, ahead=(5, 10, 20, 30)):
    """The average absolute error on the scale of each result: years ahead x result"""
    saved = load_errors()
    rows = [saved["countries"].index(c) for c in countries]
    errors = np.mean([saved["errors"][saved["models"].index(m)][rows] for m in models], axis=0)
    return np.array([np.nanmean(np.abs(errors[:, :, k - 1]), axis=(0, 1)) for k in ahead])


def coverage(models, groups=8):
    """How often reality was inside the 80% range, with ranges made without the country. Years ahead x result"""
    saved = load_errors()
    inside, cases = 0, 0
    for g in range(groups):
        tested = saved["countries"][g::groups]
        past = PastErrors(models, tested)
        rows = [saved["countries"].index(c) for c in tested]
        errors = np.mean([saved["errors"][saved["models"].index(m)][rows] for m in models], axis=0)
        factor = past.factor(saved["swing"][rows])[:, :, None, :]
        ok = np.isfinite(errors)
        inside = inside + ((errors >= past.low * factor) & (errors <= past.high * factor) & ok).sum(axis=(0, 1))
        cases = cases + ok.sum(axis=(0, 1))
    return inside, cases


def show_coverage(models):
    inside, cases = coverage(check_models(models))
    table = pd.DataFrame({f"{h} years": 100 * inside[h - 1] / np.maximum(cases[h - 1], 1) for h in (1, 5, 10, 20, 30, 40)}, index=NAMES)
    print("Reality inside the 80% range, in %. Each country is tested with ranges made from the others\n\n" + table.round().to_string())
    print(f"\nAll together: {100 * inside.sum() / cases.sum():.0f}%")
