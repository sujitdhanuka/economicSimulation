"""Measures how wrong each model has been in the past. Every model only sees data up to the start of each simulation."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..calibration.groups import FINAL_TEST, TRAINING
from ..data import DataError, load_country
from ..engine.growth import simulate
from ..forecast.past_errors import FORECAST, RESULTS, usual_swing
from . import learned
from .panel import FIRST, NAMES, fill_between, load_panel
from .runs import PastErrors, load_errors, save_errors
from .simulator import MODELS, _scaled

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
        begin[i] = np.where(measured, result[0], np.nan)
        errors[i, :last - start] = np.where(measured, real[start - FIRST + 1:last - FIRST + 1] - result[1:], np.nan)
        swings[i] = [usual_swing(known, start, n) for n in NAMES]
    return errors, swings, begin


def _learned(job):
    kind, start, countries = job
    panel = load_panel()
    rows = [panel.codes.index(c) for c in countries]
    last = min(FIRST + panel.values.shape[1] - 1, start + AHEAD)
    change = learned.path(learned.train(kind, FIRST, start), fill_between(panel.values[rows, :start - FIRST + 1]), last - start)
    change[:, :, learned.HEAD] = change[:, :, learned.GDP] - change[:, :, learned.PEOPLE]
    out = np.full((len(rows), AHEAD, len(NAMES)), np.nan)
    out[:, :last - start] = panel.values[rows, start - FIRST + 1:last - FIRST + 1] - change[:, 1:]  # the start level is taken off by the caller
    return out


def rebuild(workers=None):
    """Simulate the past of 112 countries with every model and save the errors"""
    countries = TRAINING + FINAL_TEST
    load_panel()
    with ProcessPoolExecutor(workers or max((os.cpu_count() or 2) // 2, 1)) as pool:
        economic = list(pool.map(_economic, countries))
    errors, swing, begin = (np.stack([e[k] for e in economic]) for k in range(3))
    parts, kinds = [errors], [m for m in MODELS if m != "economic"]
    jobs = [(kind, start, countries) for kind in kinds for start in STARTS]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(_learned, jobs))
    for kind in kinds:
        made = np.stack([r for r, job in zip(results, jobs) if job[0] == kind], axis=1) - begin[:, :, None, :]
        parts.append(np.where(np.isfinite(errors), made, np.nan))  # the same cases for every model
    save_errors(["economic", *kinds], countries, STARTS, np.stack(parts), swing)
    load_errors.cache_clear()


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
