"""All countries' measured history as one block of numbers: country x year x result. The learned models are trained on it."""
import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import sources
from ..engine.history import actual_values
from ..forecast.past_errors import RESULTS, to_scale

NAMES = list(RESULTS)
FIRST = sources.FIRST_YEAR
MEASURED = ("observed", "calculated", "interpolated", "user")


@dataclass
class Panel:
    codes: list
    values: np.ndarray  # country x year (from FIRST) x result, on the scale of each result. NaN where nothing was measured


def _on_scale(table, years):
    real = actual_values(table).reindex(years)
    return np.column_stack([to_scale(n, real[n].to_numpy(float)) for n in NAMES])


@lru_cache(maxsize=2)
def _load(folder, mark):
    path = folder / "panel.npz"
    if path.exists():
        try:
            with np.load(path) as saved:
                if str(saved["stamp"]) == mark:
                    return Panel(list(saved["codes"]), saved["values"].astype(float))
        except (OSError, ValueError, KeyError):
            pass  # damaged: made again below
    codes, blocks = [], []
    for file in sorted((folder / "countries").glob("*.csv")):
        table = sources.country_series(file.stem)[0]
        last = table.gdp_real.last_valid_index()
        if last is None:
            continue
        table["services"] = table.services.fillna(100 - table.agriculture - table.industry)
        codes.append(file.stem)
        blocks.append(_on_scale(table, range(FIRST, sources.date.today().year + 1)))
    values = np.stack(blocks)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, stamp=mark, codes=np.array(codes), values=values.astype(np.float32))
    sources._save(path, buffer.getvalue())
    return Panel(codes, values)


def stamp():
    """Changes when a country is downloaded again. Uses the sizes, because copying the folder changes the dates"""
    files = sorted((sources.CACHE / "countries").glob("*.csv"))
    return f"{sources.CODES}-{hashlib.md5(str([(f.stem, f.stat().st_size) for f in files]).encode()).hexdigest()[:10]}"


def load_panel():
    return _load(sources.CACHE, stamp())


def fill_between(block):
    """Fill gaps between two measured years of the same country, using only the years in the block. Up to 6 years long"""
    block = block.copy()
    years = np.arange(block.shape[1])
    for i, j in zip(*np.nonzero(np.isnan(block).any(axis=1) & np.isfinite(block).any(axis=1))):
        line = block[i, :, j]
        known = years[np.isfinite(line)]
        for a, b in zip(known[:-1], known[1:]):
            if 1 < b - a <= 6:
                line[a:b] = np.interp(years[a:b], (a, b), (line[a], line[b]))
    return block


def history(data, first, last):
    """One country's measured years, shaped like one row of the panel"""
    span = range(first, last + 1)
    table = _on_scale(data.values, span)
    for j, name in enumerate(NAMES):
        ok = data.quality[RESULTS[name][0]].reindex(span).isin(MEASURED).to_numpy()
        table[~ok, j] = np.nan
    return table
