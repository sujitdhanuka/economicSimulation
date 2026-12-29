"""A game on the page /play: guess how a hidden country went on, and compare with the model and with what really happened."""
import math
import random
import secrets
from collections import OrderedDict

import numpy as np

from ..data import DataError, load_country, sources
from ..models import simulate_future

STARTS = (1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015)
BEFORE, AFTER = 15, 10  # years shown, and years to guess
KEPT = 50  # rounds that are remembered
LOST = 25  # points lost for each point of growth a year that a guess is off
MEASURED = ("observed", "calculated", "interpolated")
_rounds = OrderedDict()


def _playable(code, start):
    """The country's data if everything that the game shows was measured"""
    try:
        data = load_country(code)
    except DataError:
        return None
    span = data.values.gdp_real.reindex(range(start - BEFORE, start + AFTER + 1))
    if span.isna().any() or not data.quality.gdp_real.loc[start - BEFORE:start + AFTER].isin(MEASURED).all():
        return None
    return data


def _average(first, last, years):
    return 100 * ((last / first) ** (1 / years) - 1)


def new_round(pick=None):
    pick = pick or random
    codes = list(sources.countries().code)
    for _ in range(500):
        code, start = pick.choice(codes), pick.choice(STARTS)
        data = _playable(code, start)
        if data is None or float(data.values.population[start]) < 1e6:
            continue
        try:
            data.starting_point(start)  # the model needs these
        except DataError:
            continue
        break
    else:
        raise DataError("No country with enough figures was found")
    name = secrets.token_hex(8)
    _rounds[name] = dict(code=code, start=start, result=None)
    while len(_rounds) > KEPT:
        _rounds.popitem(last=False)
    v, gdp = data.values, data.values.gdp_real
    region = sources.countries().set_index("code").region[code]
    clues = [("Region", region)]
    for n, label, show in (("gdp_per_head", "GDP per head", lambda x: f"${x:,.0f} (in 2015 prices)"), ("population", "People", lambda x: f"{x / 1e6:,.0f} million"), ("fixed_investment", "Investment", lambda x: f"{x:.0f}% of GDP"),
                           ("inflation", "Inflation", lambda x: f"{x:.0f}%"), ("agriculture_jobs", "Jobs in agriculture", lambda x: f"{x:.0f}% of all jobs")):
        if data.quality[n].get(start) in MEASURED and np.isfinite(v[n][start]):
            clues.append((f"{label} in {start}", show(float(v[n][start]))))
    return dict(id=name, start=start, end=start + AFTER, first=start - BEFORE, history=[round(100 * float(x / gdp[start]), 2) for x in gdp.loc[start - BEFORE:start]], clues=clues,
                past=round(_average(gdp[start - BEFORE], gdp[start], BEFORE), 2), recent=round(_average(gdp[start - 5], gdp[start], 5), 2))


def _round(name):
    if not isinstance(name, str) or name not in _rounds:
        raise DataError("This round is over. Start a new one")
    return _rounds[name]


def prepare(name):
    """Let the model make its forecast, which knows nothing after the start"""
    r = _round(name)
    if r["result"] is None:
        r["result"] = simulate_future(r["code"], AFTER, start=r["start"])
    return r


def points(guess, real):
    return max(round(100 - LOST * abs(guess - real)), 0)


def answer(name, guess):
    if isinstance(guess, bool) or not isinstance(guess, (int, float)) or not math.isfinite(guess) or not -20 <= guess <= 30:
        raise DataError("Guess a growth rate from -20 to 30% a year")
    r = prepare(name)
    data, start = load_country(r["code"]), r["start"]
    gdp, table = data.values.gdp_real, r["result"]
    index = lambda s: [round(100 * float(x / gdp[start]), 2) for x in s.loc[start:start + AFTER]]
    low = table.low.gdp_real.where(table.low.gdp_real.notna(), gdp[start])
    high = table.high.gdp_real.where(table.high.gdp_real.notna(), gdp[start])
    real, model = _average(gdp[start], gdp[start + AFTER], AFTER), table.growth()
    _rounds.pop(name, None)  # one guess for each round
    return dict(name=data.name, start=start, end=start + AFTER, real=index(gdp), model=index(table.table.gdp_real), low=index(low), high=index(high),
                guess=[round(100 * (1 + guess / 100) ** i, 2) for i in range(AFTER + 1)], growth=dict(real=round(real, 2), model=round(float(model), 2), guess=guess),
                points=dict(guess=points(guess, real), model=points(model, real)))
