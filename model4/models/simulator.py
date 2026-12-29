"""Simulates a country with one or more models, many times, after learning from the training years."""
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import DataError, load_country, recent
from ..data.country import read_overrides
from ..engine.growth import simulate
from ..forecast.past_errors import FORECAST, from_scale, to_scale, usual_swing
from ..forecast.scenarios import DOUBT, Scenario, apply, outside_path, varied
from . import learned
from .panel import NAMES, history, load_panel
from .runs import PastErrors, wider

MODELS = {
    "economic": ("Economic model", "Growth theory: capital, workers, skills and productivity, with balanced accounts"),
    "boosted": ("Boosted trees", "Machine learning: many small decision trees, each correcting the ones before"),
    "neural": ("Neural network", "Machine learning: the average of five small networks"),
    "similar": ("Similar countries", "Finds the 60 past situations most like this one and follows what happened next"),
}
DEFAULT = ("economic", "boosted")
SHORTEST_TRAINING = 10
RUNS = (20, 5000)
EXAMPLES = 5
DRAWS = 24  # effect sizes tried for a scenario. Each is used for as many of the runs
GDP, HEAD, PEOPLE = learned.GDP, learned.HEAD, learned.PEOPLE
SECTORS = ["agriculture", "industry", "services"]
SPENDING = [NAMES.index(n) for n in ("household_consumption", "fixed_investment", "government_consumption", "exports", "imports")]
GAP_FADE = 0.8  # part of a gap in the published figures that is left a year later
SIGN = np.array([1, 1, 1, 1, -1])  # imports are bought from others, so they are taken off


@dataclass
class Simulation:
    start: int
    end: int
    table: pd.DataFrame  # the average of the chosen models: year x result
    low: pd.DataFrame  # 80% of the runs are between low and high
    high: pd.DataFrame
    models: dict  # model -> its own table
    runs: np.ndarray  # the first few runs: run x year x result
    count: int
    economic: pd.DataFrame = field(repr=False, default=None)  # the complete economic model, with its accounts
    chances: dict = field(default_factory=dict)  # in how many of the runs something happens, %

    def growth(self, table=None):
        """Average GDP growth, % per year"""
        last = (self.table if table is None else table).gdp_real[self.end]
        return 100 * ((last / self.table.gdp_real[self.start]) ** (1 / (self.end - self.start)) - 1)


def check_models(models):
    models = list(dict.fromkeys(models))
    if not models:
        raise DataError("Choose at least one model")
    for m in models:
        if m not in MODELS:
            raise DataError(f"Unknown model '{m}'. Choose from {', '.join(MODELS)}")
    return [m for m in MODELS if m in models]


def check_training(first, last):
    if first < learned.FIRST:
        raise DataError(f"The training years can start in {learned.FIRST} at the earliest")
    if last - first < SHORTEST_TRAINING:
        raise DataError(f"Train on at least {SHORTEST_TRAINING} years, so that the models can see how things develop")


@lru_cache(maxsize=64)
def _errors(models, code):
    return PastErrors(models, (code,))


def _scaled(table):
    return np.column_stack([to_scale(n, table[n].to_numpy(float)) for n in NAMES])


def _scaled_levels(levels):
    return np.stack([to_scale(n, levels[..., j]) for j, n in enumerate(NAMES)], axis=-1)


def _levels(scaled):
    return np.stack([from_scale(n, scaled[..., j]) for j, n in enumerate(NAMES)], axis=-1)


def add_up(scaled):
    """Make spending add up to GDP: consumption + investment + government + exports - imports = 100% of GDP.

    scaled: ... x year x result, starting with the start year. Published figures don't always add up. As in the economic model, that
    gap fades. Every part changes by the same percentage: up when too little is spent, with imports going down, and the other way around"""
    parts = np.stack([from_scale(NAMES[j], scaled[..., j]) for j in SPENDING], axis=-1)
    total = (parts * SIGN).sum(axis=-1)
    target = 100 + (total[..., :1] - 100) * GAP_FADE ** np.arange(total.shape[-1])
    share = np.clip((target - total) / parts.sum(axis=-1), -0.9, 0.9)
    out = scaled.copy()
    for k, j in enumerate(SPENDING):
        out[..., j] = np.where(np.isfinite(share), to_scale(NAMES[j], parts[..., k] * (1 + SIGN[k] * share)), scaled[..., j])
    return out


def _table(scaled, years, total):
    """Back to normal units. The sectors keep adding up to the same total"""
    table = pd.DataFrame(_levels(scaled), index=years, columns=NAMES)
    return table.assign(**{n: table[n] * total / table[SECTORS].sum(axis=1) for n in SECTORS})


def simulate_models(known, start, end, models=DEFAULT, runs=500, first=learned.FIRST, settings=FORECAST, outside=None, plain=None, seed=0, carry=False, others_sizes=()):
    """Simulate from start to end.

    known: a CountryData with nothing later than the start. first: the first training year of the learned models.
    settings, outside: changes for the economic model. plain: the CountryData without values changed by the user, if any.
    others_sizes: (settings, outside) with other possible sizes of the changes. The runs are spread over them, the middle stays.
    carry: the start year is only partly known, so the learned models see last year's values for the rest.
    The learned models don't know about changed values, scenarios or the world economy. They get the effect that the economic model finds.
    """
    models = check_models(models)
    check_training(first, start)
    if not RUNS[0] <= runs <= RUNS[1]:
        raise DataError(f"The number of runs must be from {RUNS[0]} to {RUNS[1]}")
    economic = simulate(known, start, end, settings, outside=outside)
    years, central = economic.index, {"economic": _scaled(economic)}
    others = [m for m in models if m != "economic"]
    if others:
        base = economic
        if plain is not None or outside is not None or settings != FORECAST:
            base = simulate(plain or known, start, end, FORECAST)
        effect = central["economic"] - _scaled(base)
        past = history(plain or known, first, start)[None]
        if carry:
            past[0, -1] = np.where(np.isfinite(past[0, -1]), past[0, -1], past[0, -2])
        for m in others:
            change = learned.path(learned.train(m, first, min(start, learned.FIRST + load_panel().values.shape[1] - 1)), past, end - start)[0]
            change[:, HEAD] = change[:, GDP] - change[:, PEOPLE]
            central[m] = _scaled(base.iloc[:1]) + change + effect
            central[m] = add_up(central[m])
    middle = np.mean([central[m] for m in models], axis=0)
    if len(models) > 1:
        middle = add_up(middle)
    total = float(economic[SECTORS].iloc[0].sum())

    source = plain or known
    swing = np.array([usual_swing(source, start, n) for n in NAMES])
    noise = _errors(tuple(models), known.code).sample(runs, end - start, swing, seed)
    noise *= wider(models, first, start, end - start)
    noise[:, :, HEAD] = noise[:, :, GDP] - noise[:, :, PEOPLE]  # so that each run is consistent
    chances = {}
    if others_sizes:
        central_economic = _scaled(economic)
        shifts = np.stack([_scaled(simulate(known, start, end, s, outside=o)) for s, o in others_sizes]) - central_economic
        noise += shifts[np.arange(runs) % len(shifts), 1:]
        effects = shifts[:, -1, GDP] + central_economic[-1, GDP] - _scaled(simulate(known, start, end, FORECAST))[-1, GDP]
        chances["change_lowers"] = 100 * float((effects < -1e-6).mean())
        chances["change_low"], chances["change_high"] = (100 * float(np.expm1(x)) for x in np.quantile(effects, [0.1, 0.9]))
    paths = np.concatenate([np.repeat(_levels(middle[:1])[None], runs, axis=0), _levels(middle[1:] + noise)], axis=1)
    low, high = np.quantile(paths, [0.1, 0.9], axis=0)
    gdp = paths[:, :, GDP]
    if np.isfinite(gdp).all():
        chances |= {"smaller": 100 * float((gdp[:, -1] < gdp[:, 0]).mean()), "shrinks": 100 * float((np.diff(gdp, axis=1) < 0).any(axis=1).mean())}
    # the start is known, and results without any past errors have no range
    unknown = ~np.isfinite(low) | (high - low <= 0)
    low[unknown], high[unknown] = np.nan, np.nan
    examples = _levels(add_up(_scaled_levels(paths[:EXAMPLES])))
    alone = {m: _table(central[m], years, total) for m in models}
    table = alone[models[0]] if len(models) == 1 else _table(middle, years, total)
    return Simulation(start, end, table, pd.DataFrame(low, years, NAMES), pd.DataFrame(high, years, NAMES), alone, examples, runs, economic, chances)


def simulate_past(country, first, start, end=None, models=DEFAULT, runs=500, overrides=None, guided=False, seed=0):
    """Learn from the years first to start, then simulate the years after it. guided: use the actual world growth and oil price"""
    full = load_country(country)
    end = end or full.last_data_year
    if not start < end <= full.last_data_year:
        raise DataError(f"The training years must end before {end}, and {full.name} has data up to {full.last_data_year}")
    plain = load_country(country, until=start)
    known = load_country(country, overrides, until=start) if overrides is not None else plain
    outside = full.values[["world_growth", "oil_price"]] if guided else None
    return simulate_models(known, start, end, models, runs, first, outside=outside, plain=plain if overrides is not None else None, seed=seed)


def with_estimates(country, overrides=None):
    """The IMF's estimates up to this year as own values, with the user's own values on top"""
    table = recent.estimates(load_country(country))
    if overrides is None:
        return table
    own = read_overrides(overrides) if not isinstance(overrides, pd.DataFrame) else overrides
    return pd.concat([table, own]).drop_duplicates(["year", "variable"], keep="last")


def simulate_future(country, years=10, models=DEFAULT, runs=500, overrides=None, scenario=Scenario(), seed=0, start=None, estimates=False, doubt=DOUBT):
    """The standard forecast: learn from all years, then simulate the coming ones.

    start: forecast from an earlier year, knowing nothing later. estimates: start from the IMF's estimates for this year instead of the last measured year.
    doubt: how unsure the size of assumed changes is. 0.5 = 80% sure that it is within 50% of what was entered"""
    if not 0 <= doubt <= 1:
        raise DataError("The doubt about a change must be from 0 to 100%")
    scenario = scenario.used().check()
    if estimates and start is not None:
        raise DataError("A forecast starts either from an earlier year or from this year's estimates")
    base = with_estimates(country) if estimates else None  # values that everyone gets, so they are not a change by the user
    values = with_estimates(country, overrides) if estimates else overrides
    known = load_country(country, values, until=start)
    start = known.last_data_year if start is None else start
    known.starting_point(start)
    scenario.check(start, start + years)
    plain = None
    if overrides is not None and known.code:  # the learned models see the published history, unless there is none
        try:
            plain = load_country(country, base, until=start)
            plain.starting_point(start)
        except DataError:
            plain = None
    sizes = [(replace(apply(s, FORECAST), strength=strength), outside_path(s, known, start, years)) for s, strength in varied(scenario, DRAWS, doubt)] if scenario != Scenario() else ()
    return simulate_models(known, start, start + years, models, runs, learned.FIRST, apply(scenario, FORECAST), outside_path(scenario, known, start, years), plain, seed, estimates, sizes)
