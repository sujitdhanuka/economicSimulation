"""Tests for the learned models, training years and repeated runs. They never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.calibration.groups import FINAL_TEST, TRAINING
from model4.data import DataError, load_country, sources
from model4.engine import simulate
from model4.forecast.past_errors import FORECAST
from model4.forecast.scenarios import Scenario
from model4.models import MODELS, learned, panel, simulate_future, simulate_past, testing
from model4.models.panel import NAMES
from model4.models.runs import MOST_WIDER, PastErrors, load_errors, wider
from model4.models.simulator import SECTORS, add_up


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def india():
    return simulate_past("India", 1975, 2000, models=list(MODELS), runs=1000)


@pytest.mark.parametrize("kind", learned.KINDS)
def test_models_never_see_later_years(kind, monkeypatch):
    real = panel.load_panel()
    fake = real.values.copy()
    fake[:, 1990 - panel.FIRST + 1:] = np.random.default_rng(1).normal(size=fake[:, 1990 - panel.FIRST + 1:].shape)
    past = real.values[:5, :1990 - panel.FIRST + 1]
    before = learned.path(learned.KINDS[kind](1965, 1990), past, 20)
    monkeypatch.setattr(learned, "load_panel", lambda: panel.Panel(real.codes, fake))
    assert np.allclose(before, learned.path(learned.KINDS[kind](1965, 1990), past, 20))


def test_training_years_matter():
    past = panel.load_panel().values[:5, 1975 - panel.FIRST:1995 - panel.FIRST + 1]
    long, short = (learned.path(learned.SimilarCountries(first, 1995), past, 10) for first in (1960, 1980))
    assert not np.allclose(long, short)


def test_economic_model_alone_is_the_engine():
    s = simulate_past("India", 1975, 2000, models=["economic"], runs=50)
    engine = simulate(load_country("India", until=2000), 2000, s.end, FORECAST)
    assert np.allclose(s.table[NAMES], engine[NAMES], rtol=1e-6, atol=1e-6)


def test_paths_are_not_straight_lines(india):
    growth = {m: np.diff(np.log(t.gdp_real)) for m, t in india.models.items()}
    assert all(g.std() > 0.001 for g in growth.values())
    runs = np.diff(np.log(india.runs[:, :, NAMES.index("gdp_real")]), axis=1)
    assert runs.std(axis=1).min() > 0.005  # single runs have good and bad years


def test_results_fit_together(india):
    total = india.table[["agriculture", "industry", "services"]].sum(axis=1)
    assert np.allclose(total, total.iloc[0])
    for t in (india.models["boosted"], india.models["neural"]):
        assert np.allclose(t.gdp_per_head * t.population / t.gdp_real, (t.gdp_per_head * t.population / t.gdp_real).iloc[0], rtol=1e-6)
    gdp, head, people = (india.runs[:, :, NAMES.index(n)] for n in ("gdp_real", "gdp_per_head", "population"))
    assert np.allclose(head * people / gdp, (head * people / gdp)[:, :1], rtol=1e-6)


def spending(t):
    return t.household_consumption + t.fixed_investment + t.government_consumption + t.exports - t.imports


def test_spending_adds_up_to_gdp(india):
    future = simulate_future("Viet Nam", models=list(MODELS), runs=50)
    for s in (india, future):
        runs = [pd.DataFrame(r, s.table.index, NAMES) for r in s.runs]
        for t in (s.table, *s.models.values(), *runs):
            total = spending(t)
            assert np.allclose(total, 100 + (total.iloc[0] - 100) * 0.8 ** np.arange(len(t)), atol=0.1)  # a gap in the published figures fades
            assert t[SECTORS].min().min() > 0 and t.imports.min() > 0


def test_adding_up_moves_every_part_by_the_same_percentage():
    before = pd.Series(0.0, NAMES)
    before[["household_consumption", "fixed_investment", "government_consumption", "exports", "imports"]] = 70, np.log(30), np.log(12), np.log(50), np.log(40)
    start = before.copy()
    start["household_consumption"] = 48  # adds up to 100
    after = pd.Series(add_up(np.stack([start, before]))[1], NAMES)
    assert after.household_consumption / 70 == pytest.approx(np.exp(after.exports) / 50) == pytest.approx(2 - np.exp(after.imports) / 40)
    assert after.gdp_real == 0 and after.household_consumption < 70


def test_short_training_makes_the_ranges_wider():
    full, short = (simulate_past("India", first, 2000, 2005, ["boosted"], 1000) for first in (1960, 1990))
    width = [np.log(s.high.gdp_real / s.low.gdp_real)[2005] for s in (full, short)]
    assert width[1] > 1.02 * width[0]
    models = ("economic", "boosted")
    assert (wider(models, 1960, 2000, 30) == 1).all() and (wider(("economic",), 1990, 2000, 30) == 1).all()
    ten, later = wider(models, 1990, 2000, 30), wider(models, 1970, 2000, 30)
    assert ten.shape == (30, len(NAMES)) and ten.min() >= 1 and ten.max() <= MOST_WIDER and ten.mean() > later.mean()


def test_ranges_and_runs(india):
    after = slice(2001, None)
    assert (india.low.loc[after] < india.high.loc[after]).all().all()
    assert np.isfinite(india.table.to_numpy()).all() and np.isfinite(india.runs).all()
    same = simulate_past("India", 1975, 2000, models=list(MODELS), runs=1000)
    assert same.high.equals(india.high)  # the same question gives the same answer
    more = simulate_past("India", 1975, 2000, models=list(MODELS), runs=4000)
    assert np.allclose(np.log(more.high.gdp_real[2025]), np.log(india.high.gdp_real[2025]), atol=0.06)


def test_own_errors_are_left_out():
    saved = load_errors()
    assert set(saved["countries"]) == set(TRAINING + FINAL_TEST) and saved["models"] == list(MODELS)
    assert len(PastErrors(["economic"], ("BRA",)).errors) == len(PastErrors(["economic"]).errors) - len(saved["starts"])


@pytest.mark.parametrize("models", [["economic", "boosted"], list(MODELS)])
def test_reality_is_inside_the_range_80_percent_of_the_time(models):
    inside, cases = testing.coverage(models)
    assert 77 < 100 * inside.sum() / cases.sum() < 84
    for years in (5, 20, 40):
        assert 74 < 100 * inside[years - 1, 0] / cases[years - 1, 0] < 86


def test_the_standard_choice_beats_the_economic_model_on_unseen_countries():
    alone, both = testing.accuracy(["economic"]), testing.accuracy(["economic", "boosted"])
    assert (both[:, 0] < 0.93 * alone[:, 0]).all()
    assert (np.exp(np.log(both / alone).mean(axis=1)) < 0.98).all()


def test_saved_errors_match_the_current_models():
    """Fails when a model changed. Then run: python -m model4.models --rebuild"""
    saved = load_errors()
    at = saved["countries"].index("IND") if "IND" in saved["countries"] else saved["countries"].index("BRA")
    code = saved["countries"][at]
    real, i = panel.load_panel(), saved["starts"].index(2000)
    row = real.values[real.codes.index(code)]
    for m in MODELS:
        s = simulate_past(code, panel.FIRST, 2000, models=[m], runs=20)
        for n in ("gdp_real", "fertility", "exports"):
            j = NAMES.index(n)
            made = row[2010 - panel.FIRST, j] - panel.to_scale(n, s.table[n][2010])
            assert made == pytest.approx(saved["errors"][k := saved["models"].index(m), at, i, 9, j], abs=0.01), (m, n, k)


def test_scenarios_change_every_model_the_same_way():
    plain, more = (simulate_future("Kenya", 10, ["economic", "similar"], 50, scenario=Scenario(investment=x)) for x in (0, 5))
    effect = {m: np.log(more.models[m].gdp_real / plain.models[m].gdp_real).iloc[-1] for m in plain.models}
    assert effect["economic"] > 0.01 and effect["similar"] == pytest.approx(effect["economic"], rel=1e-3)


@pytest.mark.parametrize("options, text", [
    (dict(first=1995), "at least 10"), (dict(first=1950), "1960"), (dict(models=[]), "at least one"), (dict(models=["magic"]), "Unknown model"), (dict(runs=5), "from 20"), (dict(start=2030), "before")])
def test_clear_messages(options, text):
    with pytest.raises(DataError, match=text):
        simulate_past("India", **{"first": 1975, "start": 2000, **options})


def test_damaged_saved_model_is_trained_again(tmp_path, monkeypatch):
    trained = []

    class Quick(learned.SimilarCountries):
        def fit(self):
            trained.append(1)
            super().fit()
    monkeypatch.setitem(learned.KINDS, "quick", Quick)
    monkeypatch.setattr(learned, "stamp", lambda: "test")
    real = panel.load_panel()
    monkeypatch.setattr(learned, "load_panel", lambda: real)
    monkeypatch.setattr(learned.sources, "CACHE", tmp_path)
    monkeypatch.setattr(learned.pickle, "dumps", lambda model: b"damaged")
    for _ in range(2):
        learned.train.cache_clear()
        learned.train("quick", 1980, 1995)
    learned.train.cache_clear()
    assert len(trained) == 2
