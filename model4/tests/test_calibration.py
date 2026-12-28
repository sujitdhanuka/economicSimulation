"""Tests for calibration and accuracy. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.calibration import errors, fitting, groups, summary
from model4.calibration.accuracy import country_errors
from model4.data import load_country, sources
from model4.engine import Settings, demography, simulate


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


def test_test_countries_are_not_used_for_fitting():
    assert not set(groups.TRAINING) & set(groups.FINAL_TEST)
    assert "IND" not in groups.TRAINING
    assert len(set(groups.TRAINING)) == len(groups.TRAINING) == 76 and len(set(groups.FINAL_TEST)) == 36


def test_fitting_never_sees_results_after_2005():
    assert max(e for ends in fitting.FIT_RUNS.values() for e in ends) == 2005


def test_demographic_rule_ignores_later_years(monkeypatch):
    before = demography.fit_demography(1985)
    changed = tuple(pd.concat([t.loc[:1985], t.loc[1986:] * 3]) for t in demography._history())
    monkeypatch.setattr(demography, "_history", lambda: changed)
    demography.fit_demography.cache_clear()
    after = demography.fit_demography(1985)
    demography.fit_demography.cache_clear()
    assert before == after and before.cases >= demography.MIN_CASES


def test_demographic_rule_stays_in_range():
    rule = demography.fit_demography(1975)
    fertility, life = 6.0, 45.0
    for _ in range(150):
        fertility, life = rule.next(fertility, life, 5000)
        assert demography.LOWEST_FERTILITY <= fertility <= 9 and 30 < life <= demography.HIGHEST_LIFE_EXPECTANCY
    assert fertility < 3 and life > 65


def test_error_matches_a_direct_calculation():
    table = pd.DataFrame(country_errors("IND", {1975: (1993,)}), columns=["country", "start", "end", "result", "error", "guess"]).set_index("result")
    full, result = load_country("India").values, simulate(load_country("India", until=1975), 1975, 1993)
    rate = lambda s: 100 * np.log(s[1993] / s[1975]) / 18
    assert table.error["gdp_growth"] == pytest.approx(rate(result.gdp_real) - rate(full.gdp_real))
    assert table.error["exports"] == pytest.approx(result.exports[1993] - full.exports[1993])
    assert table.error["population"] == pytest.approx(100 * (result.population[1993] / full.population[1993] - 1))


def test_errors_and_summary():
    table = errors(["IND", "BRA"], {1985: (2003,)}, workers=2)
    assert set(table.country) == {"IND", "BRA"} and np.isfinite(table[["error", "guess_error"]].to_numpy()).all()
    assert summary(table).loc["GDP growth", "runs"] == 2


def test_a_value_must_help_every_group():
    now = pd.Series([1.0, 1.0, 1.0, 1.0])
    assert fitting.choose(now, {1: pd.Series([0.2, 0.2, 0.2, 1.1]), 2: pd.Series([0.9, 0.9, 0.9, 0.9])}) == 2
    assert fitting.choose(now, {1: pd.Series([0.2, 0.2, 0.2, 1.1])}) is None
    assert fitting.choose(now, {1: pd.Series([0.999] * 4)}) is None  # too small a gain


def test_every_candidate_is_a_setting():
    assert all(hasattr(Settings(), name) for name in fitting.CANDIDATES)
