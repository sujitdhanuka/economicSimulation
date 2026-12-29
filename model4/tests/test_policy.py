"""Tests for the short-term policy effects. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.calibration import policy as evidence
from model4.data import DataError, load_country, sources
from model4.engine import check_accounts, simulate
from model4.engine.events import Plan
from model4.engine.policy import RATE, SPENDING, demand, effects
from model4.forecast import Scenario, forecast
from model4.forecast.past_errors import FORECAST
from model4.forecast.scenarios import LIMITS, apply
from model4.forecast.unemployment import forecast_unemployment


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


def engine(code, **changes):
    data = load_country(code)
    return simulate(data, data.last_data_year, data.last_data_year + 10, apply(Scenario(**changes), FORECAST))


def plan(years=10, **sizes):
    return Plan(sizes, (), 0, years)


def gap(code, **changes):
    """GDP compared with no policy change, %"""
    return (100 * (engine(code, **changes).gdp_real / engine(code).gdp_real - 1)).to_numpy()


@pytest.mark.parametrize("code", ["IND", "USA", "NGA"])
@pytest.mark.parametrize("changes, sign", [({"spending": 2}, 1), ({"spending": -2}, -1), ({"rate": 2}, -1), ({"rate": -2}, 1)])
def test_effects_have_the_right_sign_and_fade(code, changes, sign):
    path = sign * gap(code, **changes)
    assert path[0] == 0 and path.max() > 1 and path[-1] < path.max() / 4
    assert path[1:].min() > -0.05


def test_size_and_timing_are_as_estimated():
    assert gap("USA", spending=1)[1] == pytest.approx(SPENDING.size, abs=0.05)
    rate = gap("USA", rate=1)
    assert rate.argmin() == 3 and rate[3] == pytest.approx(RATE.size, abs=0.05)  # the third year


def test_no_policy_changes_nothing():
    pd.testing.assert_frame_equal(engine("IND"), engine("IND", spending=0, rate=0))
    assert (demand(plan()) == 0).all()


def test_spending_is_borrowed_and_stays():
    normal, more = engine("USA"), engine("USA", spending=3)
    assert (more.government_consumption - normal.government_consumption).iloc[1:].to_numpy() == pytest.approx(3, abs=0.01)
    assert more.government_balance.iloc[1] - normal.government_balance.iloc[1] == pytest.approx(-3, abs=0.3)  # not counted twice
    assert 10 < more.government_debt.iloc[-1] - normal.government_debt.iloc[-1] < 30


def test_a_higher_rate_reaches_loans_and_fades():
    extra = (engine("USA", rate=2).lending_rate - engine("USA").lending_rate).to_numpy()
    assert 1.4 < extra[1] < 1.7 and abs(extra[-1]) < 0.1


def test_inflation_is_left_alone():
    assert engine("IND", spending=4, rate=5).inflation.to_numpy() == pytest.approx(engine("IND").inflation.to_numpy())


@pytest.mark.parametrize("code", ["IND", "USA", "TUV", "SOM", "LBN", "ZWE"])
@pytest.mark.parametrize("spending", LIMITS["spending"])
@pytest.mark.parametrize("rate", LIMITS["rate"])
def test_extremes_stay_sensible(code, spending, rate):
    table = engine(code, spending=spending, rate=rate)
    assert check_accounts(table).max() < 1e-6
    assert (table.lending_rate >= 0).all() and (table.government_consumption >= 0).all()
    assert np.abs(gap(code, spending=spending, rate=rate)).max() < 10


def test_larger_changes_than_ever_tested_are_refused():
    for change in ({"spending": 5}, {"rate": -6}, {"rate": float("nan")}):
        with pytest.raises(DataError):
            Scenario(**change).check()


def test_ranges_contain_the_effect():
    for spending, rate in ((1, 0), (-2, 0), (0, 3), (0, -3), (2, 3), (-4, 5)):
        e = effects(plan(spending=spending, rate=rate), "High income")
        assert (e.gdp_low <= e.gdp).all() and (e.gdp <= e.gdp_high).all()
        assert (e.unemployment_low <= e.unemployment).all() and (e.unemployment <= e.unemployment_high).all()
    both, one = effects(plan(spending=1, rate=1)), effects(plan(spending=1))
    assert (both.gdp_high - both.gdp_low >= one.gdp_high - one.gdp_low - 1e-9).all()


def test_the_other_models_get_the_same_effect():
    normal, changed = (forecast("USA", models=["boosted"], runs=20, scenario=s) for s in (Scenario(), Scenario(rate=2)))
    found = 100 * (changed.table.gdp_real / normal.table.gdp_real - 1)
    assert found.to_numpy() == pytest.approx(gap("USA", rate=2), abs=0.05)


def test_unemployment_forecast():
    data = load_country("USA")
    start = data.last_data_year
    plain, higher = (forecast_unemployment(data, start, 10, s) for s in (Scenario(), Scenario(rate=2)))
    assert (plain.forecast == plain.normal).all() and (higher.normal == plain.normal).all()
    assert higher.forecast.idxmax() == start + 3 and 0.4 < (higher.forecast - higher.normal).max() < 1.2
    later = plain.loc[start + 1:]
    assert (later.low < later.forecast).all() and (later.forecast < later.high).all() and (later.high - later.low).is_monotonic_increasing
    assert forecast_unemployment(load_country("TUV"), 2024, 10, Scenario()) is None  # no recent figure


def test_unemployment_forecast_knows_nothing_later():
    known = load_country("USA", until=2008)
    assert forecast_unemployment(known, 2008, 5, Scenario()).forecast[2013] == pytest.approx(load_country("USA").values.unemployment[2008])


def _made_up(effect, seed=0):
    """Results of a made-up world in which a policy has a known effect"""
    random = np.random.default_rng(seed)
    codes, years = [f"C{i:02}" for i in range(30)], range(1970, 2020)
    policy = pd.DataFrame(random.normal(0, 1, (50, 30)) * (random.random((50, 30)) < 0.3), years, codes)
    shape = np.array(RATE.shape)
    level = sum(policy.shift(i).fillna(0) * s for i, s in enumerate(shape)) * effect
    gdp = level + np.cumsum(random.normal(2, 1, (50, 30)), axis=0)
    after = evidence._follow_up(gdp, {"rate": policy}, 1973, 2019)
    return evidence.test("rate", RATE.shape, -1, after, {})


def test_the_evidence_test_finds_a_real_effect_and_rejects_none():
    real = _made_up(-1.0)
    assert real["passes"] and real["peak effect on GDP, %"] == pytest.approx(-1, abs=0.3)
    assert not _made_up(0.0)["passes"]
    assert not _made_up(1.0)["passes"]  # clear, but in the wrong direction


def test_reading_the_budget_file(tmp_path):
    rows = [["Table A1", None], ["Country", "Year", "Total", "Tax", "Spend"], ["AUS", 1985, 0.45, 0, 0.45, None, "ITA", 2012, 3.314, 2.257, 1.058]]
    pytest.importorskip("openpyxl")
    pd.DataFrame(rows).to_excel(tmp_path / "x.xlsx", header=False, index=False)
    table = evidence.read_fiscal(tmp_path / "x.xlsx")
    assert table.loc[("ITA", 2012)].tolist() == [2.257, 1.058] and len(table) == 2
