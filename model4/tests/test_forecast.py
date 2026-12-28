"""Tests for forecasts, ranges and scenarios. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import DataError, load_country, sources
from model4.engine import Settings, check_accounts, simulate
from model4.forecast import PRESETS, Scenario, forecast, past_errors, ranges


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def errors():
    return past_errors.load()


@pytest.fixture(scope="module")
def india():
    return forecast("India")


def test_scales_can_be_reversed():
    for name in past_errors.RESULTS:
        assert past_errors.from_scale(name, past_errors.to_scale(name, 7.5)) == pytest.approx(7.5)


def test_ranges_contain_the_forecast_and_widen(india):
    middle = india.table.loc[india.start + 1:, list(india.low)]
    assert len(middle) == 10 and np.isfinite(india.low.to_numpy()).all() and np.isfinite(india.high.to_numpy()).all()
    assert (india.low <= middle + 1e-6).all().all() and (india.high >= middle - 1e-6).all().all()
    width = np.log(india.high.gdp_real / india.low.gdp_real)
    assert (width.diff().dropna() >= -1e-9).all() and width.iloc[-1] > 1.5 * width.iloc[0]


def test_saved_errors_match_the_current_model(errors):
    full, known = load_country("Brazil"), load_country("Brazil", until=2010)
    fresh = past_errors.as_table(past_errors.run_errors(full, known, "BRA", 2010)).set_index(["result", "years"]).error
    saved = errors[(errors.country == "BRA") & (errors.start == 2010)].set_index(["result", "years"]).error
    pd.testing.assert_series_equal(fresh.sort_index(), saved.sort_index(), atol=1e-4, check_names=False)  # if this fails, run --rebuild


def test_about_80_percent_of_unseen_outcomes_are_inside(errors):
    table = ranges.coverage(ranges.check_unseen(errors))
    assert table["all years"].between(77, 84).all()
    assert table[["1 year", "5 years", "10 years"]].stack().between(74, 87).all()


def test_ranges_hold_for_later_years(errors):
    table = ranges.coverage(ranges.check_unseen(errors, until=2010))
    assert 77 <= table["all years"].mean() <= 90


def test_past_forecasts_use_only_errors_known_at_the_time(errors):
    late = errors.start + errors.years > 2005
    changed = errors.assign(error=errors.error.where(~late, errors.error * 50))
    a, b = forecast("Kenya", 2005, errors=errors), forecast("Kenya", 2005, errors=changed)
    pd.testing.assert_frame_equal(a.low, b.low)
    assert a.actual is not None and len(a.actual) == 11


def test_ranges_never_use_the_countrys_own_errors(errors):
    changed = errors.assign(error=errors.error.where(errors.country != "KEN", errors.error * 50))
    pd.testing.assert_frame_equal(forecast("Kenya", errors=errors).high, forecast("Kenya", errors=changed).high)


def test_india_is_not_in_the_saved_errors(errors):
    assert "IND" not in set(errors.country) and errors.country.nunique() == 112


@pytest.mark.parametrize("name", PRESETS)
def test_accounts_balance_in_every_scenario(name):
    for country in ("India", "Nigeria"):
        assert check_accounts(forecast(country, scenario=PRESETS[name][1]).table).max() < 1e-6


def test_scenarios_push_the_right_way(india):
    def end(**change):
        return forecast("India", scenario=Scenario(**change)).table.loc[india.end]
    normal = india.table.loc[india.end]
    assert end(productivity=1).gdp_real / normal.gdp_real == pytest.approx(1.09, abs=0.03)
    more = end(investment=5)
    assert more.gdp_real > normal.gdp_real and more.fixed_investment - normal.fixed_investment == pytest.approx(5, abs=0.01)
    assert end(schooling=50).skills > normal.skills
    assert end(trade=3).exports > normal.exports
    borrowed = end(government=3, budget=-3)
    assert borrowed.government_debt > normal.government_debt + 5 and borrowed.gdp_real == pytest.approx(normal.gdp_real)


def test_world_recession_fades_and_oil_helps_exporters(india):
    gap = 100 * (forecast("India", scenario=Scenario(world=-3)).table.gdp_real / india.table.gdp_real - 1)
    assert gap.min() < -1.5 and gap.idxmin() == india.start + 2 and abs(gap.iloc[-1]) < 0.6
    normal, dear = forecast("Saudi Arabia"), forecast("Saudi Arabia", scenario=Scenario(oil=100))
    assert dear.table.gdp_real.iloc[1] > normal.table.gdp_real.iloc[1] * 1.01


def test_momentum_starts_growth_from_the_recent_rate():
    data = load_country("India", until=2010)
    plain, pushed = simulate(data, 2010, 2020), simulate(data, 2010, 2020, Settings(momentum=1.0))
    recent = np.mean([np.log(data.values.gdp_real[2010] / data.values.gdp_real[2010 - n]) / n for n in (5, 10)])
    assert np.log(pushed.gdp_real[2011] / pushed.gdp_real[2010]) == pytest.approx(recent, abs=1e-6)
    assert plain.gdp_real[2020] < pushed.gdp_real[2020]


def test_clear_messages_for_bad_input():
    with pytest.raises(DataError, match="1 to 10"):
        forecast("India", years=11)
    for bad in (50, float("nan")):
        with pytest.raises(DataError, match="investment"):
            forecast("India", scenario=Scenario(investment=bad))
