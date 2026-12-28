"""Tests for forecasts, ranges and scenarios. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import DataError, load_country, sources
from model4.engine import Settings, check_accounts, simulate
from model4.forecast import PRESETS, Scenario, forecast, past_errors
from model4.models import MODELS, simulate_future


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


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


def test_past_forecasts_know_nothing_later():
    past = forecast("Kenya", 2005)
    table = load_country("Kenya").values.loc[2006:, ["gdp_real"]]
    changed = [(year, "gdp_real", x * 3, "") for year, x in table.gdp_real.dropna().items()]
    other = forecast("Kenya", 2005, overrides=pd.DataFrame(changed, columns=["year", "variable", "value", "note"]))
    assert np.allclose(past.table, other.table) and np.allclose(past.high, other.high)
    assert past.actual is not None and len(past.actual) == 11


def test_one_standard_forecast(india):
    s = simulate_future("India")
    assert india.table.equals(s.table) and india.high.equals(s.high.iloc[1:]) and list(india.models) == ["economic", "boosted"]
    alone = forecast("India", models=["economic"])
    assert alone.table.gdp_real.iloc[-1] == pytest.approx(alone.economic.gdp_real.iloc[-1])


def test_own_newer_values_move_the_start():
    data = load_country("India")
    new = data.last_data_year + 1
    own = pd.DataFrame([(new, n, data.values[n][new - 1] * x, "") for n, x in (("gdp_real", 1.06), ("population", 1.01))], columns=["year", "variable", "value", "note"])
    f = forecast("India", overrides=own, models=list(MODELS))
    assert f.start == new and np.isfinite(f.table.to_numpy()).all()


@pytest.mark.parametrize("name", PRESETS)
def test_accounts_balance_in_every_scenario(name):
    for country in ("India", "Nigeria"):
        assert check_accounts(forecast(country, scenario=PRESETS[name][1]).economic).max() < 1e-6


def test_scenarios_push_the_right_way(india):
    def end(**change):
        return forecast("India", scenario=Scenario(**change)).economic.loc[india.end]
    normal = india.economic.loc[india.end]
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
