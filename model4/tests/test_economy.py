"""Tests for the economy blocks and their accounts. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import load_country, sources
from model4.engine import Settings, balance_sheets, check_accounts, simulate

NO_DEBT_FIGURES = ["default_risk", "debt_payments"]  # empty for countries without figures on their foreign debt


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def india():
    return load_country("India", until=1975)


@pytest.fixture(scope="module")
def result(india):
    return simulate(india, 1975, 2025)


def outside(growth=3.0, oil=20.0):
    return pd.DataFrame({"world_growth": growth, "oil_price": oil}, index=range(1960, 2026))


@pytest.mark.parametrize("country, year", [("India", 1975), ("Brazil", 1985), ("Nigeria", 1985), ("USA", 1995), ("South Korea", 1970), ("Germany", 2005)])
def test_accounts_balance_every_year(country, year):
    table = simulate(load_country(country, until=year), year, year + 40)
    assert check_accounts(table).max() < 1e-6
    assert np.isfinite(table.iloc[1:].drop(columns=NO_DEBT_FIGURES).to_numpy(float)).all()


def test_checks_notice_an_error(result):
    for column in ("exports", "government_debt", "current_account", "private_credit"):
        broken = result.copy()
        broken.loc[1990, column] += 1
        assert check_accounts(broken).max() > 0.5, column


def test_every_debt_has_a_lender(result):
    sheet = balance_sheets(result.loc[2000])
    assert sheet.sum(axis=1).abs().max() < 1e-9
    assert sheet.loc["Government debt", "Government"] < 0 < sheet.loc["Government debt", "Banks"]


def test_first_year_is_the_published_data(india, result):
    for name in ("household_consumption", "exports", "agriculture", "inflation", "government_balance", "private_credit"):
        assert result.loc[1975, name] == pytest.approx(india.values.loc[1975, name]), name


def test_shares_add_up(result):
    jobs = result[["agriculture_jobs", "industry_jobs", "services_jobs"]].sum(axis=1)
    assert jobs.to_numpy() == pytest.approx(jobs.iloc[0])
    assert result.agriculture.iloc[-1] < result.agriculture.iloc[0]


def test_investment_moves_towards_typical(result):
    assert result.fixed_investment.loc[1976] < result.fixed_investment.loc[2000] < 25


def test_world_slump_lowers_output_then_fades(india):
    slump = outside()
    slump.loc[1980, "world_growth"] = 0.0
    normal, hit = (simulate(india, 1975, 1995, outside=x).output for x in (outside(), slump))
    assert hit[1979] == pytest.approx(normal[1979])
    assert hit[1980] < normal[1980] * 0.99
    assert hit[1995] == pytest.approx(normal[1995], rel=0.01)


def test_oil_shock_raises_prices(india):
    shock = outside()
    shock.loc[1980:, "oil_price"] = 50.0
    normal, hit = (simulate(india, 1975, 1985, outside=x).inflation for x in (outside(), shock))
    assert hit[1980] > normal[1980] + 1
    assert hit[1985] == pytest.approx(normal[1985], abs=0.1)


def test_optional_blocks_run(india):
    base = simulate(india, 1975, 1995).output.iloc[-1]
    assert simulate(india, 1975, 1995, Settings(sector_gain=0.5)).output.iloc[-1] > base
    table = simulate(india, 1975, 1995, Settings(interest_affects_investment=True, shares_move=False, sectors=False))
    assert check_accounts(table).max() < 1e-6


def test_country_with_only_three_numbers():
    own = pd.DataFrame([(1975, "gdp_real", 2e13), (1975, "population", 6e8), (1975, "gdp_per_head", 380)], columns=["year", "variable", "value"])
    table = simulate(load_country(overrides=own), 1975, 1995)
    assert np.isfinite(table.iloc[1:].drop(columns=NO_DEBT_FIGURES).to_numpy(float)).all()
    assert check_accounts(table).max() < 1e-6
