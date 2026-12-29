"""Tests for the growth engine. They use the saved India data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import DataError, load_country, sources
from model4.engine import Settings, compare, simulate
from model4.engine.growth import growth_sources
from model4.engine.population import WORKING, Population, survival
from model4.engine.productivity import fit_rule, schooling_from_skills, skills_index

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
def comparison():
    return compare("India", 1975)


def test_starts_from_the_real_values(comparison):
    first, real = comparison.blind.iloc[0], comparison.actual.iloc[0]
    for name in ("output", "gdp_real", "gdp_per_head", "capital", "workers", "skills", "population"):
        assert first[name] == pytest.approx(real[name], rel=1e-6), name


def test_blind_run_ignores_everything_after_the_start(india):
    full = load_country("India")
    changed = load_country("India", until=1975)
    changed.values = full.values.copy()
    changed.values.loc[1976:] *= 10
    changed.last_data_year = full.last_data_year
    # start from the same 1975 knowledge, with nonsense in later years
    changed.values.loc[:1975] = india.values
    pd.testing.assert_frame_equal(simulate(india, 1975, 2000), simulate(changed, 1975, 2000))


def test_until_leaves_out_later_data(india):
    assert india.values.index.max() == 1975
    assert india.quality.unemployment[1975] == "assumed"  # first measured in 1991


def test_productivity_rule_uses_no_later_data(monkeypatch):
    from model4.engine import productivity
    before = fit_rule.__wrapped__(1985)
    tables = {k: t.copy() for k, t in productivity._tables().items()}
    for t in tables.values():
        t.loc[1986:] = 99.0
    monkeypatch.setattr(productivity, "_tables", lambda: tables)
    assert fit_rule.__wrapped__(1985) == before


def test_capital_grows_by_investment_minus_depreciation(india):
    years = range(1975, 1978)
    given = pd.DataFrame({"investment_share": 0.0, "workers": 200.0, "skills": 1.2}, index=years)
    capital = simulate(india, 1975, 1977, given=given).capital
    rate = 1 - india.values.depreciation[1975]
    assert capital.to_numpy() == pytest.approx(capital[1975] * rate ** np.arange(3))


def test_growth_sources_add_up(comparison):
    table = comparison.sources_of_growth()
    assert table.drop("total growth").sum().to_numpy() == pytest.approx(table.loc["total growth"].to_numpy())


def test_more_investment_means_more_growth(india):
    def run(share):
        given = pd.DataFrame({"investment_share": share, "workers": 225.0, "skills": 1.2}, index=range(1975, 1996))
        return simulate(india, 1975, 1995, given=given).output.iloc[-1]
    assert run(0.3) > run(0.2) > run(0.1)


def test_zero_productivity_weight_keeps_productivity_constant(india):
    assert simulate(india, 1975, 1985, Settings(productivity_weight=0)).productivity.nunique() == 1


@pytest.mark.parametrize("year", [1965, 1970, 1973, 1990, 2010])
def test_no_blanks_for_other_start_years(year):
    result = simulate(load_country("India", until=year), year, year + 15)
    # the start year has no earlier year to measure changes from
    assert np.isfinite(result.iloc[1:].drop(columns=NO_DEBT_FIGURES).to_numpy()).all() and (result.output > 0).all()


def test_survival_matches_life_expectancy():
    for years in (40, 55, 70, 82):
        assert 0.5 + np.cumprod(survival(years)).sum() == pytest.approx(years, abs=0.1)


def test_population_without_births_or_migration_only_shrinks_by_deaths():
    p = Population(1000, 40, 55, 5, 60, 5, 40, 3, 0.05)
    assert p.total == pytest.approx(1000)
    assert (p.people[WORKING].sum() / p.total) == pytest.approx(0.55)
    expected = (p.people * survival(60)).sum()
    p.step(0, 60, 0)
    assert p.total == pytest.approx(expected)


def test_skills_index_can_be_reversed():
    for years in (1, 5, 11):
        assert schooling_from_skills(skills_index(years)) == pytest.approx(years, abs=0.01)


def test_clear_messages_for_bad_years():
    with pytest.raises(DataError, match="must be after"):
        compare("India", 1990, 1980)
    with pytest.raises(DataError, match="later years can't be compared"):
        compare("India", 1990, 2040)
    with pytest.raises(DataError, match="Choose a year from 1960"):
        compare("India", 1950, 1980)
