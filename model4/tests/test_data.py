"""Tests for the data layer. They use made-up data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import BY_NAME, DataError, load_country, sources
from model4.data.country import CountryData


@pytest.fixture(autouse=True)
def fake_sources(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("a test tried to go online")

    def peers(variable):
        income = np.geomspace(500, 50000, 30)
        value = income if variable.name == "gdp_per_head" else np.linspace(10, 60, 30) / (100 if variable.high == 1 else 1)
        return pd.DataFrame({"country": [f"C{i:02}" for i in range(30)], "year": 2005, "value": value})

    monkeypatch.setattr(sources, "_download", offline)
    monkeypatch.setattr(sources, "peers", peers)
    monkeypatch.setattr(sources, "world_series", lambda: pd.DataFrame({"world_growth": [1.0], "oil_price": [11.5]}, index=[1975]))
    monkeypatch.setattr(sources, "prepare_peers", lambda variables: None)


def table(**columns):
    years = range(2000, 2011)
    base = {"gdp_real": 100 * 1.05 ** np.arange(11), "population": np.full(11, 1e6), "gdp_per_head": 1000 * 1.05 ** np.arange(11)}
    return pd.DataFrame({**base, **columns}, index=years)


def series(**points):
    return pd.Series({int(k[1:]): v for k, v in points.items()}).reindex(range(2000, 2011)).to_numpy(float)


def own(*rows):
    return pd.DataFrame(rows, columns=["year", "variable", "value"])


def test_every_value_has_a_label_and_a_note():
    d = CountryData("Test", "TST", table(exports=series(y2005=20)))
    filled = d.values.notna()
    assert (filled == (d.quality != "missing")).all().all()
    assert (d.notes[filled].stack() != "").all()


def test_measured_values_are_never_changed():
    exports = series(y2003=20, y2006=30)
    d = CountryData("Test", "TST", table(exports=exports))
    assert d.values.exports[[2003, 2006]].tolist() == [20, 30]
    assert d.quality.exports[2003] == "observed"


def test_interpolation_uses_the_variable_scale():
    d = CountryData("Test", "TST", table(exports=series(y2002=10, y2004=40), unemployment=series(y2002=10, y2004=40)))
    assert d.values.exports[2003] == pytest.approx(20)  # log scale
    assert d.values.unemployment[2003] == pytest.approx(25)  # linear scale
    assert d.quality.exports[2003] == "interpolated"


def test_income_estimate_moves_with_income():
    d = CountryData("Test", "TST", table(urban_share=series(y2010=50)))
    urban = d.values.urban_share
    assert urban.is_monotonic_increasing and urban[2000] < 50
    assert d.quality.urban_share[2000] == "estimated"


def test_one_extreme_year_does_not_distort_nearest_estimate():
    d = CountryData("Test", "TST", table(inflation=series(y2006=5, y2007=6, y2008=3000, y2009=7, y2010=5)))
    assert d.values.inflation[2000] == 6


def test_no_data_gives_an_assumed_value():
    d = CountryData("Test", "TST", table())
    assert d.quality.urban_share[2005] == "assumed" and d.quality.rule_of_law[2005] == "assumed"
    assert d.quality.exchange_rate[2005] == "missing"


def test_estimated_shares_add_up_to_100():
    d = CountryData("Test", "TST", table(agriculture_jobs=series(y2010=50), industry_jobs=series(y2010=20), services_jobs=series(y2010=30)))
    assert d.values.loc[2000, ["agriculture_jobs", "industry_jobs", "services_jobs"]].sum() == pytest.approx(100)


def test_estimated_sectors_keep_the_measured_total():
    d = CountryData("Test", "TST", table(agriculture=series(y2010=30), industry=series(y2010=25), services=series(y2010=38)))
    assert d.values.loc[2000, ["agriculture", "industry", "services"]].sum() == pytest.approx(93)


def test_projections_are_kept_apart():
    projected = pd.DataFrame({n: [np.nan] for n in sources.PROJECTED}, index=[2020])
    projected.loc[2020, ["population", "share_under_15", "share_over_64"]] = [2e6, 20, 10]
    d = CountryData("Test", "TST", table(), projected)
    assert d.quality.population[2020] == "projected"
    assert d.values.share_working_age[2020] == pytest.approx(70)
    assert d.last_data_year == 2010
    with pytest.raises(DataError, match="2000 to 2010"):
        d.starting_point(2020)


def test_user_values_win_and_guide_nearby_estimates():
    d = CountryData("Test", "TST", table(unemployment=series(y2010=5)), overrides=own((2000, "unemployment", 9), (2010, "unemployment", 7)))
    assert d.values.unemployment[2010] == 7 and d.quality.unemployment[2000] == "user"
    assert 7 < d.values.unemployment[2005] < 9


def test_custom_country_from_one_year_of_data():
    d = load_country(overrides=own((1975, "gdp_real", 1000), (1975, "population", 1e6), (1975, "exports", 12)), name="Mine")
    start = d.starting_point(1975)
    assert start.value["exports"] == 12 and start.quality["exports"] == "user"
    assert start.quality["urban_share"] == "assumed"
    assert start.value["oil_price"] == 11.5


def test_custom_country_gets_a_capital_stock():
    d = load_country(overrides=own((1975, "gdp_real", 1000), (1975, "population", 1e6), (1975, "gdp_per_head", 900)))
    start = d.starting_point(1975)
    assert start.value["capital_stock"] > 0 and start.quality["capital_stock"] == "assumed"
    assert start.value["employment"] > 0



def test_custom_country_needs_gdp():
    with pytest.raises(DataError, match="gdp_real"):
        load_country(overrides=own((1975, "population", 1e6)))


def test_all_problems_in_user_data_are_reported():
    bad = own((1975, "gdpp", 1), (1975, "exports", "abc"), (1975, "urban_share", 140), (3000, "exports", 5), (1976, "exports", 5), (1976, "exports", 6), (1975, "gdp_real", 0))
    with pytest.raises(DataError) as error:
        CountryData("Test", "TST", table(), overrides=bad)
    assert all(f"row {n}:" in str(error.value) for n in (1, 2, 3, 4, 6, 7))


def test_csv_round_trip(tmp_path):
    d = CountryData("Test", "TST", table(exports=series(y2005=20)))
    d.to_csv(tmp_path / "out.csv")
    again = load_country(overrides=tmp_path / "out.csv")
    assert again.values.exports[2005] == 20


def test_variable_list_is_consistent():
    assert all(v.fill in ("income", "ratio", "nearest", "none") and v.scale in ("linear", "log", "logit") for v in BY_NAME.values())
    assert all((v.fill == "ratio") == (v.ratio_to in BY_NAME) for v in BY_NAME.values())
