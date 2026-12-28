"""Tests for the IMF's newest yearly and quarterly figures. They use saved data and never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.data import DataError, load_country, recent, sources
from model4.forecast import Scenario, forecast
from model4.models import MODELS
from model4.web import app

SAVED = sorted(p.stem for p in (sources.CACHE / "countries").glob("*.csv"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(url, *args, **kwargs):
        raise DataError(f"Could not download {url}: offline")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def client():
    return app.test_client()


def accounts(real, start="2024-Q1", country="AAA"):
    """Quarterly amounts of a made-up country: GDP, and consumption of 60%"""
    rows = []
    for q, x in zip(pd.period_range(start.replace("-", ""), periods=len(real), freq="Q"), real):
        for price in "QV":
            for kind in ("SA", "NSA"):
                rows += [(country, f"{q.year}-Q{q.quarter}", code, price, kind, x * share) for code, share in (("B1GQ", 1), ("P3_PS", 0.6))]
    return pd.DataFrame(rows, columns=["country", "TIME_PERIOD", "INDICATOR", "PRICE_TYPE", "S_ADJUSTMENT", "value"])


def test_quarterly_growth_and_shares():
    balance = pd.DataFrame({"country": "AAA", "TIME_PERIOD": ["2025-Q1"], "value": [5.2]})
    rate = pd.DataFrame({"country": "AAA", "TIME_PERIOD": ["2025-Q1"], "value": [2.0]})
    t = recent.quarterly_results(accounts([100, 100, 100, 100, 104]), balance, rate).set_index(["name", "quarter"]).value
    assert t["growth_year", "2025Q1"] == pytest.approx(4) == pytest.approx(t["growth_quarter", "2025Q1"])
    assert t["household_consumption", "2025Q1"] == pytest.approx(60)
    assert t["current_account", "2025Q1"] == pytest.approx(10)  # 5.2 dollars of 104 / 2 dollars


def test_a_missing_quarter_is_not_skipped():
    table = accounts([100, 101, 102, 103, 104, 105])
    empty = table.iloc[:1].assign(value=1.0)
    t = recent.quarterly_results(table[table.TIME_PERIOD != "2024-Q2"], empty, empty).set_index(["name", "quarter"]).value
    assert ("growth_year", "2025Q2") not in t.index and ("growth_quarter", "2024Q3") not in t.index
    assert t["growth_year", "2025Q1"] == pytest.approx(4)


def test_breaks_are_left_out_but_real_swings_stay():
    outlook = pd.DataFrame([(c, "growth", y, x) for c, xs in {"BRK": (5, 5, 4.5), "BIG": (3, -20, 25)}.items() for y, x in zip((2024, 2025, 2026), xs)], columns=["country", "name", "year", "value"])
    rows = [(c, "growth_year", f"{y}Q1", x) for c, xs in {"BRK": (5, 5, 9.2), "BIG": (3, -22, 24)}.items() for y, x in zip((2024, 2025, 2026), xs)]
    left = recent.without_breaks(pd.DataFrame(rows, columns=["country", "name", "quarter", "value"]), outlook)
    assert set(left.country + left.quarter) == {"BRK2024Q1", "BRK2025Q1", "BIG2024Q1", "BIG2025Q1", "BIG2026Q1"}


def test_saved_figures_are_plausible():
    year, china, india = recent.this_year(), recent.quarters("CHN"), recent.quarters("IND")
    assert year >= 2026 and list(india.columns) == list(recent.QUARTERLY)
    assert not (china.growth_year > 8).loc["2025Q1":].any()  # China's new base year in 2026 looked like 9% growth
    assert india.index[-1] >= "2026Q3" and 6 < india.growth_year["2026Q3"] < 10
    table, measured = recent.outlook("IND")
    assert measured == 2025 and table.growth[2026] > 0 and len(recent.quarters("PRK")) == 0


def test_estimates_continue_the_measured_series():
    data = load_country("India")
    t = recent.continued(data, 2030)
    assert t.gdp_real[2025] == data.values.gdp_real[2025]
    assert 100 * (t.gdp_real[2026] / t.gdp_real[2025] - 1) == pytest.approx(recent.outlook("IND")[0].growth[2026])
    e = recent.estimates(data)
    assert set(e.year) == {2026} and {"gdp_real", "population", "inflation", "reserves"} <= set(e.variable)
    with pytest.raises(DataError, match="no 2026 estimates"):
        recent.estimates(load_country("Greenland"))


def test_the_standard_forecast_ignores_estimates():
    assert forecast("India").start == 2025 and load_country("India").last_data_year == 2025


@pytest.mark.parametrize("code", SAVED[5::18])
def test_forecasts_can_start_from_estimates(code):
    try:
        f = forecast(code, models=list(MODELS), runs=50, estimates=True)
    except DataError as error:
        assert "estimates" in str(error) or "needed" in str(error)
        return
    assert f.start == recent.this_year() and f.end == f.start + 10
    assert np.isfinite(f.table.iloc[1:].to_numpy(float)).all() and f.actual is None
    if recent.outlook(code)[0].inflation.notna().get(f.start):
        assert f.table.inflation.iloc[0] == pytest.approx(recent.outlook(code)[0].inflation[f.start], rel=0.02)


def test_own_values_replace_estimates():
    own = pd.DataFrame([(2026, "population", 1.6e9, "")], columns=["year", "variable", "value", "note"])
    f = forecast("India", overrides=own, estimates=True, scenario=Scenario(investment=5))
    assert f.table.population[2026] == pytest.approx(1.6e9)
    with pytest.raises(DataError, match="either"):
        forecast("India", 2010, estimates=True)


def test_damaged_file_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    (tmp_path / "recent").mkdir()
    (tmp_path / "recent" / "outlook.csv").write_text("broken")
    recent._load.cache_clear()
    with pytest.raises(DataError, match="Could not download"):
        recent.dates()
    recent._load.cache_clear()


def test_page_gets_the_latest_figures(client):
    r = client.get("/api/latest?country=IND").json
    assert r["years"] == [2024, 2025, 2026, 2027] and r["measured_until"] == 2025 and r["quarters"][-1] >= "2026 Q3"
    growth = next(x for x in r["rows"] if x["name"] == "growth")
    assert growth["world_bank"] == pytest.approx(growth["values"][1], abs=0.1)
    assert all(len(q["values"]) == len(r["quarters"]) for q in r["quarterly"])
    none = client.get("/api/latest?country=PRK").json
    assert none["rows"] == [] and none["quarterly"] == []


def test_every_country_has_a_page_answer(client):
    for code in SAVED[::6]:
        assert client.get(f"/api/latest?country={code}").status_code == 200, code


def test_page_can_start_from_another_year(client):
    body = {"country": "IND", "start": 2000, "models": ["economic"], "runs": 50}
    plain, newest, older = (client.post("/api/run", json={**body, **x}).json for x in ({}, {"begin": 2026}, {"begin": 2010}))
    assert [(r["begin"], r["end"], r["last"]) for r in (plain, newest, older)] == [(2025, 2035, 2025), (2026, 2036, 2025), (2010, 2020, 2025)]
    gdp, at = newest["series"]["gdp_real"], newest["at"]["begin"]
    assert gdp["forecast"][at] == pytest.approx(gdp["imf"][at]) and gdp["forecast"][at - 1] is None
    assert plain["series"]["gdp_real"]["sim"] == gdp["sim"][:-1]
    # from an earlier year: the same as the forecast command, and compared with reality
    f, gdp = forecast("India", 2010, models=["economic"], runs=50), older["series"]["gdp_real"]
    assert older["summary"]["forecast"] == pytest.approx(f.growth()[0], abs=0.01) and older["years"][-1] == 2025
    assert older["summary"]["forecast_actual"] == pytest.approx(100 * ((gdp["actual"][older["at"]["end"]] / gdp["actual"][older["at"]["begin"]]) ** 0.1 - 1), abs=0.01)
    assert gdp["forecast"][older["at"]["end"] + 1] is None and plain["summary"]["forecast_actual"] is None


def test_page_checks_the_year_a_forecast_starts_from(client):
    body = {"country": "IND", "start": 2000, "models": ["economic"], "runs": 50}
    for wrong in (1999, 2027, "2010", True, None):
        assert client.post("/api/run", json={**body, "begin": wrong}).status_code == 400, wrong
    inputs = client.get("/api/inputs?country=IND&start=2000&begin=2026").json
    assert inputs["begin"] == 2026 and inputs["begins"] == list(range(2000, 2027))
    assert client.get("/api/inputs?country=GRL&start=2000&begin=2026").json["begin"] == 2023  # no estimates
    assert client.get("/api/inputs?country=IND&start=2015&begin=2010").json["begin"] == 2015


def test_changed_values_reach_a_forecast_from_another_year(client):
    for begin in (2012, 2026):
        r = client.post("/api/run", json={"country": "IND", "start": 2000, "models": ["economic"], "runs": 50, "begin": begin, "latest_edits": {"inflation": 9}}).json
        assert r["series"]["inflation"]["forecast"][r["at"]["begin"]] == pytest.approx(9)


def test_page_says_when_missing_values_were_last_measured(client):
    r = client.post("/api/run", json={"country": "IND", "start": 2000, "models": ["economic"], "runs": 50}).json
    assert {"label": "Fertility", "last": 2024} in r["guessed_latest"]
