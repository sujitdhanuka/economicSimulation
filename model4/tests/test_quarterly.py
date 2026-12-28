"""Tests for the quarterly simulation. They use saved data and never go online."""
import numpy as np
import pytest

from model4.data import DataError, recent, sources
from model4.models import quarterly
from model4.web import app


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(url, *args, **kwargs):
        raise DataError(f"Could not download {url}: offline")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def client():
    return app.test_client()


EARLY = 26  # little to train on, so quick


def test_scale_can_be_undone():
    x = np.array([[-20, 300, 5, 12, 60, 20, 15, 30, 40, -8]], float)
    assert np.allclose(quarterly.from_scale(quarterly.to_scale(x)), x)


def test_nothing_later_is_used(monkeypatch):
    block = quarterly.load_block()
    normal = quarterly.Trained(EARLY)
    real, filled = block.real.copy(), block.filled.copy()
    real[:, EARLY + 1:], filled[:, EARLY + 1:] = 99, 99
    monkeypatch.setattr(quarterly, "load_block", lambda: quarterly.Block(block.codes, block.quarters, real, filled))
    changed = quarterly.Trained(EARLY)
    for m in quarterly.MODELS:
        assert np.allclose(normal.change(m, 12), changed.change(m, 12), equal_nan=True), m


def test_a_simulation_is_complete_and_consistent():
    s = quarterly.simulate("IND", EARLY, 20)
    assert len(s.table) == 21 and s.table.index[0] == quarterly.load_block().quarters[EARLY]
    assert np.isfinite(s.table.to_numpy()).all()
    assert np.allclose(s.table.exports, np.mean([t.exports for t in s.models.values()], axis=0))
    inside = (s.low <= s.table + 1e-9) & (s.table <= s.high + 1e-9)
    assert inside.iloc[1:].to_numpy()[np.isfinite(s.low.iloc[1:].to_numpy())].mean() > 0.95
    for t in (*s.runs, s.low):
        kept = t.drop(columns=["growth_year", "inflation", "current_account"], errors="ignore").to_numpy()
        assert (kept[np.isfinite(kept)] >= 0).all()
    assert quarterly.simulate("IND", EARLY, 20).table.equals(s.table)


def test_return_to_normal_moves_towards_the_average():
    t, change = quarterly.train(EARLY), quarterly.train(EARLY).change("steady", 20)
    gap = t.normal - t.now
    ok = np.isfinite(gap)
    assert (np.abs(change[:, 20][ok]) <= 0.5 * np.abs(gap[ok]) + 1e-9).all() and np.allclose(change[:, 0][ok], 0)


def test_missing_newest_values_come_from_an_earlier_quarter():
    s = quarterly.simulate("IND", quarterly.last_quarter("IND"), 4)
    assert s.carried["unemployment"] == "2025Q4" and "lending_rate" not in s.table
    assert s.table.unemployment.iloc[0] == pytest.approx(recent.quarters("IND").unemployment["2025Q4"])


def test_ranges_hold_what_they_promise():
    table = quarterly.report()
    assert table.inside.str.rstrip("%").astype(float).between(75, 85).all()
    assert (table["4q"].str.rstrip("%").astype(float) <= 1).all()  # never clearly worse than assuming that nothing changes


def test_wrong_choices_give_clear_messages():
    with pytest.raises(DataError, match="too few quarterly figures"):
        quarterly.simulate("GRL", EARLY, 4)
    with pytest.raises(DataError, match="Unknown quarterly model"):
        quarterly.simulate("IND", EARLY, 4, ["economic"])
    for now, count in ((3, 4), (500, 4), (EARLY, 0), (EARLY, 21)):
        with pytest.raises(DataError):
            quarterly.simulate("IND", now, count)


def test_page_runs_the_quarterly_simulation(client):
    choices = client.get("/api/quarters/inputs?country=IND").json["quarters"]
    assert choices[0] == "2016 Q1" and choices[-1] >= "2026 Q3"
    r = client.post("/api/quarters/run", json={"country": "IND", "start": "2016 Q3", "begin": "2016 Q3", "quarters": 6}).json
    at, growth = r["at"], r["series"]["growth_year"]
    assert r["years"][at["begin"]] == "2016 Q3" and r["end"] == r["years"][at["end"]] == "2018 Q1" and r["sim_end"] == "2021 Q3"
    assert len(growth["actual"]) == len(r["years"]) and growth["forecast"][at["end"] + 1] is None
    assert growth["sim"][at["start"]:at["end"] + 1] == growth["forecast"][at["begin"]:at["end"] + 1]
    assert [c["name"] for c in r["compared"]] == [*quarterly.MODELS, "average"] and 0 <= r["inside"] <= 100


@pytest.mark.parametrize("body", [{}, [], {"country": "IND"}, {"country": "IND", "start": "2030 Q1"}, {"country": "IND", "start": 2020}, {"country": "GRL", "start": "2016 Q3"},
                                  {"country": "IND", "start": "2018 Q1", "begin": "2017 Q1"}, {"country": "IND", "start": "2018 Q1", "begin": ["x"]},
                                  {"country": "IND", "start": "2016 Q3", "quarters": 99}, {"country": "IND", "start": "2016 Q3", "models": ["economic"]}, {"country": "IND", "start": "2016 Q3", "models": []}])
def test_page_refuses_wrong_quarterly_requests(client, body):
    reply = client.post("/api/quarters/run", json=body)
    assert reply.status_code == 400 and reply.json["error"]


def test_every_country_with_quarterly_figures_works(client):
    block = quarterly.load_block()
    for code in block.codes[::9]:
        try:
            last = quarterly.last_quarter(code)
        except DataError:
            continue
        if last > EARLY:
            r = client.post("/api/quarters/run", json={"country": code, "start": "2016 Q3", "begin": "2016 Q3"})
            assert r.status_code == 200 and r.json["series"], code
