"""Tests for the web app. They use saved data and never go online."""
import numpy as np
import pytest

from model4.data import DataError, load_country, sources
from model4.engine import compare
from model4.forecast import forecast
from model4.forecast.past_errors import FORECAST
from model4.web import app
from model4.web.inputs import EDITABLE, describe, to_overrides


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


@pytest.fixture(scope="module")
def client():
    return app.test_client()


@pytest.fixture(scope="module")
def india():
    return load_country("India")


def run(client, **body):
    return client.post("/api/run", json={"country": "IND", "train": 1960, "start": 1975, "years": 10, "models": ["economic"], "runs": 200, **body})


@pytest.fixture(scope="module")
def plain(client):
    return run(client).json


def test_page_loads(client):
    page = client.get("/")
    assert page.status_code == 200 and b"India" in page.data and b"world-recession" in page.data
    assert client.get("/static/app.js").status_code == client.get("/static/style.css").status_code == 200


def test_results_match_the_commands(plain):
    past, future = compare("India", 1975, settings=FORECAST), forecast("India", models=["economic"], runs=200)
    assert plain["years"] == list(range(1960, 2036)) and plain["last"] == 2025
    assert plain["series"]["exports"]["sim"][65] == pytest.approx(past.blind.exports[2025], rel=1e-5)
    assert plain["series"]["gdp_real"]["actual"][15] == plain["series"]["gdp_real"]["sim"][15] == pytest.approx(100)
    assert plain["series"]["inflation"]["forecast"][75] == pytest.approx(future.table.inflation[2035], rel=1e-5)
    assert plain["summary"]["high"] == pytest.approx(future.growth()[2], abs=0.001)
    assert plain["summary"]["forecast"] == pytest.approx(future.growth()[0], abs=0.001)
    assert plain["summary"]["actual"] == pytest.approx(past.growth()["actual"], abs=0.001)
    assert all(len(line) == 76 for s in plain["series"].values() for line in s.values())
    assert plain["series"]["lending_rate"]["actual"][65] is None  # an estimate must not look like a fact


def test_the_page_and_the_command_give_the_same_forecast(client):
    page, command = client.post("/api/run", json={"country": "IND", "start": 2000}).json, forecast("India")
    assert page["train"] == 1960 and page["models"] == list(command.models) and page["summary"]["wider"] == 0
    assert [page["summary"][k] for k in ("forecast", "low", "high")] == pytest.approx(command.growth(), abs=0.001)


def test_every_editable_value_works(client, india):
    values = {r["name"]: r["value"] for r in describe(india, 1975)}
    for name in EDITABLE:
        table = to_overrides(india, 1975, {name: values[name] * 1.1 if values[name] else 1})
        assert np.isfinite(table.value).all() and table.year.max() == 1975
        load_country("India", table)  # stops if a value isn't allowed


def test_start_values_change_the_past_run_only(client, plain):
    edited = run(client, past_edits={"fixed_investment": 30}).json
    assert edited["series"]["fixed_investment"]["sim"][15] == 30
    assert edited["series"]["gdp_real"]["sim"][25] > plain["series"]["gdp_real"]["sim"][25] * 1.025
    assert edited["series"]["gdp_real"]["actual"] == plain["series"]["gdp_real"]["actual"]
    assert edited["series"]["gdp_real"]["forecast"] == plain["series"]["gdp_real"]["forecast"]
    assert edited["imbalance"] < 1e-6 and "actual" not in edited["sources"]["columns"]


def test_latest_values_change_the_forecast_only(client, plain):
    edited = run(client, latest_edits={"inflation": 20}).json
    assert edited["series"]["inflation"]["forecast"][66] > plain["series"]["inflation"]["forecast"][66] + 8
    assert edited["series"]["inflation"]["sim"] == plain["series"]["inflation"]["sim"]


def test_a_larger_country_grows_the_same(client, plain):
    edited = run(client, past_edits={"population": 1222.61907}).json  # twice as many people
    assert edited["summary"]["sim"] == pytest.approx(plain["summary"]["sim"], abs=0.01)
    assert edited["series"]["gdp_per_head"]["sim"][65] == pytest.approx(plain["series"]["gdp_per_head"]["sim"][65], rel=0.01)


def test_linked_values_stay_consistent(india):
    old = india.values.loc[1975]
    new = to_overrides(india, 1975, {"agriculture": 50, "exports": 10}).set_index("variable").value
    assert new.agriculture + new.industry + new.services == pytest.approx(old.agriculture + old.industry + old.services)
    assert new.household_consumption == pytest.approx(old.household_consumption - (10 - old.exports))
    assert to_overrides(india, 1975, {}) is None


def test_scenario_is_shown_next_to_the_normal_forecast(client, plain):
    changed = run(client, scenario={"investment": 5}).json
    assert changed["changed"] and changed["summary"]["gdp_change"] > 2
    assert changed["series"]["gdp_real"]["normal"] == plain["series"]["gdp_real"]["forecast"]


@pytest.mark.parametrize("body, text", [
    ({"country": "Atlantis"}, "Unknown country"), ({"start": 1900}, "1970"), ({"train": 1970}, "1960 to 1965"), ({"runs": 1}, "20 to 5000"), ({"models": []}, "at least one"), ({"models": ["x"]}, "Unknown model"), ({"guided": 1}, "not valid"), ({"start": "x"}, "whole number"), ({"years": 11}, "1 to 10"),
    ({"past_edits": {"population": -5}}, "Population"), ({"past_edits": {"fertility": "many"}}, "must be a number"), ({"past_edits": {"gdp_real": 5}}, "can't be changed"),
    ({"past_edits": {"fixed_investment": 95}}, "household consumption"), ({"past_edits": {"agriculture": 99}}, "add up"),
    ({"scenario": {"oil": 1e9}}, "oil"), ({"scenario": {"magic": 1}}, "magic"), ({"past_edits": [1]}, "not valid")])
def test_clear_messages_for_bad_input(client, body, text):
    reply = run(client, **body)
    assert reply.status_code == 400 and text in reply.json["error"]


def test_broken_request(client):
    assert client.post("/api/run", data="{", content_type="application/json").status_code == 400
    assert client.get("/api/inputs?country=").status_code == 400


def test_start_year_is_moved_into_the_possible_range(client):
    assert client.get("/api/inputs?country=IND&start=1900").json["start"] == 1970
    assert client.get("/api/inputs?country=IND&start=2100").json["start"] == 2024


def test_several_models(client):
    r = run(client, train=1975, start=2000, models=["similar", "economic"], guided=True).json
    assert r["models"] == ["economic", "similar"] and [c["name"] for c in r["compared"]] == ["economic", "similar", "average"]
    s = r["series"]["gdp_real"]
    assert min(s["sim_economic"][50], s["sim_similar"][50]) <= s["sim"][50] <= max(s["sim_economic"][50], s["sim_similar"][50])
    assert all(v is None for v in s["sim"][:25] + s["run1"][:25]) and s["actual"][0] is not None  # nothing is simulated in the training years
    assert 0 <= r["summary"]["inside"] <= 100 and all(0 <= c["closer"] <= c["cases"] for c in r["compared"])


def test_page_refers_only_to_things_that_exist(client):
    """Every id the script looks up is on the page or made by the script"""
    import re
    page, script = client.get("/").text, client.get("/static/app.js").text
    made = set(re.findall(r'id: "([\w-]+)"', script)) | set(re.findall(r'id="([\w-]+)"', page))
    assert set(re.findall(r'\$\("([\w-]+)"\)', script)) <= made


def test_every_part_of_the_page_is_on_an_existing_tab(client):
    import re
    page, script = client.get("/").text, client.get("/static/app.js").text
    views = re.findall(r'"(\w+)"', re.search(r"const VIEWS = \[(.*?)\]", script).group(1))
    assert [t for t in re.findall(r'id="tab-(\w+)"', page)] == views
    used = {v for part in re.findall(r'data-views="([\w ]+)"', page) for v in part.split()}
    assert used == set(views)


def test_short_term_policy_on_the_page(client, plain):
    r = run(client, scenario={"rate": 2}).json
    effect, s, at = r["policy"]["effect"], r["series"], r["at"]
    assert not r["policy"]["untested"] and len(effect["gdp"]) == 10 and plain["policy"] is None
    peak = min(range(10), key=lambda i: effect["gdp"][i])
    year = at["begin"] + peak + 1
    assert s["gdp_real"]["forecast"][year] < s["gdp_real"]["normal"][year] and s["unemployment"]["forecast"][year] > s["unemployment"]["normal"][year]
    assert s["unemployment"]["normal"] == plain["series"]["unemployment"]["forecast"]
    assert s["unemployment"]["low"][year] < s["unemployment"]["forecast"][year] < s["unemployment"]["high"][year]
    assert run(client, scenario={"spending": 1}).json["policy"]["untested"]  # India was not in that test


def test_the_script_expects_missing_unemployment_lines(client):
    """Unemployment has a forecast, but no simulated past, single runs or separate models"""
    lines = run(client, models=["economic", "similar"], start=2000).json["series"]["unemployment"]
    assert set(lines) == {"actual", "forecast", "low", "high"}
    script = client.get("/static/app.js").text
    assert "s[`forecast_${m}`][end]" not in script and "s.sim[now]" in script and ".filter(n => r.series[n].sim)" in script


def test_events_with_years(client):
    r = run(client, country="PAK", start=2000, scenario={"default": 40, "spending": 1}, when={"default": [2028, None], "spending": [2027, 2029]}).json
    assert r["events"] == [dict(label="Extra government spending, borrowed", first=2027, last=2029, year=False), dict(label="Default: foreign debt cancelled", first=2028, last=None, year=True)]
    at, gdp = r["at"], r["series"]["gdp_real"]
    assert gdp["forecast"][at["begin"] + 1] == gdp["normal"][at["begin"] + 1] and gdp["forecast"][at["begin"] + 4] < gdp["normal"][at["begin"] + 4]
    risk = r["series"]["default_risk"]
    assert r["risk"]["level"] == "raised" and r["risk"]["now"] == pytest.approx(risk["forecast"][at["begin"]], abs=0.06) and risk["actual"][at["begin"]] == pytest.approx(risk["forecast"][at["begin"]])
    assert r["assumed"] == [] and r["weak_control"] is True


def test_assumptions_are_named_and_countries_without_debt_figures_have_no_risk(client):
    r = run(client, country="USA", start=2000, scenario={"sanctions": 1}).json
    assert r["assumed"] == ["Sanctions"] and r["risk"] is None and "default_risk" not in r["series"] and r["weak_control"] is False and r["events"] == []
    assert run(client, country="USA", start=2000, scenario={"default": 40}).status_code == 400


@pytest.mark.parametrize("when", [{"spending": [2020, None]}, {"spending": [2030, 2028]}, {"spending": ["2028", None]}, {"spending": [2028]}, {"spending": 2028}, {"other": [2028, None]}, [2028], {"spending": [True, None]}])
def test_wrong_years_of_a_change(client, when):
    assert run(client, start=2000, scenario={"spending": 1}, when=when).status_code == 400
