"""Tests for bad data, missing internet and unusual countries. They never go online."""
import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from model4.data import BY_NAME, DataError, load_country, sources
from model4.engine import Settings, check_accounts, simulate
from model4.forecast import Scenario, forecast
from model4.web import app

FOLDER = Path(sources.__file__).parent.parent
SAVED = sorted(p.stem for p in (sources.CACHE / "countries").glob("*.csv"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(url, *args, **kwargs):
        raise DataError(f"Could not download {url}: offline")
    monkeypatch.setattr(sources, "_download", fail)


def spending(t):
    return t.household_consumption + t.fixed_investment + t.government_consumption + t.exports - t.imports


def test_every_country_is_saved_for_offline_use():
    assert set(SAVED) == set(sources.countries().code) and len(SAVED) == 217


@pytest.mark.parametrize("code", SAVED[::12])
def test_unusual_countries_and_extreme_changes(code):
    try:
        normal = forecast(code)
    except DataError as error:
        assert "needed" in str(error)
        return
    worst = forecast(code, scenario=Scenario(productivity=-5, investment=-20, government=15, budget=-15, world=-10, oil=400))
    best = forecast(code, scenario=Scenario(productivity=5, investment=20, government=-15, budget=15, world=10, oil=-90, schooling=200, trade=10))
    for f in (normal, worst, best):
        assert np.isfinite(f.table.iloc[1:].to_numpy(float)).all() and check_accounts(f.economic).max() < 1e-6
        total = spending(f.table)
        assert abs(total.iloc[-1] - 100) < 0.2 * abs(total.iloc[0] - 100) + 0.1
        assert f.table.household_consumption.iloc[1:].min() > 9.99 and f.table.population.min() > 0


def test_damaged_file_is_downloaded_again(tmp_path, monkeypatch):
    fresh = sources._read(sources.CACHE / "countries" / "KEN.csv", ["name"])
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    monkeypatch.setattr(sources, "_download_country", lambda code: fresh)
    path = tmp_path / "countries" / "KEN.csv"
    path.parent.mkdir()
    for damage in (b"", b"<html>error</html>", b"\xff\xfe\x00", b"name,year\ngdp_real,1990\n"):
        path.write_bytes(damage)
        values, _, _ = sources.country_series("KEN")
        assert values.gdp_real.notna().any() and len(sources._read(path, ["kind"])) == len(fresh)
    assert [p.name for p in path.parent.iterdir()] == ["KEN.csv"]  # no temporary files left


def test_clear_message_without_internet(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    with pytest.raises(DataError, match="Could not download"):
        sources.countries()


@pytest.mark.parametrize("answer", [b"<html>busy</html>", b"", b"[]", b"{}", b'[{"message": [{"value": "bad code"}]}]', b"\xff"])
def test_unusable_answer_from_the_world_bank(monkeypatch, answer):
    monkeypatch.setattr(sources, "_download", lambda url: answer)
    with pytest.raises(DataError):
        sources._world_bank("IND", ["X"], 2)


def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "x.csv"
    sources._save(path, b"old")
    monkeypatch.setattr(sources.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        sources._save(path, b"new")
    assert path.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1


def test_impossible_published_values_are_left_out():
    somalia, venezuela = load_country("Somalia"), load_country("Venezuela")  # also finds short names
    assert somalia.values.government_debt.max() < 500 and somalia.values.broad_money.max() < 600
    assert venezuela.values.exports.min() > 1
    assert simulate(load_country("Venezuela", until=2007), 2007, 2017).external_debt.max() < 200


def test_wages_from_abroad_are_counted_once():
    table = simulate(load_country("Lesotho", until=1994), 1994, 2010)
    assert table.current_account.abs().max() < 30 and table.household_consumption.max() < 200


def test_message_names_the_year_when_data_starts_later():
    with pytest.raises(DataError, match="1975 or earlier"):
        load_country("Angola", until=1975)


def test_web_start_years_can_all_be_simulated():
    client = app.test_client()
    for code in ("AGO", "RUS", "DEU"):
        first = client.get(f"/api/inputs?country={code}").json["first"]
        assert client.post("/api/run", json={"country": code, "start": first, "years": 1}).status_code == 200


def test_web_app_only_answers_this_computer():
    client = app.test_client()
    assert client.get("/", headers={"Host": "evil.example:5004"}).status_code == 403
    assert client.get("/", headers={"Host": "127.0.0.1:5004"}).status_code == 200
    assert "default-src 'self'" in client.get("/").headers["Content-Security-Policy"]
    assert client.post("/api/run", data=b"x" * 200_000, content_type="application/json").status_code in (400, 413)


def test_documentation_matches_the_settings():
    text = (FOLDER / "MODEL.md").read_text()
    table = dict(re.findall(r"^\| `(\w+)` \| (\S+) \|", text, re.M))
    assert table == {f.name: str(f.default) for f in dataclasses.fields(Settings)}


def test_every_variable_has_a_unit_and_source():
    assert all(v.unit and v.label and v.source and v.code for v in BY_NAME.values())
