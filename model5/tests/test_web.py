"""The page: what it accepts, what it refuses, and that the script and the page fit together."""
import re
from pathlib import Path

import pytest

from model5.experiments import CHANGES, RUNS
from model5.game import POLICIES
from model5.web import app as web

HOST = {"Host": "127.0.0.1:5005"}
FOLDER = Path(web.__file__).parent
NOTHING = dict.fromkeys(POLICIES, 0)


@pytest.fixture
def page():
    return web.app.test_client()


def test_the_page_is_safe_and_only_for_this_computer(page):
    r = page.get("/", headers=HOST)
    assert r.status_code == 200 and "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert not re.search(r"<script(?![^>]*src=)|style=|onclick=", r.text)
    assert page.get("/", headers={"Host": "example.com"}).status_code == 403


def test_the_script_only_uses_parts_that_exist():
    script, html = (FOLDER / "static" / "app.js").read_text(), (FOLDER / "templates" / "index.html").read_text()
    ids = set(re.findall(r'id="([\w-]+)"', html))
    assert set(re.findall(r'\$\("([\w-]+)"\)', script)) <= ids
    assert re.findall(r'id="tab-([\w-]+)"', html) == re.findall(r'"(\w+)"', re.search(r"VIEWS = \[(.*?)\]", script)[1])


def test_info_lists_everything(page):
    r = page.get("/api/info", headers=HOST).json
    assert [c["name"] for c in r["changes"]] == list(CHANGES) and [p["name"] for p in r["policies"]] == list(POLICIES)
    assert len(r["facts"]) == 10 and r["forecast_test"]["tests"]


@pytest.mark.parametrize("body", [None, [], {}, {"change": "magic", "size": 1}, {"change": ["rate"], "size": 1}, {"change": "rate"}, {"change": "rate", "size": 99}, {"change": "rate", "size": True}, {"change": "rate", "size": 0},
                                  {"change": "rate", "size": 1, "runs": RUNS[1] + 1}, {"change": "rate", "size": 1, "runs": 20, "country": "XXX"}])
def test_bad_experiments_are_refused(page, body):
    r = page.post("/api/experiment", headers=HOST, json=body)
    assert r.status_code == 400 and r.json["error"]


def test_an_experiment(page):
    r = page.post("/api/experiment", headers=HOST, json=dict(change="energy", size=20, runs=20)).json
    assert r["leak"] < 1e-9 and max(r["results"]["inflation"]["effect"]["mean"]) > 3  # 20% dearer to make must show in prices
    for x in r["results"].values():
        assert len(x["effect"]["mean"]) == len(r["years"]) and all(a <= b <= c for a, b, c in zip(x["effect"]["low"], x["effect"]["middle"], x["effect"]["high"]))


def test_a_game(page, monkeypatch):
    monkeypatch.setattr(web, "GAME_HOUSEHOLDS", 200)
    assert page.post("/api/game/new", headers=HOST, json={"country": "XXX"}).status_code == 400
    g = page.post("/api/game/new", headers=HOST, json={"country": "IND"}).json
    play = lambda **change: page.post("/api/game/play", headers=HOST, json=dict(id=g["id"], policy=NOTHING | change))
    assert g["year"] == 0 and g["score"]["total"] is None
    assert play(rate=9).status_code == 400 and page.post("/api/game/play", headers=HOST, json=dict(id="x", policy=NOTHING)).status_code == 400
    for _ in range(2):
        r = play(spending=3, transfer=1)
        assert r.status_code == 200
    assert play(spending=3).status_code == 400 and "left" in play(spending=3).json["error"]  # the money is used up
    for _ in range(6):
        r = play()
    assert r.json["over"] and 0 <= r.json["score"]["total"] <= 100 and play().status_code == 400
