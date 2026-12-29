"""Random effect sizes, chances, and the game "Beat the model"."""
import random
import re
from pathlib import Path

import numpy as np
import pytest

from model4.data import DataError
from model4.engine.policy import EFFECTS
from model4.forecast.scenarios import LIMITS, Scenario, varied
from model4.models import simulate_future
from model4.web.app import app
from model4.web import play

HOST = {"Host": "127.0.0.1:5004"}
FOLDER = Path(play.__file__).parent


def test_estimated_effects_stay_in_their_likely_range():
    e = EFFECTS["default"]
    sizes = np.array([e.size * dict(s)["default"] for _, s in varied(Scenario(default=50), 200)])
    inside = ((sizes >= e.low) & (sizes <= e.high)).mean()
    assert 0.75 <= inside <= 0.85 and np.median(sizes) == pytest.approx(e.size, rel=0.02)


def test_the_doubt_about_assumed_changes():
    name, value = "productivity", 0.4
    sizes = lambda doubt: np.array([getattr(s, name) for s, _ in varied(Scenario(**{name: value}), 200, doubt)])
    assert (sizes(0.0) == value).all()
    half = sizes(0.5)
    assert 0.75 <= ((half >= value / 2) & (half <= value * 1.5)).mean() <= 0.85
    assert (sizes(1.0) >= 0).all() and sizes(1.0).max() <= LIMITS[name][1]  # never turns into the opposite


def test_the_middle_stays_and_the_chances_are_possible():
    plain = simulate_future("IND", runs=200)
    sure, unsure = (simulate_future("IND", runs=200, scenario=Scenario(productivity=1.0), doubt=d) for d in (0.0, 1.0))
    assert sure.table.gdp_real.equals(unsure.table.gdp_real)
    assert set(plain.chances) == {"smaller", "shrinks"} and all(0 <= x <= 100 for x in plain.chances.values())
    c = unsure.chances
    assert c["change_low"] < sure.chances["change_low"] + 1e-9 and c["change_high"] > sure.chances["change_high"] and c["change_lowers"] == 0
    with pytest.raises(DataError):
        simulate_future("IND", runs=200, doubt=2)


def test_the_page_accepts_doubt():
    page = app.test_client()
    for bad in (True, "x", -1, 2):
        r = page.post("/api/run", headers=HOST, json=dict(country="IND", train=1960, start=2000, years=10, count=100, models=["economic"], doubt=bad))
        assert r.status_code == 400 and "doubt" in r.json["error"]


def test_a_round_hides_the_answer_and_can_be_guessed_once():
    r = play.new_round(random.Random(4))
    kept = play._rounds[r["id"]]
    data = play.load_country(kept["code"])
    assert data.name not in str(r) and kept["code"] not in str(r["clues"])
    assert len(r["history"]) == play.BEFORE + 1 and r["history"][-1] == 100 and r["end"] - r["start"] == play.AFTER
    a = play.answer(r["id"], 3.0)
    gdp = data.values.gdp_real
    assert a["name"] == data.name and a["growth"]["real"] == pytest.approx(100 * ((gdp[r["end"]] / gdp[r["start"]]) ** 0.1 - 1), abs=0.01)
    assert all(low <= m <= high for low, m, high in zip(a["low"], a["model"], a["high"]))
    with pytest.raises(DataError):
        play.answer(r["id"], 3.0)


def test_points():
    assert play.points(3, 3) == 100 and play.points(3, 4) == 75 and play.points(-5, 5) == 0


def test_the_web_part_of_the_game():
    page = app.test_client()
    assert page.get("/play", headers=HOST).status_code == 200
    r = page.post("/api/play/new", headers=HOST, json={}).json
    for bad in (None, "3", True, 99, float("nan")):
        assert page.post("/api/play/guess", headers=HOST, json=dict(id=r["id"], guess=bad)).status_code == 400
    assert page.post("/api/play/guess", headers=HOST, json=dict(id=[1], guess=1)).status_code == 400
    assert page.post("/api/play/other", headers=HOST, json=dict(id=r["id"])).status_code == 400


def test_the_script_only_uses_parts_that_exist():
    script, html = (FOLDER / "static" / "play.js").read_text(), (FOLDER / "templates" / "play.html").read_text()
    assert set(re.findall(r'\$\("([\w-]+)"\)', script)) <= set(re.findall(r'id="([\w-]+)"', html))
    assert not re.search(r"<script(?![^>]*src=)|style=|onclick=", html)
