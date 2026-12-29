"""Real countries as a start, nothing known from later years, and the rules of the game."""
import numpy as np
import pytest

from model4.data import DataError
from model5.countries import COUNTRIES, prepare, run_country, start_values, yearly_forecast
from model5.countries import Tuned
from model5.forecast_test import PASS, WEIGHTS, draws, score
from model5.game import EVENTS, POLICIES, ROOM, YEARS, Game

NOTHING = dict.fromkeys(POLICIES, 0.0)


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_offered_countries_can_start(country):
    s = start_values(country).settings
    assert -4 <= s.growth <= 4 and 0 <= s.target <= 30 and 0.02 <= s.normal <= 0.25 and 0.1 <= s.debt <= 1.5


def test_nothing_later_than_the_start_is_used(monkeypatch):
    import model5.countries as c
    asked, real = [], c.load_country
    monkeypatch.setattr(c, "load_country", lambda code, until=None: asked.append(until) or real(code, until=until))
    start_values("BRA", 2005)
    assert asked == [2005]


def test_a_country_without_figures_is_refused():
    with pytest.raises(DataError):
        start_values("IND", 1965)


def test_a_country_run_gives_yearly_results():
    start = start_values("USA", 2010, households=300)
    rows, leak = run_country((start, 1, 2, Tuned(), start.settings))
    y = yearly_forecast(rows)
    assert y.shape == (2, 3) and np.isfinite(y).all() and leak < 1e-9


@pytest.fixture(scope="module")
def played():
    g = Game(start_values("IND", households=300), 3)
    twin = [y for y in g.results("twin")]
    for year in range(YEARS):
        g.play(NOTHING | ({"rate": 3.0, "tax": 2.0} if year < 2 else {}))
    return g, twin


def test_the_game_balances_and_ends_with_a_score(played):
    g, _ = played
    assert g.leak < 1e-9 and g.year == YEARS and len(g.results("mine")) == YEARS + 1
    for side in ("mine", "twin"):
        s = g.score(side)
        assert 0 <= s["total"] <= 100 and [n for n, _ in s["parts"]] == ["Growth", "Jobs", "Prices", "Debt", "Equality"]


def test_three_surprises_come_and_taxes_add_room(played):
    g, _ = played
    happened = [h["event"] for h in g.history]
    assert sum(e is not None for e in happened) == 3 and happened[0] is None and happened[-1] is None
    assert set(filter(None, happened)) <= set(EVENTS.values()) and g.room > ROOM


def test_without_policies_you_equal_your_twin():
    g = Game(start_values("USA", households=300), 5)
    for _ in range(3):
        g.play(NOTHING)
    assert g.results("mine") == g.results("twin") and g.score("mine") == g.score("twin")


def test_the_forecast_rule_can_pass_and_fail():
    import pandas as pd
    luck, rows = np.random.default_rng(1), []
    for c in range(30):
        for h in range(1, 6):
            rows.append(dict(country=str(c), ahead=h, gdp=2.0 * h, gdp_model4=3.0 * h, gdp_same=0.0, gdp_abm=(1.0 + luck.normal(0, 0.1)) * h))
    good = pd.DataFrame(rows)
    bad = good.assign(gdp_abm=9.0 * good.ahead)
    assert draws(good, 0.5, ("gdp",)) >= PASS and draws(bad, 0.5, ("gdp",)) < PASS
    assert score(good, 0.0, ("gdp",)).to_numpy() == pytest.approx(1) and WEIGHTS[0] == 0
