"""The web page of the small economy: experiments, a game, and how far the model can be trusted."""
import json
import math
import secrets
import threading
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request

from model4.data import DataError

from ..countries import COUNTRIES, start_values
from ..economy import Settings
from ..experiments import CHANGES, RESULTS, RUNS, YEARS, compare, summary
from ..facts import FILE as FACTS
from ..forecast_test import SUMMARY as FORECAST_TEST
from ..game import POLICIES, ROOM, TAX_WORTH, Game
from ..game import YEARS as GAME_YEARS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10_000
app.json.sort_keys = False  # keep the order of the lists
GAME_HOUSEHOLDS = 500  # a smaller economy, so that a year takes about a second
KEPT = 10  # games that are remembered
_lock = threading.Lock()  # one simulation at a time
_games = OrderedDict()


@app.before_request
def only_this_computer():
    """Refuse other host names, so that a website open in the same browser can't reach the app under a name of its own"""
    if request.host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
        return jsonify(error="Open the app at http://127.0.0.1"), 403


@app.after_request
def safety_headers(response):
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; frame-ancestors 'self'; base-uri 'none'; form-action 'self'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.errorhandler(DataError)
def data_error(error):
    return jsonify(error=str(error)), 400


def _body():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise DataError("The request is not valid")
    return body


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise DataError(f"{name} must be from {low} to {high}")
    return value


def _saved(file):
    return json.loads(file.read_text()) if file.exists() else None


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/info")
def info():
    return jsonify(changes=[dict(name=n, text=c[0], unit=c[1], usual=c[2], low=c[3], high=c[4]) for n, c in CHANGES.items()], runs=RUNS, countries=COUNTRIES,
                   policies=[dict(name=n, label=p[0], unit=p[1], low=p[2], high=p[3], text=p[4]) for n, p in POLICIES.items()], room=ROOM, tax_worth=TAX_WORTH, years=GAME_YEARS,
                   facts=_saved(FACTS), forecast_test=_saved(FORECAST_TEST))


@app.post("/api/experiment")
def experiment():
    body = _body()
    change, country = body.get("change"), body.get("country")
    if not isinstance(change, str) or change not in CHANGES:
        raise DataError("Choose one of the changes")
    if country is not None and (not isinstance(country, str) or country not in COUNTRIES):
        raise DataError("Choose one of the countries")
    size, runs = _number(body.get("size"), *CHANGES[change][3:5], "The size"), _number(body.get("runs", 40), *RUNS, "The number of runs")
    if size == 0:
        raise DataError("Choose a size other than 0")
    with _lock:
        found = compare(change, size, start_values(country).settings if country else Settings(), int(runs))
    effect, base, new = summary(found["effect"]), summary(found["base"]), summary(found["new"])
    lists = lambda s, i: {k: [round(float(x), 3) for x in v[:, i]] for k, v in s.items()}
    unequal = found["inequality"]
    return jsonify(change=change, size=size, runs=int(runs), years=list(range(1, YEARS + 1)),
                   results={n: dict(label=label, unit="%" if n == "gdp" else "points", effect=lists(effect, i), base=lists(base, i), new=lists(new, i)) for i, (n, (label, _)) in enumerate(RESULTS.items()) if n != "growth"},
                   inequality=dict(mean=round(float(unequal.mean()), 2), error=round(float(unequal.std(ddof=1) / math.sqrt(len(unequal))), 2)), leak=found["leak"])


def _state(name, g):
    over = g.year >= GAME_YEARS
    return dict(id=name, country=COUNTRIES[g.country], year=g.year, years=GAME_YEARS, room=round(g.room, 1), over=over, mine=[{k: round(v, 2) for k, v in y.items()} for y in g.results("mine")],
                twin=[{k: round(v, 2) for k, v in y.items()} for y in g.results("twin")], events=[h["event"] for h in g.history], score=g.score("mine"), twin_score=g.score("twin"),
                normal=dict(growth=round(g.start.settings.growth + g.start.settings.people, 1), inflation=g.start.settings.target, unemployment=round(100 * g.start.settings.normal, 1)))


@app.post("/api/game/new")
def game_new():
    country = _body().get("country")
    if not isinstance(country, str) or country not in COUNTRIES:
        raise DataError("Choose one of the countries")
    with _lock:
        g = Game(start_values(country, households=GAME_HOUSEHOLDS), secrets.randbelow(10 ** 6))
        g.country = country
        name = secrets.token_hex(8)
        _games[name] = g
        while len(_games) > KEPT:
            _games.popitem(last=False)
        return jsonify(_state(name, g))


@app.post("/api/game/play")
def game_play():
    body = _body()
    name, chosen = body.get("id"), body.get("policy")
    if not isinstance(chosen, dict) or set(chosen) != set(POLICIES):
        raise DataError("The policies are not complete")
    policy = {n: float(_number(chosen[n], p[2], p[3], p[0])) for n, p in POLICIES.items()}
    with _lock:
        if not isinstance(name, str) or name not in _games:
            raise DataError("This game is over. Start a new one")
        g = _games[name]
        if g.year >= GAME_YEARS:
            raise DataError("This game is over. Start a new one")
        if g.cost(policy) > g.room + 1e-9:
            raise DataError(f"This costs {g.cost(policy):.1f}% of GDP, but only {g.room:.1f}% is left")
        g.play(policy)
        return jsonify(_state(name, g))
