"""The web app: one page and the calls it makes."""
import threading
from dataclasses import asdict, fields
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from ..data import BY_NAME, DataError, load_country, sources
from ..engine import balance_sheets, compare
from ..engine.history import actual_values
from ..forecast import PRESETS, Scenario
from ..forecast.past_errors import FORECAST, RESULTS, YEARS, to_scale
from ..forecast.scenarios import LIMITS
from ..models import DEFAULT, EXAMPLES, FIRST, MODELS, RUNS, SHORTEST_TRAINING, check_models, simulate_future, simulate_past, wider
from .inputs import describe, to_overrides

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100_000
app.json.sort_keys = False
_lock = threading.Lock()  # one simulation at a time, so that a download is never started twice

MEASURED = ("observed", "calculated", "interpolated")
SCENARIO_LABELS = {
    "productivity": ("Productivity growth", "points per year"), "investment": ("Investment", "points of GDP"), "schooling": ("Pace of schooling", "% faster"),
    "world": ("World growth, first two years", "points per year"), "oil": ("Oil price", "%"), "trade": ("Growth of trade", "% per year"),
    "government": ("Government consumption", "points of GDP"), "budget": ("Budget balance", "points of GDP")}


class BadRequest(DataError):
    pass


@app.before_request
def only_this_computer():
    """Refuse other host names, so that a website open in the same browser can't reach the app under a name of its own"""
    if request.host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
        return jsonify(error="Open the app at http://127.0.0.1"), 403


@app.after_request
def safety_headers(response):
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; frame-ancestors 'self'; base-uri 'none'; form-action 'self'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-cache"  # so that a new version of the page is used at once
    return response


@app.errorhandler(DataError)
def data_error(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="The request is too large"), 413


@app.errorhandler(500)
def server_error(error):
    return jsonify(error="Something went wrong in the simulation. The terminal window shows the details."), 500


@lru_cache(maxsize=8)
def _country(code):
    return load_country(code)


def _whole(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise BadRequest(f"{name} must be a whole number from {low} to {high}")
    return value


def _years(data):
    """Years the past can be simulated from"""
    v = data.values
    measured = data.quality.gdp_real.isin(["observed", "user"])  # a simulation can't use GDP that is only known from later years
    ok = v.index[(v.index >= v.index[measured].min()) & v.gdp_real.notna() & v.population.notna()]
    return max(int(ok.min()), FIRST + SHORTEST_TRAINING), int(data.last_data_year)


def _list(series, years):
    """Values for the given years, with None where there is no value"""
    return [None if x is None or not np.isfinite(x) else float(f"{x:.7g}") for x in (series.get(y, np.nan) for y in years)]


def _measured(data, start, end):
    """What really happened. Estimates are left out"""
    table = actual_values(data.values.loc[start:end]).astype(float)
    for name, (source, _) in RESULTS.items():
        table[name] = table[name].where(data.quality.loc[start:end, source].isin(MEASURED))
    return table


def _guessed(quality):
    return [BY_NAME[s].label for s, _ in RESULTS.values() if quality[s] in ("estimated", "assumed")]


def _closeness(table, actual, start, last):
    """In the last measured year: how many results the simulation gets closer to than assuming that nothing changes"""
    closer = cases = 0
    for n in RESULTS:
        known = actual[n].loc[start + 1:last].dropna()
        if len(known) and np.isfinite(table[n][start]):
            year = known.index[-1]
            miss, still = (abs(to_scale(n, known[year]) - to_scale(n, table[n][y])) for y in (year, start))
            closer, cases = closer + int(miss < still), cases + 1
    return dict(closer=closer, cases=cases)


def _inside(past, actual):
    """Share of the measured values after the training years that are inside the 80% range"""
    real, low, high = (t.loc[past.start + 1:past.end, list(RESULTS)] for t in (actual, past.low, past.high))
    known = real.notna() & low.notna()
    return 100 * ((real >= low) & (real <= high) & known).to_numpy().sum() / max(known.to_numpy().sum(), 1)


@app.get("/")
def home():
    changes = [dict(name=f.name, label=SCENARIO_LABELS[f.name][0], unit=SCENARIO_LABELS[f.name][1], low=LIMITS[f.name][0], high=LIMITS[f.name][1]) for f in fields(Scenario)]
    order = list(SCENARIO_LABELS)
    changes.sort(key=lambda c: order.index(c["name"]))
    presets = {name: dict(text=text, values=asdict(s)) for name, (text, s) in PRESETS.items()}
    countries = sources.countries()[["code", "name"]].sort_values("name").to_dict("records")
    results = {n: dict(label=BY_NAME[s].label, unit=BY_NAME[s].unit) for n, (s, _) in RESULTS.items()}
    return render_template("index.html", setup=dict(countries=countries, changes=changes, presets=presets, results=results, years=YEARS, first=FIRST, shortest=SHORTEST_TRAINING, runs=RUNS,
                                                     models=[dict(name=m, label=label, text=text, on=m in DEFAULT) for m, (label, text) in MODELS.items()]))


@app.get("/api/inputs")
def inputs():
    code, name = sources.find_country(request.args.get("country", ""))
    with _lock:
        data = _country(code)
    first, last = _years(data)
    start = request.args.get("start", type=int)
    start = min(max(start if start is not None else first, first), last - 1)
    return jsonify(code=code, name=name, first=first, last=last, start=start, downloaded=str(data.downloaded), past=describe(data, start), latest=describe(data, last),
                   past_warnings=data.warnings(start), latest_warnings=data.warnings(last))


@app.post("/api/run")
def run():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("The request is not valid")
    code, name = sources.find_country(str(body.get("country", "")))
    with _lock:
        data = _country(code)
        first, last = _years(data)
        start = _whole(body.get("start"), "The last training year", first, last - 1)
        train = _whole(body.get("train", FIRST), "The first training year", FIRST, start - SHORTEST_TRAINING)
        ahead = _whole(body.get("years", YEARS), "The forecast length", 1, YEARS)
        count = _whole(body.get("runs", 500), "The number of runs", *RUNS)
        models, guided = body.get("models", list(DEFAULT)), body.get("guided", False)
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models) or not isinstance(guided, bool):
            raise BadRequest("The request is not valid")
        models = check_models(models)
        edits, latest_edits, changes = (body.get(k) or {} for k in ("past_edits", "latest_edits", "scenario"))
        if not all(isinstance(x, dict) for x in (edits, latest_edits, changes)):
            raise BadRequest("The request is not valid")
        known = {f.name for f in fields(Scenario)}
        for k, x in changes.items():
            if k not in known or isinstance(x, bool) or not isinstance(x, (int, float)):
                raise BadRequest(f"The change in {k} must be a number")
        scenario = Scenario(**changes).check()
        overrides, latest = to_overrides(data, start, edits), to_overrides(data, last, latest_edits)
        accounts = compare(code, start, last, overrides, FORECAST)  # the economic model's own details
        past = simulate_past(code, train, start, last, models, count, overrides, guided)
        future = simulate_future(code, ahead, models, count, latest, scenario)
        normal = simulate_future(code, ahead, models, count, latest) if scenario != Scenario() else None

    years = list(range(train, last + ahead + 1))
    actual = _measured(data, min(train, start), last)
    real = data.values.gdp_real
    series = {}
    for j, n in enumerate(RESULTS):
        scale = 100 / real[start] if n == "gdp_real" else 1  # GDP is shown as an index, because local prices mean little
        lines = dict(actual=actual[n], sim=past.table[n], sim_low=past.low[n], sim_high=past.high[n], forecast=future.table[n], low=future.low[n], high=future.high[n])
        if normal is not None:
            lines["normal"] = normal.table[n]
        if n == "gdp_real" and accounts.baseline is not None:
            lines["trend"] = accounts.baseline
        for i in range(EXAMPLES):
            lines[f"run{i + 1}"] = pd.Series(past.runs[i, :, j], range(start, last + 1))
            lines[f"next{i + 1}"] = pd.Series(future.runs[i, :, j], range(last, last + ahead + 1))
        if len(models) > 1:
            for m in models:
                lines[f"sim_{m}"], lines[f"forecast_{m}"] = past.models[m][n], future.models[m][n]
        series[n] = {k: _list(s * scale, years) for k, s in lines.items()}

    def average(a, b, span):
        return 100 * ((b / a) ** (1 / span) - 1)

    summary = dict(actual=average(real[start], real[last], last - start), sim=past.growth(), sim_low=past.growth(past.low), sim_high=past.growth(past.high),
                   trend=accounts.growth().get("baseline"), forecast=future.growth(), low=future.growth(future.low), high=future.growth(future.high),
                   normal=normal.growth() if normal else None, inside=_inside(past, actual),
                   gdp_change=100 * (future.table.gdp_real[future.end] / normal.table.gdp_real[future.end] - 1) if normal else None,
                   wider=100 * (wider(models, train, start, last - start).mean() - 1),  # % larger misses after a short training, all results
                   official_population=data.values.population.get(future.end, np.nan))
    summary = {k: None if x is None or not np.isfinite(x) else round(float(x), 3) for k, x in summary.items()}
    compared = [dict(name=m, growth=round(past.growth(t), 3), forecast=round(future.growth(future.models[m]), 3), **_closeness(t, actual, start, last))
                for m, t in past.models.items()]
    if len(models) > 1:
        compared.append(dict(name="average", growth=round(past.growth(), 3), forecast=round(future.growth(), 3), **_closeness(past.table, actual, start, last)))
    economic = accounts.guided if guided else accounts.blind
    sheet, parts = balance_sheets(economic.loc[last]), accounts.sources_of_growth()[["actual", "guided" if guided else "blind"]]
    parts.columns = ["actual", "sim"]
    if edits:
        parts = parts.drop(columns="actual")

    def grid(table, digits):
        return dict(columns=list(table.columns), rows=[[i, *(float(round(x, digits)) + 0.0 for x in r)] for i, r in zip(table.index, table.to_numpy(float))])

    return jsonify(name=name, code=code, train=train, start=start, last=last, end=last + ahead, years=years, series=series, summary=summary, sheet=grid(sheet, 1), sources=grid(parts, 2),
                   models=models, compared=compared, runs=count, guided=guided,
                   imbalance=float(max(accounts.largest_imbalance(), 0)), guessed_past=_guessed(accounts.quality), guessed_latest=_guessed(data.quality.loc[last]),
                   changed=bool(changes) and scenario != Scenario(), edited=dict(past=len(edits), latest=len(latest_edits)))
