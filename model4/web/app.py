"""The web app: one page and the calls it makes."""
import threading
from dataclasses import asdict, fields
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from ..data import BY_NAME, DataError, load_country, recent, sources
from ..engine import balance_sheets, compare
from ..engine.history import actual_values
from ..engine.policy import SPENDING_TESTED
from ..forecast import PRESETS, Scenario
from ..forecast.past_errors import FORECAST, RESULTS, YEARS, to_scale
from ..forecast.scenarios import LIMITS
from ..forecast.unemployment import forecast_unemployment, policy_effects
from ..models import quarterly
from ..models import DEFAULT, EXAMPLES, FIRST, MODELS, RUNS, SHORTEST_TRAINING, check_models, simulate_future, simulate_past, wider, with_estimates
from .inputs import describe, to_overrides

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100_000
app.json.sort_keys = False
_lock = threading.Lock()  # one simulation at a time, so that a download is never started twice

MEASURED = ("observed", "calculated", "interpolated")
# name -> group, label, unit
SCENARIO_LABELS = {
    "spending": ("Short-term policy", "Extra government spending, borrowed", "points of GDP"), "rate": ("Short-term policy", "Central bank interest rate", "points, first year"),
    "productivity": ("Long-term growth", "Productivity growth", "points per year"), "investment": ("Long-term growth", "Investment", "points of GDP"), "schooling": ("Long-term growth", "Pace of schooling", "% faster"),
    "world": ("The rest of the world", "World growth, first two years", "points per year"), "oil": ("The rest of the world", "Oil price", "%"), "trade": ("Who spends and who owes", "Growth of trade", "% per year"),
    "government": ("Who spends and who owes", "Government consumption, paid for", "points of GDP"), "budget": ("Who spends and who owes", "Budget balance", "points of GDP")}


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


@lru_cache(maxsize=8)
def _known_in(code, year):
    """The data a forecast from this year starts from: nothing later, and the IMF's estimates for a year that wasn't measured yet"""
    last = _country(code).last_data_year
    return load_country(code, with_estimates(code)) if year > last else load_country(code, until=year) if year < last else _country(code)


@lru_cache(maxsize=8)
def _newest_begin(code):
    """The newest year a forecast can start from"""
    try:
        return int(recent.estimates(_country(code)).year.max())
    except DataError:  # no estimates for this country
        return int(_country(code).last_data_year)


def _begins(code, start, last):
    """Years the forecast can start from"""
    newest = _newest_begin(code)
    return [*range(start, last + 1), *([newest] if newest > last else [])]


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


def _guessed(data, year):
    """Results without a measured value in that year, and the last year that has one"""
    out = []
    for s, _ in RESULTS.values():
        if data.quality.at[year, s] in ("estimated", "assumed"):
            known = data.quality.index[data.quality[s].isin(["observed", "calculated", "user"]) & (data.quality.index <= year)]
            out.append(dict(label=BY_NAME[s].label, last=int(known.max()) if len(known) else None))
    return out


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
    changes = [dict(name=f.name, group=SCENARIO_LABELS[f.name][0], label=SCENARIO_LABELS[f.name][1], unit=SCENARIO_LABELS[f.name][2], low=LIMITS[f.name][0], high=LIMITS[f.name][1]) for f in fields(Scenario)]
    order = list(SCENARIO_LABELS)
    changes.sort(key=lambda c: order.index(c["name"]))
    presets = {name: dict(text=text, values=asdict(s)) for name, (text, s) in PRESETS.items()}
    countries = sources.countries()[["code", "name"]].sort_values("name").to_dict("records")
    results = {n: dict(label=BY_NAME[s].label, unit=BY_NAME[s].unit) for n, (s, _) in RESULTS.items()} | {"unemployment": dict(label=BY_NAME["unemployment"].label, unit=BY_NAME["unemployment"].unit)}
    return render_template("index.html", setup=dict(countries=countries, changes=changes, presets=presets, results=results, years=YEARS, first=FIRST, shortest=SHORTEST_TRAINING, runs=RUNS,
                                                     models=[dict(name=m, label=label, text=text, on=m in DEFAULT) for m, (label, text) in MODELS.items()],
                                                     quarterly=[dict(name=m, label=label, text=text, on=True) for m, (label, text) in quarterly.MODELS.items()], quarters=dict(longest=quarterly.LONGEST)))


@app.get("/api/inputs")
def inputs():
    code, name = sources.find_country(request.args.get("country", ""))
    with _lock:
        data = _country(code)
        first, last = _years(data)
        start = request.args.get("start", type=int)
        start = min(max(start if start is not None else first, first), last - 1)
        begins, begin = _begins(code, start, last), request.args.get("begin", last, type=int)
        begin = begin if begin in begins else last if begin > last else start
        newest = _known_in(code, begin)
    return jsonify(code=code, name=name, first=first, last=last, start=start, downloaded=str(data.downloaded), past=describe(data, start), latest=describe(newest, begin), begin=begin, begins=begins,
                   past_warnings=data.warnings(start), latest_warnings=newest.warnings(begin))


@app.get("/api/latest")
def latest():
    """The IMF's newest yearly and quarterly figures, next to the World Bank's"""
    code, name = sources.find_country(request.args.get("country", ""))
    with _lock:
        dates = recent.dates()
        try:
            data = _country(code)
        except DataError:
            data = None  # no GDP data, but there may still be other figures
        table, measured_until = recent.outlook(code)
        quarters = recent.quarters(code)
    year = recent.this_year()
    years, before = [year - 2, year - 1, year, year + 1], year - 1

    def bank(column):
        ok = data is not None and before in data.values.index and data.quality.at[before, column] == "observed"
        return float(data.values.at[before, column]) if ok else None

    world_bank = {n: bank(n) for n in ("gdp_usd", "population", "inflation", "unemployment", "current_account", "gross_investment")}
    world_bank["investment"] = world_bank.pop("gross_investment")
    if bank("gdp_real") and before - 1 in data.values.index and data.quality.at[before - 1, "gdp_real"] == "observed":
        world_bank["growth"] = 100 * (data.values.gdp_real[before] / data.values.gdp_real[before - 1] - 1)
    rows = [dict(name=n, label=label, unit=unit, values=_list(table[n], years), world_bank=world_bank.get(n)) for n, (_, label, unit) in recent.OUTLOOK.items() if n not in recent.HIDDEN]
    return jsonify(code=code, name=name, years=years, measured_until=measured_until, rows=rows if len(table) else [], **dates,
                   quarters=[f"{q[:4]} {q[4:]}" for q in quarters.index],
                   quarterly=[dict(name=n, label=label, unit=unit, values=_list(quarters[n], quarters.index)) for n, (label, unit) in recent.QUARTERLY.items() if quarters[n].notna().sum() > 3])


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
        allowed = {f.name for f in fields(Scenario)}
        for k, x in changes.items():
            if k not in allowed or isinstance(x, bool) or not isinstance(x, (int, float)):
                raise BadRequest(f"The change in {k} must be a number")
        scenario = Scenario(**changes).check()
        begins = _begins(code, start, last)
        begin = _whole(body.get("begin", last), "The year the forecast starts from", start, begins[-1])
        if begin not in begins:
            raise BadRequest(f"The forecast can't start from {begin}")
        newest, base = _known_in(code, begin), dict(estimates=True) if begin > last else dict(start=begin) if begin < last else {}
        overrides, latest = to_overrides(data, start, edits), to_overrides(newest, begin, latest_edits)
        accounts = compare(code, start, last, overrides, FORECAST)  # the economic model's own details
        past = simulate_past(code, train, start, last, models, count, overrides, guided)
        future = simulate_future(code, ahead, models, count, latest, scenario, **base)
        normal = simulate_future(code, ahead, models, count, latest, **base) if scenario != Scenario() else None

    end = begin + ahead
    years = list(range(train, max(end, last) + 1))
    imf = recent.continued(data, min(years[-1], last + 6)) if recent.outlook(code)[1] else pd.DataFrame()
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
            lines[f"next{i + 1}"] = pd.Series(future.runs[i, :, j], range(begin, end + 1))
        if n in imf and imf[n].iloc[1:].notna().any():
            lines["imf"] = imf[n]
        if len(models) > 1:
            for m in models:
                lines[f"sim_{m}"], lines[f"forecast_{m}"] = past.models[m][n], future.models[m][n]
        series[n] = {k: _list(s * scale, years) for k, s in lines.items()}

    # unemployment has its own simple forecast, and no simulated past
    known = load_country(code, latest, until=begin) if latest is not None and begin <= last else newest
    jobs = forecast_unemployment(known, begin, ahead, scenario)
    if jobs is not None:
        lines = dict(actual=data.values.unemployment.where(data.quality.unemployment.isin(MEASURED)), forecast=jobs.forecast, low=jobs.low, high=jobs.high)
        if normal is not None:
            lines["normal"] = jobs.normal
        series["unemployment"] = {k: _list(s, years) for k, s in lines.items()}
    policy = None
    if scenario.spending or scenario.rate:
        effect = policy_effects(known, ahead, scenario)
        policy = dict(effect={n: [round(float(x), 2) + 0.0 for x in effect[n]] for n in effect}, untested=bool(scenario.spending) and code not in SPENDING_TESTED)

    def average(a, b, span):
        return 100 * ((b / a) ** (1 / span) - 1)

    summary = dict(actual=average(real[start], real[last], last - start), sim=past.growth(), sim_low=past.growth(past.low), sim_high=past.growth(past.high),
                   trend=accounts.growth().get("baseline"), forecast=future.growth(), low=future.growth(future.low), high=future.growth(future.high),
                   forecast_actual=average(real[begin], real[end], ahead) if end <= last else None,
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

    return jsonify(name=name, code=code, train=train, start=start, last=last, begin=begin, end=end, at=dict(start=start - train, last=last - train, begin=begin - train, end=end - train), imf_date=recent.dates()["published"], years=years, series=series, summary=summary, sheet=grid(sheet, 1), sources=grid(parts, 2),
                   models=models, compared=compared, runs=count, guided=guided,
                   imbalance=float(max(accounts.largest_imbalance(), 0)), guessed_past=_guessed(load_country(code, overrides, until=start), start), guessed_latest=_guessed(known, begin),
                   changed=bool(changes) and scenario != Scenario(), policy=policy, edited=dict(past=len(edits), latest=len(latest_edits)))


def _shown(quarter):
    return f"{quarter[:4]} {quarter[4:]}"


@app.get("/api/quarters/inputs")
def quarter_inputs():
    """Quarters the quarterly simulation can start from"""
    code, name = sources.find_country(request.args.get("country", ""))
    with _lock:
        last, quarters = quarterly.last_quarter(code), quarterly.load_block().quarters
    return jsonify(code=code, name=name, quarters=[_shown(q) for q in quarters[quarterly.SHORTEST_TRAINING:last + 1]])


@app.post("/api/quarters/run")
def quarter_run():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("The request is not valid")
    code, name = sources.find_country(str(body.get("country", "")))
    ahead, models = _whole(body.get("quarters", 8), "The forecast length", 1, quarterly.LONGEST), body.get("models", list(quarterly.MODELS))
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        raise BadRequest("The request is not valid")
    models = quarterly.check_models(models)
    with _lock:
        last, block = quarterly.last_quarter(code), quarterly.load_block()
        choices = {_shown(q): i for i, q in enumerate(block.quarters) if quarterly.SHORTEST_TRAINING <= i <= last}
        start, begin = body.get("start"), body.get("begin", _shown(block.quarters[last]))
        if not isinstance(start, str) or start not in choices or choices[start] >= last or not isinstance(begin, str) or choices.get(begin, -1) < choices[start]:
            raise BadRequest(f"Choose quarters from {next(iter(choices))} to {_shown(block.quarters[last])}, and a forecast that doesn't start before the simulation")
        now, base = choices[start], choices[begin]
        past = quarterly.simulate(code, now, min(last - now, quarterly.LONGEST), models)
        future = quarterly.simulate(code, base, ahead, models)
        actual = quarterly.measured(code)
    index = [str(q) for q in pd.period_range(block.quarters[0], periods=max(base + ahead, last) + 1, freq="Q")]
    empty, series, compared = pd.Series(dtype=float), {}, []
    names = [n for n in quarterly.RESULTS if n in past.table or n in future.table]
    for n in names:
        lines = dict(actual=actual[n])
        for part, (line, low, high, run) in ((past, ("sim", "sim_low", "sim_high", "run")), (future, ("forecast", "low", "high", "next"))):
            lines |= {line: part.table.get(n, empty), low: part.low.get(n, empty), high: part.high.get(n, empty)}
            lines |= {f"{run}{i + 1}": r.get(n, empty) for i, r in enumerate(part.runs)}
            if len(models) > 1:
                lines |= {f"{line}_{m}": t.get(n, empty) for m, t in part.models.items()}
        series[n] = {k: _list(x, index) for k, x in lines.items()}
    shown = {**past.models, **({"average": past.table} if len(models) > 1 else {})}
    for m, table in shown.items():
        closer = cases = 0
        for n in table:
            real = actual[n].reindex(table.index[1:]).dropna()
            if len(real):
                closer, cases = closer + int((real - table[n]).abs().mean() < (real - table[n].iloc[0]).abs().mean()), cases + 1
        misses = {n: float((actual[n].reindex(table.index[1:]) - table[n]).abs().mean()) for n in ("growth_year", "inflation") if n in table}
        compared.append(dict(name=m, closer=closer, cases=cases, **{n: None if np.isnan(x) else round(x, 3) for n, x in misses.items()}))
    real, low, high = (t.reindex(index=past.table.index[1:], columns=past.table.columns) for t in (actual, past.low, past.high))
    known = real.notna() & low.notna()
    inside = 100 * float(((real >= low) & (real <= high) & known).to_numpy().sum() / known.to_numpy().sum()) if known.to_numpy().any() else None
    return jsonify(quarterly=True, code=code, name=name, years=[_shown(q) for q in index], series=series, models=models, compared=compared, inside=inside,
                   labels={n: dict(label=recent.QUARTERLY[n][0], unit=recent.QUARTERLY[n][1]) for n in names},
                   start=start, begin=begin, end=_shown(index[base + ahead]), last=_shown(block.quarters[last]), sim_end=_shown(past.table.index[-1]),
                   at=dict(start=now, last=last, begin=base, end=base + ahead, sim_end=now + len(past.table) - 1),
                   carried={n: _shown(q) for n, q in future.carried.items()}, missing=[recent.QUARTERLY[n][0] for n in quarterly.RESULTS if n not in names], downloaded=recent.dates()["downloaded"])
