"""Downloads country data and keeps a copy in model4/data/cache, so each country is only downloaded once."""
import difflib
import hashlib
import http.client
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .variables import BY_NAME, OWID, PROJECTED, PWT, VARIABLES, WB_SOURCE_ID

CACHE = Path(__file__).parent / "cache"
WORLD_BANK = "https://api.worldbank.org/v2/country/{country}/indicator/{codes}?source={source}&format=json&per_page=20000&date={dates}"
COUNTRIES_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
PWT_URL = "https://dataverse.nl/api/access/datafile/554030?format=original"
PWT_SIZE = 3739965
OIL_URL = "https://ourworldindata.org/grapher/crude-oil-prices.csv"
BARRELS_PER_CUBIC_METRE = 6.2898
FIRST_YEAR, LAST_PROJECTED_YEAR = 1960, 2050
PEER_YEARS = "2000:2010"  # years compared across countries when estimating missing values
OTHER_NAMES = {"south korea": "KOR", "north korea": "PRK", "russia": "RUS", "iran": "IRN", "egypt": "EGY", "uk": "GBR", "usa": "USA", "us": "USA",
               "america": "USA", "turkey": "TUR", "vietnam": "VNM", "venezuela": "VEN", "syria": "SYR", "laos": "LAO", "hong kong": "HKG",
               "ivory coast": "CIV", "yemen": "YEM", "slovakia": "SVK", "kyrgyzstan": "KGZ", "czech republic": "CZE", "dr congo": "COD"}


RISK_CODES = (("DT.TDS.DECT.EX.ZS", 2, "debt_service"), ("GOV_WGI_CC.EST", 3, "control_of_corruption"))

# Changes when the variable list changes, so that saved countries are downloaded again
CODES = hashlib.md5(",".join(v.code for v in VARIABLES).encode()).hexdigest()[:8]


# Published values outside these limits are treated as missing. % of GDP. The limits lie just above the highest believable values,
# such as broad money of 481% in Hong Kong
POSSIBLE = {"household_consumption": (1, 250), "government_consumption": (0.1, 150), "gross_investment": (-10, 150), "fixed_investment": (0.1, 150),
            "exports": (0.1, 500), "imports": (0.1, 500), "broad_money": (0.1, 500), "private_credit": (0.05, 400), "government_debt": (0, 500),
            "government_revenue": (0.1, 400), "government_balance": (-250, 150), "industry": (0, 100)}


class DataError(Exception):
    """A problem with the data that the user needs to know about"""


def _download(url, tries=3, headers=None, timeout=20):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "python-client", **(headers or {})})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as error:  # OSError includes timeouts and refused connections
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429
            if refused or attempt == tries - 1:
                raise DataError(f"Could not download {url.split('?')[0]}: {error}") from error
            time.sleep(2 ** attempt)


def _save(path, content):
    """Write through a temporary file, so an interrupted download never leaves a broken copy"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".part")  # a name of its own, in case two programs save at once
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _json(url):
    content = _download(url)
    try:
        return json.loads(content)
    except ValueError as error:
        raise DataError(f"{url.split('?')[0]} did not send usable data. It may be down for a moment, so try again later") from error


def _read(path, columns):
    """A saved table, or None if there is none or it is damaged (it is then downloaded again)"""
    try:
        table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except (FileNotFoundError, ValueError):  # ValueError covers unreadable and empty tables
        return None
    return table if len(table) and set(columns) <= set(table.columns) else None


def _world_bank(country, codes, source, dates=f"{FIRST_YEAR}:{LAST_PROJECTED_YEAR}"):
    """Return rows of (country, code, year, value), without missing values"""
    url = WORLD_BANK.format(country=country, codes=";".join(codes), source=source, dates=dates)
    rows, page, pages = [], 1, 1
    while page <= pages:
        reply = _json(f"{url}&page={page}")
        if not isinstance(reply, list) or len(reply) < 2:
            message = reply[0].get("message") if isinstance(reply, list) and reply and isinstance(reply[0], dict) else "unexpected answer"
            raise DataError(f"The World Bank rejected the request for {', '.join(codes)}: {message}")
        pages = reply[0]["pages"]
        rows += [(r["countryiso3code"], r["indicator"]["id"], int(r["date"]), float(r["value"])) for r in reply[1] or [] if r["value"] is not None]
        page += 1
    return pd.DataFrame(rows, columns=["country", "code", "year", "value"])


def countries(refresh=False):
    """Table of country codes, names, regions and income groups"""
    path = CACHE / "countries.csv"
    columns = ["code", "name", "region", "income_group"]
    table = None if refresh else _read(path, columns)
    if table is None:
        rows = [(c["id"], c["name"], c["region"]["value"].strip(), c["incomeLevel"]["value"]) for c in _json(COUNTRIES_URL)[1] if c["region"]["id"] != "NA"]
        table = pd.DataFrame(rows, columns=columns)
        _save(path, table.to_csv(index=False).encode())
    return table


def risk_figures(refresh=False):
    """Payments on foreign debt (% of exports) and control of corruption, by country and year. Kept apart from the other figures, because no
    forecast needs them"""
    path, columns = CACHE / "risk.csv", ["country", "year", "debt_service", "control_of_corruption"]
    table = None if refresh else _read(path, columns)
    if table is None:
        rows = [_world_bank("all", [code], source, f"{FIRST_YEAR}:{date.today().year}").assign(name=name) for code, source, name in RISK_CODES]
        wide = pd.concat(rows).pivot_table(index=["country", "year"], columns="name", values="value").reindex(columns=columns[2:]).reset_index()
        table = wide[wide.country.isin(countries().code)].round(3)
        _save(path, table.to_csv(index=False).encode())
    return table


@lru_cache(maxsize=512)
def risk_figure(code, name, year, oldest=3):
    """The newest value up to this year, not more than a few years old. NaN if there is none"""
    table = _risk_table()
    if code not in table.index.get_level_values(0):
        return float("nan")
    known = table.loc[code][name].loc[year - oldest:year].dropna()
    return float(known.iloc[-1]) if len(known) else float("nan")


@lru_cache(maxsize=1)
def _risk_table():
    return risk_figures().set_index(["country", "year"]).sort_index()


def find_country(text):
    """Return (code, name) for a country name or three-letter code"""
    table, wanted = countries(), text.strip().lower()
    code = OTHER_NAMES.get(wanted)
    match = table[(table.code == code) | (table.code.str.lower() == wanted) | (table.name.str.lower() == wanted)]
    if len(match) != 1 and wanted:  # "Somalia" for "Somalia, Fed. Rep."
        match = table[table.name.str.lower().str.startswith(wanted + ",")]
    if len(match) != 1:
        close = difflib.get_close_matches(wanted, list(table.name.str.lower()) + list(OTHER_NAMES), n=3, cutoff=0.5)
        raise DataError(f"Unknown country '{text}'." + (f" Did you mean: {', '.join(c.title() for c in close)}?" if close else ""))
    return match.iloc[0].code, match.iloc[0]["name"]


def penn_world_table():
    """Every country and year in the Penn World Table, from 1950"""
    return _penn_world_table(CACHE / "pwt110.dta")


@lru_cache(maxsize=2)
def _penn_world_table(path):
    if not path.exists():
        content = _download(PWT_URL)
        if len(content) != PWT_SIZE:
            raise DataError(f"The Penn World Table download has an unexpected size ({len(content)} bytes)")
        _save(path, content)
    return pd.read_stata(path, columns=["countrycode", "year"] + [v.code for v in VARIABLES if v.source == PWT])


@lru_cache(maxsize=1)
def _oil_price(day):
    """day: today, so that a program that runs for long gets new data"""
    try:
        table = pd.read_csv(StringIO(_download(OIL_URL).decode()))
        if "Year" not in table or table.shape[1] < 4:
            raise ValueError
    except ValueError as error:  # also covers unreadable text
        raise DataError("The oil price file from Our World in Data has changed or is damaged") from error
    return pd.Series(table.iloc[:, 3].to_numpy() / BARRELS_PER_CUBIC_METRE, index=table["Year"])


def country_series(code, refresh=False):
    """Return (values, projections, download date). Tables of year x variable; values holds real data only"""
    path = CACHE / "countries" / f"{code}.csv"
    table = _read(path, ["name", "year", "value", "kind", "downloaded"])
    outdated = table is not None and ("codes" not in table or table.codes.iloc[0] != CODES)
    if refresh or table is None or outdated:
        try:
            fresh = _download_country(code)
            _save(path, fresh.to_csv(index=False).encode())
            table = _read(path, fresh.columns)
        except DataError:
            if refresh or table is None:
                raise  # otherwise carry on with the older saved copy
    observed, projected = (table[table.kind == kind].pivot(index="year", columns="name", values="value") for kind in ("observed", "projected"))
    observed = _without_errors(observed.reindex(columns=[v.name for v in VARIABLES]))
    return observed, projected.reindex(columns=PROJECTED), table.downloaded.iloc[0]


def _without_errors(table):
    """Leave out published values that can't be right, mostly from mixing old and new currencies after a reform"""
    table = table.copy()
    for name, (low, high) in POSSIBLE.items():
        table[name] = table[name].where(table[name].between(low, high))
    # nominal GDP in a different currency unit than the exchange rate. It is then calculated from GDP in US$
    implied = table.gdp_nominal / table.gdp_usd / table.exchange_rate
    table["gdp_nominal"] = table.gdp_nominal.mask((implied < 0.001) | (implied > 1000))
    return table


def _download_country(code):
    jobs = []
    for source, number in WB_SOURCE_ID.items():
        for world in (False, True):
            names = {v.code: v.name for v in VARIABLES if v.source == source and v.world == world}
            codes = list(names)
            jobs += [("WLD" if world else code, codes[i:i + 15], number, names, "observed") for i in range(0, len(codes), 15)]
    jobs.append((code, [BY_NAME[n].code for n in PROJECTED], 40, {BY_NAME[n].code: n for n in PROJECTED}, "projected"))

    def fetch(job):
        place, codes, number, names, kind = job
        rows = _world_bank(place, codes, number)
        return pd.DataFrame({"name": rows.code.map(names), "year": rows.year, "value": rows.value, "kind": kind})

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(fetch, jobs))
    if not any(len(p) for p, job in zip(parts, jobs) if job[0] == code):
        raise DataError(f"No data was found for {code}")
    pwt = penn_world_table()
    pwt = pwt[pwt.countrycode == code].set_index("year")
    for v in VARIABLES:
        series = pwt[v.code] if v.source == PWT else _oil_price(date.today()) if v.source == OWID else None
        if series is not None:
            series = series.dropna()
            parts.append(pd.DataFrame({"name": v.name, "year": series.index.astype(int), "value": series.to_numpy(float), "kind": "observed"}))
    table = pd.concat([p for p in parts if len(p)])
    last_observed = table[(table.kind == "observed") & (table.name == "population")].year.max()
    table = table[(table.year >= FIRST_YEAR) & ((table.kind == "observed") | (table.year > last_observed))]
    return table.assign(downloaded=date.today().isoformat(), codes=CODES)


def world_series():
    """The outside factors that are the same for every country, taken from any country's data"""
    return country_series("USA")[0][[v.name for v in VARIABLES if v.world]]


def _peer_table(*variables):
    """One row per country and year, with a column for each variable"""
    prepare_peers(variables)
    return pd.concat([peers(v).set_index(["country", "year"]).value.rename(v.name) for v in variables], axis=1).dropna()


def typical_ratio(variable, other):
    """The middle country's ratio of one variable to another"""
    table = _peer_table(variable, other)
    return (table[variable.name] / table[other.name]).groupby("country").mean().median()


def price_level_effect():
    """Fit log(comparable GDP / GDP in US$) = a + b * log(GDP per head). Returns (a, b)"""
    t = _peer_table(BY_NAME["gdp_ppp"], BY_NAME["gdp_per_head"], BY_NAME["population"])
    income = np.log(t.gdp_per_head)
    ratio = np.log(t.gdp_ppp * 1e6 / (t.gdp_per_head * t.population))
    data = pd.DataFrame({"x": income, "y": ratio}).groupby("country").mean()
    slope, level = np.polyfit(data.x, data.y, 1)
    return level, slope


def prepare_peers(variables):
    """Download several peer tables at the same time"""
    countries()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(peers, variables))


def all_countries(variable):
    """Every year of one World Bank variable, as a table of year x country"""
    path = CACHE / "history" / f"{variable.name}.csv"
    table = _read(path, ["country", "year", "value"])
    if table is None:
        table = _world_bank("all", [variable.code], WB_SOURCE_ID[variable.source], f"{FIRST_YEAR}:{date.today().year}").drop(columns="code")
        table = table[table.country.isin(countries().code)]
        _save(path, table.to_csv(index=False).encode())
    return table.pivot(index="year", columns="country", values="value")


def peers(variable):
    """Values of one variable for every country in PEER_YEARS, as a table with columns country, year, value"""
    path = CACHE / "peers" / f"{variable.name}.csv"
    table = _read(path, ["country", "year", "value"])
    if table is None:
        if variable.source == PWT:
            table = penn_world_table().rename(columns={"countrycode": "country", variable.code: "value"})[["country", "year", "value"]].dropna()
            first, last = map(int, PEER_YEARS.split(":"))
            table = table[table.year.between(first, last)]
        else:
            table = _world_bank("all", [variable.code], WB_SOURCE_ID[variable.source], PEER_YEARS).drop(columns="code")
            table = table[table.country.isin(countries().code)]
        _save(path, table.to_csv(index=False).encode())
    return table[["country", "year", "value"]].reset_index(drop=True)


def download_all(refresh=False, report=print):
    """Save every country, so that everything works offline. Returns the countries that failed, with the reason"""
    countries(refresh)
    prepare_peers([v for v in VARIABLES if not v.world])
    for name in ("fertility", "life_expectancy", "gdp_per_head"):
        all_countries(BY_NAME[name])
    failed, codes = {}, list(countries().code)
    for i, code in enumerate(codes, start=1):
        try:
            country_series(code, refresh)
        except DataError as error:
            failed[code] = str(error)
        if i % 20 == 0 or i == len(codes):
            report(f"{i} of {len(codes)} countries")
    return failed
