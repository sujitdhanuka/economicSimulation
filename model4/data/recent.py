"""The newest figures: the IMF's estimates for this year, its outlook for the next ones, and quarterly data.

They are kept apart from the measured yearly data. One download covers all countries."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd

from . import sources
from .sources import DataError

IMF = "https://api.imf.org/external/sdmx/2.1/data/"
FIRST_QUARTER, FIRST_OUTLOOK_YEAR = "2010-Q1", 2015
IMF_CODES = {"KOS": "XKX", "WBG": "PSE"}  # codes that differ from the World Bank's

# name -> (IMF code, label, unit)
OUTLOOK = {
    "growth": ("NGDP_RPCH", "Real GDP growth", "% per year"),
    "gdp_usd": ("NGDPD", "Nominal GDP", "US$"),
    "gdp_per_head_usd": ("NGDPDPC", "Nominal GDP per head", "US$"),
    "population": ("LP", "Population", "people"),
    "inflation": ("PCPIPCH", "Consumer price inflation", "% per year"),
    "unemployment": ("LUR", "Unemployment", "% of labour force"),
    "investment": ("NID_NGDP", "Total investment", "% of GDP"),
    "current_account": ("BCA_NGDPD", "Current account balance", "% of GDP"),
    "budget": ("GGXCNL_NGDP", "Budget balance, all levels of government", "% of GDP"),
    "debt": ("GGXWDG_NGDP", "Government debt, all levels of government", "% of GDP"),
    "gdp_nominal": ("NGDP", "Nominal GDP", "local currency"),
    "head_level": ("NGDPRPC", "Real GDP per head", "local currency, constant prices"),
}
HIDDEN = ("gdp_nominal", "head_level")  # only used to continue the yearly series

QUARTERLY = {
    "growth_year": ("Real GDP growth", "% from a year earlier"),
    "growth_quarter": ("Real GDP growth, seasonally adjusted", "% from the quarter before"),
    "inflation": ("Consumer price inflation", "% from a year earlier"),
    "unemployment": ("Unemployment", "% of labour force"),
    "household_consumption": ("Household consumption", "% of GDP"),
    "fixed_investment": ("Fixed investment", "% of GDP"),
    "government_consumption": ("Government consumption", "% of GDP"),
    "exports": ("Exports", "% of GDP"),
    "imports": ("Imports", "% of GDP"),
    "current_account": ("Current account balance", "% of GDP"),
    "lending_rate": ("Bank lending rate", "% per year"),
    "exchange_rate": ("Exchange rate", "local currency per US$"),
}
CHECKS = {"growth_year": ("growth", 2.5, 0.25), "inflation": ("inflation", 2.5, 0.25), "current_account": ("current_account", 10, 0.5)}  # yearly name, points allowed, share allowed
SPENDING = {"P3_PS": "household_consumption", "P51G": "fixed_investment", "P3_S13": "government_consumption", "P6": "exports", "P7": "imports"}
SIMPLE = {"inflation": "IMF.STA,CPI/.CPI._T.YOY_PCH_PA_PT.Q", "unemployment": "IMF.STA,LS/.U.PT.Q", "lending_rate": "IMF.STA,MFS_IR/.MFS162_RT_PT_A_PT.Q",
          "exchange_rate": "IMF.STA,ER/.XDC_USD.PA_RT.Q"}


STOCKS = ("reserves", "external_debt", "public_external_debt", "net_primary_income")  # US$


def _imf(path):
    """One IMF table for all countries"""
    content = sources._download(IMF + path, headers={"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}, timeout=120)
    try:
        table = pd.read_csv(BytesIO(content), keep_default_na=False, na_values=[""], low_memory=False)
        table = table[table.OBS_VALUE.notna()].assign(value=lambda t: pd.to_numeric(t.OBS_VALUE), country=lambda t: t.COUNTRY.replace(IMF_CODES))
        return table[table.country.isin(sources.countries().code)]
    except (ValueError, KeyError, AttributeError) as error:
        raise DataError("The IMF did not send usable data. It may be down for a moment, so try again later") from error


def _actual_until(text):
    """The last measured year in the IMF's notes, such as '2025' or 'FY2024/25'. The first year counts, to be on the safe side"""
    found = re.search(r"\d{4}", str(text))
    return int(found.group()) if found else 0


def _download_outlook():
    names = {code: name for name, (code, _, _) in OUTLOOK.items()}
    last = date.today().year + 5
    values = _imf(f"IMF.RES,WEO/.{'+'.join(names)}.A?startPeriod={FIRST_OUTLOOK_YEAR}&endPeriod={last}&detail=dataonly")
    notes = _imf(f"IMF.RES,WEO/.NGDP_RPCH.A?startPeriod={last - 5}&endPeriod={last - 5}")
    actual = notes.drop_duplicates("country").set_index("country").LATEST_ACTUAL_ANNUAL_DATA.map(_actual_until)
    table = pd.DataFrame({"country": values.country, "name": values.INDICATOR.map(names), "year": values.TIME_PERIOD.astype(int), "value": values.value})
    table["actual_until"] = table.country.map(actual).fillna(0).astype(int)
    return table, str(notes.PUBLICATION_DATE.dropna().max())[:10]


def quarterly_results(accounts, account_balance, exchange_rate):
    """Growth and shares of GDP from the IMF's quarterly amounts. Rows of (country, name, quarter, value)"""
    a = accounts.assign(quarter=pd.PeriodIndex(accounts.TIME_PERIOD.str.replace("-", ""), freq="Q"))
    wide = a.pivot_table(index=["country", "quarter"], columns=["INDICATOR", "PRICE_TYPE", "S_ADJUSTMENT"], values="value")

    def of(*key):
        return wide[key] if key in wide else pd.Series(np.nan, wide.index)

    def change(series, back):
        table = series.unstack("country")
        table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="Q"))  # so that a gap is not skipped
        return (100 * (table / table.shift(back) - 1)).stack().rename_axis(["quarter", "country"]).swaplevel()

    raw, adjusted = change(of("B1GQ", "Q", "NSA"), 4), change(of("B1GQ", "Q", "SA"), 4)
    done = {"growth_year": raw.combine_first(adjusted), "growth_quarter": change(of("B1GQ", "Q", "SA"), 1)}
    for code, name in SPENDING.items():
        smooth, plain = (100 * of(code, "V", kind) / of("B1GQ", "V", kind) for kind in ("SA", "NSA"))
        # one kind per country, because switching between them would look like a sudden change
        use = smooth.groupby("country").transform("count") >= 0.8 * plain.groupby("country").transform("count")
        done[name] = smooth.where(use, plain)
    index = lambda t: pd.MultiIndex.from_arrays([t.country, pd.PeriodIndex(t.TIME_PERIOD.str.replace("-", ""), freq="Q")], names=["country", "quarter"])
    dollars = of("B1GQ", "V", "NSA") / pd.Series(exchange_rate.value.to_numpy(), index(exchange_rate)).reindex(wide.index)
    done["current_account"] = 100 * pd.Series(account_balance.value.to_numpy(), index(account_balance)).reindex(wide.index) / dollars
    rows = pd.concat({name: s.dropna() for name, s in done.items()}, names=["name"]).rename("value").reset_index()
    return rows.assign(quarter=rows.quarter.astype(str))[["country", "name", "quarter", "value"]]


def without_breaks(quarters, outlook):
    """Leave out quarterly values that can't be right, because they contradict the IMF's own yearly figures.

    Most come from a new base year or currency. China's GDP level jumped in 2026, which looks like 9% growth instead of 4.5%.
    A year's average may lie between the yearly figures of the years around it, because some countries use fiscal years"""
    q = quarters.assign(year=quarters.quarter.str[:4].astype(int))
    drop = pd.Series(False, q.index)
    for name, (yearly, limit, share) in CHECKS.items():
        real = outlook[outlook["name"] == yearly]
        real = real.pivot(index="year", columns="country", values="value")
        near = [real.shift(k) for k in (-1, 0, 1)]
        low, high = (pd.concat(near).groupby(level=0).agg(how).stack().rename(how) for how in ("min", "max"))
        part = q[q["name"] == name]
        mean = part.groupby(["year", "country"]).value.mean()
        t = pd.concat([mean, low.rename_axis(["year", "country"]), high.rename_axis(["year", "country"])], axis=1).dropna()
        gap = np.maximum(np.maximum(t["min"] - t.value, t.value - t["max"]), 0)
        bad = t.index[gap > limit + share * np.maximum(t["min"].abs(), t["max"].abs())]
        same = q["name"].isin([name, "growth_quarter"] if name == "growth_year" else [name])
        drop |= same & pd.MultiIndex.from_frame(q[["year", "country"]]).isin(bad)
    drop |= (q["name"] == "growth_quarter") & (q.value.abs() > 30)
    return quarters[~drop]


def _download_quarters():
    since = f"?startPeriod={FIRST_QUARTER}&detail=dataonly"
    paths = {"accounts": f"IMF.STA,QNEA/.B1GQ+{'+'.join(SPENDING)}.V+Q.NSA+SA.XDC.Q", "balance": "IMF.STA,BOP/.NETCD_T.CAB.USD.Q", **SIMPLE}
    with ThreadPoolExecutor(3) as pool:
        got = dict(zip(paths, pool.map(lambda path: _imf(path + since), paths.values())))
    parts = [quarterly_results(got["accounts"], got["balance"], got["exchange_rate"])]
    parts += [pd.DataFrame({"country": got[n].country, "name": n, "quarter": got[n].TIME_PERIOD.str.replace("-", ""), "value": got[n].value}) for n in SIMPLE]
    table = pd.concat(parts, ignore_index=True)
    return table[np.isfinite(table.value)].sort_values(["country", "name", "quarter"])


def download():
    """Get the newest figures for all countries. The saved copy is only replaced once everything has arrived"""
    outlook, published = _download_outlook()
    quarters = without_breaks(_download_quarters(), outlook)
    folder = sources.CACHE / "recent"
    for name, table in (("outlook", outlook), ("quarters", quarters)):
        sources._save(folder / f"{name}.csv", table.to_csv(index=False, float_format="%.6g" if name == "quarters" else "%.10g").encode())
    sources._save(folder / "dates.json", json.dumps(dict(downloaded=date.today().isoformat(), published=published)).encode())
    _load.cache_clear()


@lru_cache(maxsize=2)
def _load(folder):
    def read():
        outlook = sources._read(folder / "outlook.csv", ["country", "name", "year", "value", "actual_until"])
        quarters = sources._read(folder / "quarters.csv", ["country", "name", "quarter", "value"])
        try:
            dates = json.loads((folder / "dates.json").read_text())
        except (OSError, ValueError):
            dates = None
        return None if outlook is None or quarters is None or not dates else (outlook, quarters, dates)
    found = read()
    if found is None:
        download()
        found = read()
    return found


def dates():
    """When the figures were downloaded, and when the IMF published its outlook"""
    return _load(sources.CACHE / "recent")[2]


def outlook(code):
    """The IMF's yearly figures of one country: a table of year x name, and the last year that was measured"""
    table = _load(sources.CACHE / "recent")[0]
    table = table[table.country == code]
    wide = table.pivot(index="year", columns="name", values="value").reindex(columns=list(OUTLOOK))
    return wide, int(table.actual_until.max()) if len(table) else 0


def quarters(code):
    """Quarterly figures of one country: a table of quarter x name, without gaps between the quarters"""
    table = _load(sources.CACHE / "recent")[1]
    wide = table[table.country == code].pivot(index="quarter", columns="name", values="value").reindex(columns=list(QUARTERLY))
    if not len(wide):
        return wide
    return wide.reindex([str(q) for q in pd.period_range(wide.index.min(), wide.index.max(), freq="Q")])


def continued(data, until):
    """The IMF's figures as continuations of a country's measured series: year x name. Starts in the last measured year.

    Amounts continue from the measured value with the IMF's growth, because the two sources use different base years"""
    table, _ = outlook(data.code) if data.code else (pd.DataFrame(columns=list(OUTLOOK), dtype=float), 0)
    start, years = data.last_data_year, range(data.last_data_year, until + 1)
    table = table.reindex(years).astype(float)
    now = data.values.loc[start]
    out = pd.DataFrame(index=years, dtype=float)
    out["gdp_real"] = now.gdp_real * (1 + table.growth / 100).where(table.index > start, 1).cumprod(skipna=False)
    for name, source in (("gdp_per_head", "head_level"), ("population", "population"), ("gdp_nominal", "gdp_nominal"), ("gdp_usd", "gdp_usd")):
        out[name] = now[name] * table[source] / table[source][start]
    rate = table.gdp_nominal / table.gdp_usd
    out["exchange_rate"] = now.exchange_rate * rate / rate[start]
    for name in ("inflation", "current_account"):
        out[name] = table[name].where(table.index > start, now[name])
    return out


def this_year():
    return date.fromisoformat(dates()["published"]).year


def estimates(data):
    """The IMF's estimates for the years after the last measured one, up to this year, in the form of own values"""
    year = this_year()
    table = continued(data, max(year, data.last_data_year)).loc[data.last_data_year + 1:]
    if not len(table) or table[["gdp_real", "population"]].isna().any().any():
        raise DataError(f"The IMF has no {year} estimates for {data.name}" if data.last_data_year < year else f"{data.name} already has measured data for {data.last_data_year}")
    for name in STOCKS:  # not in the IMF's outlook, so they keep their ratio to GDP
        table[name] = data.values[name][data.last_data_year] * table.gdp_usd / data.values.gdp_usd[data.last_data_year]
    note = f"IMF estimate, {dates()['published']}"
    return pd.DataFrame([(y, n, x, note) for y, row in table.iterrows() for n, x in row.items() if np.isfinite(x)], columns=["year", "variable", "value", "note"])
