"""Builds a complete data set for one country, recording where every value came from."""
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from . import sources
from .sources import DataError
from .variables import BY_NAME, PROJECTED, VARIABLES

# Quality labels, best first
USER, OBSERVED, CALCULATED, INTERPOLATED, PROJECTION, ESTIMATED, ASSUMED, MISSING = (
    "user", "observed", "calculated", "interpolated", "projected", "estimated", "assumed", "missing")
NEAREST_YEARS = 5
SHARES = [  # shares of one total. Sectors add up to a little under 100%, because taxes on products are separate
    ["agriculture", "industry", "services"],
    ["share_under_15", "share_working_age", "share_over_64"],
    ["agriculture_jobs", "industry_jobs", "services_jobs"],
]


def _to_scale(variable, x):
    if variable.scale == "log":
        return np.log(np.maximum(x, 1e-9))
    if variable.scale == "logit":
        share = np.clip(np.asarray(x, float) / 100, 0.001, 0.999)
        return np.log(share / (1 - share))
    return x


def _from_scale(variable, y):
    if variable.scale == "log":
        y = np.exp(y)
    elif variable.scale == "logit":
        y = 100 / (1 + np.exp(-y))
    return float(np.clip(y, -np.inf if variable.low is None else variable.low, np.inf if variable.high is None else variable.high))


def income_effect(variable):
    """Fit variable = a + b * log(GDP per head) across countries. Returns (a, b)"""
    return _income_effect(variable, sources.CACHE)


@lru_cache(maxsize=None)
def _income_effect(variable, cache):  # cache: the folder in use, so that changing it starts afresh
    data = sources.peers(variable).merge(sources.peers(BY_NAME["gdp_per_head"]), on=["country", "year"], suffixes=("", "_gdp"))
    # one average per country, so that countries with more data don't count more
    data = pd.DataFrame({"country": data.country, "x": np.log(data.value_gdp), "y": _to_scale(variable, data.value)}).groupby("country").mean()
    b, a = np.polyfit(data.x, data.y, 1)
    return a, b


class CountryData:
    """values, quality and notes are tables of year x variable. Every value has a quality label and a note"""

    def __init__(self, name, code, observed, projected=None, overrides=None, downloaded=None, until=None):
        self.name, self.code, self.downloaded = name, code, downloaded
        overrides = _check_overrides(overrides)
        years = [y for t in (observed, projected) if t is not None for y in t.index] + list(overrides.year)
        if not years:
            raise DataError("There is no data to load")
        index = pd.RangeIndex(min(years), max(years) + 1, name="year")
        names = [v.name for v in VARIABLES]
        self.values = observed.reindex(index=index, columns=names).astype(float)
        self.quality = self.values.notna().replace({True: OBSERVED, False: MISSING}).astype(object)
        self.notes = pd.DataFrame("", index=index, columns=names)
        for v in VARIABLES:
            self.notes.loc[self.values[v.name].notna(), v.name] = v.source
        for row in overrides.itertuples():
            self._set(row.variable, [(row.year, row.value, row.note or "entered by you")], USER)
        self.until = until
        self._require("gdp_real")
        self._require("population")
        real = self.values["gdp_real"].dropna()
        self.last_data_year = int(real.index.max())
        self._calculate()
        self._fill_gaps(projected)

    def _set(self, name, rows, quality):
        """Fill in values for one variable. rows: a list of (year, value, note)"""
        if rows:
            years, values, notes = zip(*rows)
            years = list(years)
            self.values.loc[years, name] = [float(x) for x in values]
            self.quality.loc[years, name] = quality
            self.notes.loc[years, name] = list(notes)

    def _require(self, name):
        v = BY_NAME[name]
        if self.values[name].notna().sum() == 0:
            when = "" if self.until is None else f" for {self.until} or earlier"
            raise DataError(f"{self.name}: {v.label} ({name}) is needed, but no source has it{when}. " + ("Choose a later year, or add it with your own data." if when else "Add it with your own data."))

    def _calculate(self):
        """Fill gaps that follow exactly from other data"""
        v = self.values
        rules = [
            ("gdp_nominal", v.gdp_usd * v.exchange_rate, "nominal GDP in US$ x exchange rate"),
            ("gdp_usd", v.gdp_nominal / v.exchange_rate, "nominal GDP / exchange rate"),
            ("share_working_age", 100 - v.share_under_15 - v.share_over_64, "100% minus the other age groups"),
            ("services", 100 - v.agriculture - v.industry, "100% minus the other sectors, so it includes taxes on products"),
        ]
        for name, series, note in rules:
            found = series[series.notna() & v[name].isna()]
            self._set(name, [(year, x, note) for year, x in found.items()], CALCULATED)

    def _fill_gaps(self, projected):
        if projected is not None:
            projected = projected.copy()
            projected["share_working_age"] = 100 - projected.share_under_15 - projected.share_over_64
            for name in PROJECTED:
                known = self.values[name]
                self._set(name, [(year, x, "World Bank population projections") for year, x in projected[name].dropna().items() if pd.isna(known[year])], PROJECTION)
        for v in VARIABLES:
            self._interpolate(v)
        # GDP and GDP per head first, because other estimates use them
        self._extend_by_ratio(BY_NAME["gdp_real"])
        self._fill_gdp_per_head()
        for v in VARIABLES:
            if v.fill == "ratio" and self.values[v.name].notna().any():
                self._extend_by_ratio(v)
            elif v.fill == "ratio":
                self._assume_ratio(v)
        needed = [v for v in VARIABLES if v.fill == "income" and len(self._gaps(v.name))]
        if needed:
            sources.prepare_peers(needed + [BY_NAME["gdp_per_head"]])
        for v in VARIABLES:
            if v.fill == "income":
                self._extend_by_income(v)
            elif v.fill == "nearest":
                self._extend_from_nearest(v)
        for names in SHARES:
            guessed = self.quality[names].isin([ESTIMATED, ASSUMED]).all(axis=1)
            measured = self.values.loc[self.quality[names].isin([OBSERVED, USER]).all(axis=1), names].sum(axis=1)
            total = min(measured.median(), 100) if len(measured) else 95 if "agriculture" in names else 100
            self.values.loc[guessed, names] = self.values.loc[guessed, names].mul(total / self.values.loc[guessed, names].sum(axis=1), axis=0)

    def _known(self, name):
        """Values that estimates can start from. Projections are left out"""
        series, quality = self.values[name], self.quality[name]
        return series[series.notna() & ~quality.isin([PROJECTION, ESTIMATED, ASSUMED])]

    def _gaps(self, name):
        """Years to estimate: from the first year up to the last year with GDP data"""
        series = self.values.loc[:self.last_data_year, name]
        return series.index[series.isna()]

    def _interpolate(self, v):
        known, rows, series = self._known(v.name), [], self.values[v.name]
        for y0, y1 in zip(known.index[:-1], known.index[1:]):
            if y1 - y0 > 1:
                a, b = _to_scale(v, known[y0]), _to_scale(v, known[y1])
                rows += [(year, _from_scale(v, a + (b - a) * (year - y0) / (y1 - y0)), f"between {y0} and {y1}") for year in range(y0 + 1, y1) if pd.isna(series[year])]
        self._set(v.name, rows, INTERPOLATED)

    def _extend_by_ratio(self, v):
        other, known = self.values[v.ratio_to], self._known(v.name)
        base = known.index[other.reindex(known.index).notna()]
        rows = []
        for year in self._gaps(v.name) if len(base) else []:
            if pd.notna(other[year]):
                near = min(base, key=lambda y: abs(y - year))
                rows.append((year, known[near] / other[near] * other[year], f"{v.name}/{v.ratio_to} ratio of {near}"))
        self._set(v.name, rows, ESTIMATED)

    def _assume_ratio(self, v):
        """No data at all for this country: use the ratio that is typical across countries"""
        other, note = self.values[v.ratio_to], f"typical {v.name}/{v.ratio_to} ratio across countries"
        if v.name == "gdp_ppp":  # local prices can't be compared across countries, so go through US$ and income
            other, note = self.values.gdp_per_head * self.values.population / 1e6, "GDP per head in US$, adjusted for typical price levels"
            level, slope = sources.price_level_effect()
            ratio = np.exp(level + slope * np.log(self.values.gdp_per_head))
        else:
            ratio = pd.Series(sources.typical_ratio(v, BY_NAME[v.ratio_to]), index=self.values.index)
        self._set(v.name, [(year, ratio[year] * other[year], note) for year in self._gaps(v.name) if pd.notna(other[year])], ASSUMED)

    def _fill_gdp_per_head(self):
        known, volume = self._known("gdp_per_head"), self.values.gdp_real / self.values.population
        base = known.index[volume.reindex(known.index).notna()]
        rows = []
        for year in self._gaps("gdp_per_head") if len(base) else []:
            if pd.notna(volume[year]):
                near = min(base, key=lambda y: abs(y - year))
                rows.append((year, known[near] / volume[near] * volume[year], f"growth in real GDP and population since {near}"))
        self._set("gdp_per_head", rows, CALCULATED)

    def _extend_by_income(self, v):
        gaps = self._gaps(v.name)
        if not len(gaps):
            return
        known, income = self._known(v.name), np.log(self.values.gdp_per_head)
        base = known.index[income.reindex(known.index).notna()]
        if len(base) and income[gaps].notna().any():
            _, slope = income_effect(v)
        elif not len(known):
            level, slope = income_effect(v)
        estimated, assumed, unknown = [], [], []
        for year in gaps:
            if len(base) and pd.notna(income[year]):
                near = min(base, key=lambda y: abs(y - year))
                estimated.append((year, _from_scale(v, _to_scale(v, known[near]) + slope * (income[year] - income[near])), f"{near} value, adjusted for the change in income per head"))
            elif len(known):
                near = min(known.index, key=lambda y: abs(y - year))
                estimated.append((year, known[near], f"{near} value"))
            elif pd.notna(income[year]):
                assumed.append((year, _from_scale(v, level + slope * income[year]), "typical of countries with similar income"))
            else:
                unknown.append(year)
        self._set(v.name, estimated, ESTIMATED)
        self._set(v.name, assumed, ASSUMED)
        self._assume_typical(v, unknown)

    def _extend_from_nearest(self, v):
        gaps, known = self._gaps(v.name), self._known(v.name)
        if not len(known):
            self._assume_typical(v, gaps)
            return
        rows = []
        for year in gaps:
            near = sorted(known.index, key=lambda y: abs(y - year))[:NEAREST_YEARS]
            rows.append((year, np.median(known[near]), f"typical value of the nearest data, {min(near)}-{max(near)}"))
        self._set(v.name, rows, ESTIMATED)

    def _assume_typical(self, v, years):
        if len(years) and not v.world and v.name != "net_migration":  # migration depends on the size of the country
            typical = sources.peers(v).groupby("country").value.mean().median()
            self._set(v.name, [(year, typical, "middle value across all countries") for year in years], ASSUMED)

    def usual_level(self, name, year, years=5, middle="mean"):
        """Average of the recent years. A value that the user entered for this year alone is used as it is"""
        quality = self.quality[name]
        if quality.get(year) == USER and quality.get(year - 1) != USER:
            return float(self.values.at[year, name])
        return float(getattr(self.values.loc[year - years + 1:year, name].dropna(), middle)())

    def starting_point(self, year):
        """Every variable for one year, with its unit, quality and note"""
        real = self.values.gdp_real.dropna()
        if year not in real.index or pd.isna(self.values.population.get(year)):
            raise DataError(f"{self.name} has no GDP or population data for {year}. Choose a year from {real.index.min()} to {self.last_data_year}, or add your own data.")
        rows = [(v.block, v.name, v.label, self.values.at[year, v.name], v.unit, self.quality.at[year, v.name], self.notes.at[year, v.name]) for v in VARIABLES]
        return pd.DataFrame(rows, columns=["block", "variable", "label", "value", "unit", "quality", "note"]).set_index("variable")

    def warnings(self, year):
        """Things about this year's data that the user should know"""
        row, found = self.values.loc[year], []
        demand = row.household_consumption + row.government_consumption + row.gross_investment + row.exports - row.imports
        checks = [("Spending parts of GDP", demand, 3), ("Age groups", row.share_under_15 + row.share_working_age + row.share_over_64, 0.5),
                  ("Job shares", row.agriculture_jobs + row.industry_jobs + row.services_jobs, 1),
                  ("Sector shares (the rest is taxes on products)", row.agriculture + row.industry + row.services, 12)]
        for label, total, allowed in checks:
            if pd.notna(total) and abs(total - 100) > allowed:
                found.append(f"{label} add up to {total:.1f}%, not 100%")
        if row.capital_stock < 0.5 * row.gdp_ppp:
            found.append(f"The published capital stock is only {100 * row.capital_stock / row.gdp_ppp:.0f}% of GDP, which is unusually low. A simulation from this year will grow too fast at first")
        missing = [n for n in self.values.columns if self.quality.at[year, n] == MISSING]
        if missing:
            found.append("No value available for: " + ", ".join(missing))
        return found

    def to_csv(self, path):
        """Save all values with their quality labels and notes"""
        tables = [t.rename_axis(columns="variable").stack().rename(n) for n, t in (("value", self.values), ("quality", self.quality), ("note", self.notes))]
        pd.concat(tables, axis=1).dropna(subset=["value"]).to_csv(path)


def _check_overrides(table):
    """Check user data. Reports every problem at once"""
    columns = ["year", "variable", "value", "note"]
    if table is None:
        return pd.DataFrame(columns=columns)
    table = table.rename(columns=lambda c: str(c).strip().lower())
    absent = [c for c in columns[:3] if c not in table]
    if absent:
        raise DataError(f"Your data needs the columns year, variable and value. Missing: {', '.join(absent)}")
    table = table.assign(note=table["note"].fillna("") if "note" in table else "")[columns]
    problems, clean, seen = [], [], set()
    for number, row in enumerate(table.itertuples(index=False), start=1):
        name = str(row.variable).strip()
        try:
            year, value = float(row.year), float(row.value)
        except (TypeError, ValueError):
            problems.append(f"row {number}: year and value must be numbers")
            continue
        v = BY_NAME.get(name)
        if v is None:
            problems.append(f"row {number}: unknown variable '{name}'")
        elif not (year.is_integer() and 1900 <= year <= sources.LAST_PROJECTED_YEAR):
            problems.append(f"row {number}: year {row.year} is not valid")
        elif not math.isfinite(value) or (v.low is not None and value < v.low) or (v.high is not None and value > v.high) or (v.required and value <= 0):
            problems.append(f"row {number}: {name} can't be {row.value}")
        elif (year, name) in seen:
            problems.append(f"row {number}: {name} for {int(year)} is given twice")
        else:
            seen.add((year, name))
            clean.append((int(year), name, value, str(row.note)))
    if problems:
        raise DataError("Problems in your data:\n  " + "\n  ".join(problems))
    return pd.DataFrame(clean, columns=columns)


def read_overrides(path):
    try:
        return pd.read_csv(path)
    except (OSError, ValueError) as error:
        raise DataError(f"Could not read {path}: {error}") from error


def load_country(country=None, overrides=None, refresh=False, name="Custom country", until=None):
    """Load a country by name or code. overrides (a table or CSV path) replaces or adds values.

    until leaves out all data after that year, to test what could have been known at the time.
    Without a country, everything comes from overrides, which must include gdp_real and population.
    """
    if overrides is not None and not isinstance(overrides, pd.DataFrame):
        overrides = read_overrides(overrides)
    if until is not None and overrides is not None:
        overrides = _check_overrides(overrides)
        overrides = overrides[overrides.year <= until]
    if country is None:
        return CountryData(name, None, sources.world_series().loc[:until], overrides=overrides, until=until)
    code, name = sources.find_country(country)
    observed, projected, downloaded = sources.country_series(code, refresh)
    if until is not None:
        observed, projected = observed.loc[:until], None
    return CountryData(name, code, observed, projected, overrides, downloaded, until)
