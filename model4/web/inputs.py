"""The starting values people can change on the page, and how a change is passed on to the numbers linked to it."""
import math

import pandas as pd

from ..data import BY_NAME, DataError, VARIABLES
from ..data.country import SHARES

MAIN = ["population", "gdp_per_head", "capital_stock", "employment", "human_capital", "fertility", "life_expectancy", "fixed_investment", "government_consumption",
        "exports", "imports", "agriculture", "government_debt", "private_credit", "inflation"]
ADVANCED = ["productivity_vs_us", "labour_share", "depreciation", "share_under_15", "share_working_age", "share_over_64", "birth_rate", "net_migration",
            "industry", "services", "agriculture_jobs", "industry_jobs", "services_jobs", "government_balance",
            "broad_money", "lending_rate", "current_account", "fdi", "remittances", "reserves", "external_debt", "public_external_debt", "net_primary_income",
            "resource_rents"]
EDITABLE = MAIN + ADVANCED
# shown in friendlier units: name -> (divide by, unit)
UNITS = {"population": (1e6, "million"), "capital_stock": (1e3, "billion 2021 US$"), "net_migration": (1e3, "thousand people per year"),
         "reserves": (1e9, "billion US$"), "external_debt": (1e9, "billion US$"), "public_external_debt": (1e9, "billion US$"),
         "net_primary_income": (1e9, "billion US$"), "gdp_ppp": (1e3, "billion 2021 US$"), "gdp_usd": (1e9, "billion US$"),
         "gdp_nominal": (1e9, "billion, local currency"), "gdp_real": (1e9, "billion, constant local currency")}
LEVELS = ["gdp_real", "gdp_ppp", "gdp_nominal", "gdp_usd"]
SIZE = LEVELS + ["capital_stock", "employment", "net_migration", "reserves", "external_debt", "public_external_debt", "net_primary_income"]
WHOLE_PAST = {"population", "gdp_per_head", "capital_stock", "employment", "human_capital", *LEVELS}  # the past is scaled too, so that past growth stays the same


def describe(data, year):
    """Every variable for one year, ready to show"""
    table, rows = data.starting_point(year), []
    for v in VARIABLES:
        divide, unit = UNITS.get(v.name, (1, v.unit))
        value, r = table.value[v.name], table.loc[v.name]
        rows.append(dict(name=v.name, label=v.label, unit=unit, block=v.block, value=None if pd.isna(value) else float(value) / divide, quality=r.quality, note=r.note,
                         group="main" if v.name in MAIN else "advanced" if v.name in ADVANCED else "info"))
    order = {name: i for i, name in enumerate(MAIN)}
    return sorted(rows, key=lambda r: order.get(r["name"], len(order)))  # the rest keeps its order


def to_overrides(data, year, edits):
    """Turn the values typed on the page into a table for load_country. None without changes"""
    if not edits:
        return None
    old, new, problems = data.values.loc[year], {}, []
    for name, value in edits.items():
        if name not in EDITABLE:
            raise DataError(f"'{name}' can't be changed")
        v = BY_NAME[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            problems.append(f"{v.label} must be a number")
            continue
        value = float(value) * UNITS.get(name, (1,))[0]
        above_zero = v.scale == "log" or name in ("labour_share", "life_expectancy")
        if (v.low is not None and value < v.low) or (v.high is not None and value > v.high) or (above_zero and value <= 0):
            problems.append(f"{v.label} can't be {edits[name]:g}")
        new[name] = value
    if problems:
        raise DataError(". ".join(problems))

    def ratio(name):
        return new[name] / old[name] if name in new and old[name] > 0 else 1.0

    def link(name, value):
        if name not in new and pd.notna(value):
            new[name] = float(value)

    # a different population: a larger or smaller country that is otherwise the same
    size, income = ratio("population"), ratio("gdp_per_head")
    capital = new.get("capital_stock", old.capital_stock * size) / (old.capital_stock * size)
    workers = new.get("employment", old.employment * size) / (old.employment * size)
    for name in SIZE:
        factor = size * (income if name in LEVELS else 1)
        if factor != 1:
            link(name, old[name] * factor)
    # productivity is what capital, workers and skills don't explain
    share = min(max(1 - new.get("labour_share", old.labour_share), 0.2), 0.6)
    productivity = income / (capital ** share * (workers * ratio("human_capital")) ** (1 - share))
    if abs(productivity - 1) > 1e-9:
        link("productivity_vs_us", old.productivity_vs_us * productivity)
    if "fertility" in new:
        link("birth_rate", old.birth_rate * ratio("fertility"))
    # the other shares of the same total make room
    for names in SHARES:
        changed, rest = [n for n in names if n in new], [n for n in names if n not in new]
        if changed:
            total = sum(old[n] for n in names)
            left, before = total - sum(new[n] for n in changed), sum(old[n] for n in rest)
            if left < -0.5 or (not rest and abs(left) > 2):
                raise DataError(f"{', '.join(BY_NAME[n].label for n in names)} must add up to about {total:.0f}%")
            for n in rest:
                new[n] = max(left, 0) * (old[n] / before if before > 0 else 1 / len(rest))
    # spending has to add up to GDP, so household consumption takes the difference
    change = {n: new[n] - old[n] if n in new else 0.0 for n in ("fixed_investment", "government_consumption", "exports", "imports")}
    if any(change.values()):
        consumption = old.household_consumption - change["fixed_investment"] - change["government_consumption"] - change["exports"] + change["imports"]
        if consumption < 5:
            raise DataError(f"This leaves {consumption:.0f}% of GDP for household consumption. Lower investment, government consumption or exports, or raise imports")
        new["household_consumption"] = consumption
        new["gross_investment"] = old.gross_investment + change["fixed_investment"]
        link("current_account", old.current_account + change["exports"] - change["imports"])

    rows = []
    for name, value in new.items():
        # migration is averaged over recent years, so it is scaled like the population unless it was typed in
        if (name in WHOLE_PAST or (name == "net_migration" and name not in edits)) and pd.notna(old[name]) and old[name] != 0:
            rows += [(y, name, x * value / old[name]) for y, x in data.values[name].loc[:year].dropna().items()]
        else:
            rows.append((year, name, value))
    return pd.DataFrame(rows, columns=["year", "variable", "value"])
