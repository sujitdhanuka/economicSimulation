"""The core growth engine: output comes from capital, workers, skills and productivity, one year at a time.

    output       = productivity * capital^a * (skills * workers)^(1 - a)
    next capital = capital * (1 - depreciation) + efficiency * investment share * output
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import DataError
from .demography import fit_demography
from .economy import JOBS, SECTORS, Economy
from .events import DEFAULT_INVESTMENT, INFRASTRUCTURE, PUBLIC_INVESTMENT, Plan, output_effect
from .policy import DEFAULT, demand, policy_rate, response
from .population import Population
from .productivity import fit_rule, schooling_from_skills, skills_index, world_schooling_pace

TREND_FADE = 0.9  # part of a country's own productivity trend that is left a year later
MOST_JOBS = 0.9  # highest share of working-age people with a job
MOST_MOMENTUM = 0.06  # largest gap between recent and simulated growth that is carried over
HISTORY = 10  # years before the start used to measure recent trends


@dataclass(frozen=True)
class Settings:
    # The first was chosen on 17 countries, not including India, and checked on others (see README)
    productivity_weight: float = 0.25  # how far to trust the productivity rule: 0 = no growth, 1 = fully
    own_schooling_weight: float = 0.5  # a country's own recent schooling trend, compared with the typical country's
    own_trend_weight: float = 0.0  # how far a country's own recent productivity trend continues at first
    schooling_boost: float = 1.0  # multiplies the pace at which schooling rises
    job_growth: float = 0.0  # yearly growth of the share of working-age people who have a job, slowing as it nears the maximum
    investment_speed: float = 0.074  # yearly move of investment towards the typical country's share of GDP
    government_speed: float = 0.016  # the same for government consumption
    budget_speed: float = 0.038  # the same for the budget balance
    trade_growth: float = 0.01  # yearly growth of exports and imports as a share of GDP
    inflation_speed: float = 0.1  # yearly move of inflation towards its long-run level
    long_run_inflation: float = 4.0  # % a year
    finance_growth: float = 0.0025  # yearly growth of credit and money relative to GDP, on top of the effect of income
    migration_fade: float = 0.9  # share of the migration rate that carries over to the next year
    shares_move: bool = True  # investment, government and trade shares of GDP change over time
    interest_affects_investment: bool = False  # government debt raises interest rates, which lowers investment
    sectors: bool = True  # output and jobs move from agriculture to industry and services as income rises
    sector_gain: float = 0.0  # how far moving workers to more productive sectors adds to growth, on top of the productivity rule
    world_effect: float = 0.5  # points of output lost when world growth is a point below normal
    oil_effect: float = 0.3  # how strongly exporters of oil and other resources gain when the oil price rises
    gap_fade: float = 0.6  # part of a boom or slump that is left a year later
    momentum: float = 0.0  # how far growth starts from the country's own recent rate instead of the model's. Used for forecasts
    momentum_fade: float = 0.8  # part of that push that is left a year later
    # Changes for what-if scenarios. The changes in % of GDP are phased in over PHASE_IN years
    extra_productivity: float = 0.0  # points of productivity growth per year
    investment_change: float = 0.0  # points of GDP
    government_change: float = 0.0  # government consumption, points of GDP
    budget_change: float = 0.0  # budget balance, points of GDP. Negative = a larger deficit
    # Short-term policy, from the first year on. See policy.py
    extra_spending: float = 0.0  # government spending paid for by borrowing, points of GDP. It stays
    extra_trade: float = 0.0  # growth of exports and imports relative to GDP, on top of trade_growth. 0.01 = 1% a year
    rate_change: float = 0.0  # policy interest rate, points. It returns to normal over a few years
    events: tuple = ()  # (name, size) of each event, see events.py
    timing: tuple = ()  # (name, first year, last year) of the changes above, by their name in a scenario. Without it, a change lasts from the first year on
    strength: tuple = ()  # (name, how much larger the effect of a policy is than usual). Used to draw effect sizes at random


def _recent_growth(v, start):
    """Average log growth of real GDP: the mean of the last 5 and the last 10 years. None without enough data"""
    logs, rates = np.log(v.gdp_real.dropna()), []
    for years in (5, 10):
        part = logs.loc[start - years:start]
        if len(part) < years - 1:
            return None
        rates.append((part.iloc[-1] - part.iloc[0]) / (part.index[-1] - part.index[0]))
    return float(np.mean(rates))


def _investment_efficiency(v, year):
    """Capital actually gained per unit of investment spending in recent years. Covers relative prices and waste"""
    past = v.loc[max(year - HISTORY, v.index.min()):year, ["capital_stock", "depreciation", "fixed_investment", "gdp_ppp"]].dropna()
    now = past.iloc[:-1]
    gained = past.capital_stock.shift(-1).iloc[:-1] - now.capital_stock * (1 - now.depreciation)
    spent = now.fixed_investment / 100 * now.gdp_ppp
    if len(now) < 3 or spent.sum() <= 0:
        return 1.0
    return float(np.clip(gained.sum() / spent.sum(), 0.3, 3))


INPUTS = ["gdp_ppp", "capital_stock", "employment", "human_capital", "gdp_per_head", "labour_share", "depreciation", "fixed_investment",
          "productivity_vs_us", "population", "share_under_15", "share_working_age", "share_over_64", "fertility", "birth_rate", "life_expectancy"]


def _sector_gain(row, previous):
    """Growth from workers moving between sectors, at each sector's output per worker"""
    pairs = list(zip(SECTORS, JOBS))
    output = sum(previous[s] for s in SECTORS)
    return sum((row[j] - previous[j]) / 100 * (previous[s] / output) / max(previous[j] / 100, 0.02) for s, j in pairs)


def _outside_effect(outside, year, rents, settings):
    """This year's push on output from the world economy and the oil price. Returns (push, change in log oil price)"""
    if outside is None or year not in outside.index:
        return 0.0, 0.0
    normal = outside.world_growth.loc[year - 10:year - 1].mean()
    oil = np.log(outside.oil_price[year] / outside.oil_price[year - 1])
    oil_share = settings.oil_effect * max(rents - 5, 0) / 100
    return settings.world_effect * (outside.world_growth[year] - normal) / 100 + oil_share * oil, oil


def simulate(data, start, end, settings=Settings(), given=None, outside=None):
    """Simulate from start to end and return a table of year x result.

    data: a CountryData. Only values up to start are used.
    outside: an optional table with columns world_growth and oil_price, with the actual path of the world economy.
    given: an optional table with columns investment_share, workers and skills, to use instead of simulated values.
    """
    if end <= start:
        raise DataError("The end year must be after the start year")
    data.starting_point(start)  # stops with a clear message if the year can't be used
    v = data.values.loc[:start]
    now = v.loc[start]
    missing = [n for n in INPUTS if pd.isna(now[n])]
    if missing:
        raise DataError(f"The simulation needs these values for {start}: {', '.join(missing)}")

    share = float(np.clip(1 - data.usual_level("labour_share", start), 0.2, 0.6))  # capital's share of income
    rule = fit_rule(start)
    skills_now = float(now.human_capital)
    schooling = float(schooling_from_skills(skills_now))
    earlier = v.human_capital.get(start - HISTORY, np.nan)
    world_pace = world_schooling_pace(start)
    own_pace = (schooling - float(schooling_from_skills(earlier))) / HISTORY if pd.notna(earlier) else world_pace
    usual_pace = float(np.clip(settings.own_schooling_weight * own_pace + (1 - settings.own_schooling_weight) * world_pace, 0, 0.2))
    pace = usual_pace * settings.schooling_boost
    plan = Plan((("spending", settings.extra_spending), ("rate", settings.rate_change), *settings.events), settings.timing, start, end - start, settings.strength)
    people, taught = (Population(now.population, now.share_under_15, now.share_working_age, now.share_over_64, now.life_expectancy, now.fertility, now.birth_rate, schooling, p)
                      for p in (usual_pace, pace))  # taught: the same people if schooling rose at the changed pace
    more_schooling = 0.0  # extra years of schooling from the years in which the change is on

    invested = data.usual_level("fixed_investment", start) / 100
    efficiency = _investment_efficiency(v, start)
    job_rate = now.employment * 1e6 / people.working_age
    migration = data.usual_level("net_migration", start) / now.population if pd.notna(now.net_migration) else 0.0
    fertility, life = float(now.fertility), float(now.life_expectancy)
    demography = fit_demography(start)
    past = v.productivity.dropna()
    past = past.loc[max(start - HISTORY, past.index.min()):] if len(past) else past
    trend = float(np.clip(np.log(past.iloc[-1] / past.iloc[0]) / (len(past) - 1), -0.05, 0.05)) if len(past) > 5 else 0.0

    capital, workers, skills = float(now.capital_stock), float(now.employment), skills_now
    usual_skills = skills  # without a change to schooling
    productivity = now.gdp_ppp / (capital ** share * (skills * workers) ** (1 - share))
    gap = -np.log(now.productivity_vs_us)
    income_factor = now.gdp_per_head / (now.gdp_ppp / now.population)
    economy = Economy(data, start, settings, invested * 100, plan)
    gap_now, last_output, details = 0.0, None, None
    # by policy and events, on top of the gap
    pushed = (np.concatenate([[0.0], demand(plan)]) + output_effect(plan, now.industry, now.agriculture, now.resource_rents)) / 100
    higher_rate = np.concatenate([[0.0], policy_rate(plan)])
    leak = PUBLIC_INVESTMENT * plan.size("leak") / 100 * plan.ramp("leak")  # part of investment that never becomes capital
    faster, better_schools = plan.on("productivity"), plan.on("schooling")
    if plan.size("default"):
        since = np.arange(1, end - start + 1) >= int(np.argmax(plan.on("default")[1:])) + 1
        less_investment = np.concatenate([[0.0], DEFAULT_INVESTMENT * response(DEFAULT, since)])
    else:
        less_investment = np.zeros(end - start + 1)
    missing_capital = 0.0  # not built because of the default. Its effect on output is part of the tested loss, so it isn't counted twice
    recent_growth, carried = _recent_growth(v, start) if settings.momentum else None, 0.0
    rows = []
    for year in range(start, end + 1):
        if given is not None:
            invested, workers, skills = (float(x) for x in given.loc[year, ["investment_share", "workers", "skills"]])
            usual_skills = skills
        push, oil = _outside_effect(outside, year, now.resource_rents, settings) if year > start else (0.0, 0.0)
        gap_now = float(np.clip(settings.gap_fade * gap_now + push, -0.15, 0.15))
        this_push = pushed[year - start]
        if missing_capital:
            this_push += share * np.log1p(missing_capital / capital)
        if economy.sold and plan.size("management"):  # infrastructure that is run better or worse than before
            this_push += share * INFRASTRUCTURE * economy.sold * plan.size("management") / 100
        output = productivity * capital ** share * (skills * workers) ** (1 - share) * np.exp(gap_now + this_push)
        if year == start + 1 and recent_growth is not None:
            # a change comes on top of recent growth, so it isn't part of what the model gets wrong
            added = settings.extra_productivity / 100 * faster[1] + (1 - share) * np.log(skills / usual_skills)
            difference = recent_growth - (np.log(output / last_output) - gap_now - this_push - added)
            carried = settings.momentum * float(np.clip(difference, -MOST_MOMENTUM, MOST_MOMENTUM))
            productivity *= np.exp(carried)
            output *= np.exp(carried)
        income = income_factor * output / people.total
        fixed = invested * 100 if given is not None else None
        previous, economy.capital_ratio = details, capital / output
        details = economy.first_year(fixed) if year == start else economy.next_year(output / last_output, income, gap_now, oil, fixed, higher_rate[year - start], less_investment[year - start])
        invested, last_output = economy.fixed / 100, output
        rows.append(dict(year=year, output=output, gdp_real=now.gdp_real * output / now.gdp_ppp, gdp_per_head=income, capital=capital, workers=workers, skills=skills,
                         productivity=productivity, investment_share=economy.fixed, population=people.total, working_age_share=people.working_age / people.total * 100,
                         fertility=fertility, life_expectancy=life, schooling=people.schooling + more_schooling, output_gap=gap_now * 100, investment_lost=100 * leak[year - start] * invested, **details))

        # move to next year
        if less_investment[year - start]:
            missing_capital = missing_capital * (1 - now.depreciation) - efficiency * less_investment[year - start] / 100 * output
        elif missing_capital:
            missing_capital *= 1 - now.depreciation
        capital = capital * (1 - now.depreciation) + efficiency * invested * (1 - leak[year - start]) * output
        growth = rule.growth(gap, skills, settings.productivity_weight) + settings.own_trend_weight * trend * TREND_FADE ** (year - start)
        after = min(year - start + 1, end - start)  # changes in this year show up in the next
        growth += settings.extra_productivity / 100 * faster[after]
        if year > start:
            growth += carried * settings.momentum_fade ** (year - start)
        if settings.sector_gain and previous is not None:
            growth += settings.sector_gain * _sector_gain(details, previous)
        productivity *= np.exp(growth)
        gap += rule.us_growth - growth
        before = taught.schooling - people.schooling
        people.step(fertility, life, migration)
        if pace != usual_pace:
            taught.step(fertility, life, migration)
            more_schooling += (taught.schooling - people.schooling - before) * better_schools[after]
        fertility, life = demography.next(fertility, life, income)
        migration *= settings.migration_fade
        job_rate += settings.job_growth * job_rate * max(1 - job_rate / MOST_JOBS, 0)
        workers = job_rate * people.working_age / 1e6
        # keep the measured starting level of skills and let schooling move it
        usual_skills = skills_now * float(skills_index(people.schooling) / skills_index(schooling))
        skills = skills_now * float(skills_index(people.schooling + more_schooling) / skills_index(schooling))
    table = pd.DataFrame(rows).set_index("year")
    table.attrs["capital_share"] = share
    return table


def growth_sources(table, share):
    """Average yearly growth, in percentage points, coming from capital, workers, skills and productivity"""
    first, last = table.iloc[0], table.iloc[-1]
    years = table.index[-1] - table.index[0]
    rate = {n: 100 * np.log(last[n] / first[n]) / years for n in ("output", "capital", "workers", "skills")}
    parts = {"capital": share * rate["capital"], "workers": (1 - share) * rate["workers"], "skills": (1 - share) * rate["skills"]}
    parts["productivity"] = rate["output"] - sum(parts.values())
    return pd.Series({**parts, "total growth": rate["output"]})
