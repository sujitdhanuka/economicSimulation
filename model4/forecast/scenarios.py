"""What-if scenarios: changes to the forecast, not predictions."""
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from ..data import DataError


@dataclass(frozen=True)
class Scenario:
    """Every change is added to the normal forecast. Zero means no change"""
    productivity: float = 0.0  # points of productivity growth per year
    investment: float = 0.0  # investment, points of GDP, phased in over five years
    government: float = 0.0  # government consumption, points of GDP, phased in over five years
    budget: float = 0.0  # budget balance, points of GDP, phased in over five years
    schooling: float = 0.0  # faster rise in schooling, in %
    trade: float = 0.0  # extra growth of exports and imports relative to GDP, % per year
    world: float = 0.0  # world growth in the first two years, points per year
    oil: float = 0.0  # oil price from the first year on, in %
    spending: float = 0.0  # extra government spending paid for by borrowing, points of GDP, from the first year on
    rate: float = 0.0  # policy interest rate, points, in the first year. It then returns to normal

    def __add__(self, other):
        return Scenario(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})

    def check(self):
        for f in fields(self):
            low, high = LIMITS[f.name]
            value = getattr(self, f.name)
            if not low <= value <= high:  # also catches NaN
                raise DataError(f"The change in {f.name} must be from {low:g} to {high:g}, not {value:g}")
        return self


LIMITS = {"productivity": (-5, 5), "investment": (-20, 20), "government": (-15, 15), "budget": (-15, 15), "schooling": (-100, 200), "trade": (-10, 10),
          "world": (-10, 10), "oil": (-90, 400),
          "spending": (-4, 4), "rate": (-5, 5)}  # the last two: as far as past policy changes went
WORLD_SHOCK_YEARS = 2

PRESETS = {
    "reforms": ("Productivity grows 1 point a year faster", Scenario(productivity=1)),
    "investment": ("Investment rises by 5% of GDP", Scenario(investment=5)),
    "schooling": ("Schooling rises 50% faster", Scenario(schooling=50)),
    "open-trade": ("Exports and imports grow 3% a year faster than normal, relative to GDP", Scenario(trade=3)),
    "deficit": ("Government spends 3% of GDP more, all of it borrowed", Scenario(spending=3)),
    "austerity": ("Government cuts its spending by 2% of GDP to borrow less", Scenario(spending=-2)),
    "rate-rise": ("The central bank raises its interest rate by 2 points, then slowly brings it back", Scenario(rate=2)),
    "world-recession": ("World growth is 3 points below normal for two years", Scenario(world=-3)),
    "oil-shock": ("The oil price doubles and stays there", Scenario(oil=100)),
    "stagnation": ("Productivity grows 1 point a year slower and investment falls by 3% of GDP", Scenario(productivity=-1, investment=-3)),
}


def apply(scenario, settings):
    """The engine settings for a scenario"""
    s = scenario
    return replace(settings, extra_productivity=settings.extra_productivity + s.productivity, investment_change=s.investment, government_change=s.government,
                   budget_change=s.budget, schooling_boost=settings.schooling_boost * (1 + s.schooling / 100), trade_growth=settings.trade_growth + s.trade / 100,
                   extra_spending=s.spending, rate_change=s.rate)


def outside_path(scenario, data, start, years):
    """World growth and oil price for a scenario. World growth is normal (the average of the ten years before) apart from the shock"""
    if not scenario.world and not scenario.oil:
        return None
    past = data.values.loc[:start, ["world_growth", "oil_price"]]
    if past.loc[start - 9:start].isna().any().any():
        raise DataError(f"There is no world growth or oil price data before {start}, so this scenario can't be used")
    growth, price = past.world_growth.to_dict(), past.oil_price.to_dict()
    for year in range(start + 1, start + years + 1):
        shock = scenario.world if year <= start + WORLD_SHOCK_YEARS else 0
        growth[year] = float(np.mean([growth[y] for y in range(year - 10, year)])) + shock
        price[year] = past.oil_price[start] * (1 + scenario.oil / 100)
    return pd.DataFrame({"world_growth": growth, "oil_price": price})
