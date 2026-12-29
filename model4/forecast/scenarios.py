"""What-if scenarios: changes to the forecast, not predictions."""
from dataclasses import dataclass, fields, replace
from statistics import NormalDist

import numpy as np
import pandas as pd

from ..data import DataError
from ..engine.policy import EFFECTS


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
    # Events. See engine/events.py
    loan_cost: float = 0.0  # extra interest that nervous lenders abroad ask for, points
    default: float = 0.0  # the government stops paying: part of its foreign debt that is cancelled, %
    relief: float = 0.0  # lenders agree to cancel part of it, %
    leak: float = 0.0  # part of public investment lost to corruption, on top of today's, %. Negative = less is lost
    sanctions: float = 0.0  # strength, 1 = average past sanctions
    agreement: float = 0.0  # extra exports and imports from a trade agreement after ten years, %
    dumping: float = 0.0  # part of industry's output replaced by dumped imports, %
    dumping_farming: float = 0.0  # the same for farming
    sale: float = 0.0  # part of public infrastructure sold to foreign owners, %
    lease: float = 0.0  # part leased to them for 30 years, %
    seizure: float = 0.0  # part taken over by lenders in place of debt, %
    management: float = 0.0  # how much better the new owners run it, %. Negative = worse
    energy: float = 0.0  # how far energy supply falls short of what is needed after ten years, %
    energy_saving: float = 0.0  # better technology: less energy needed for the same output, % a year
    resources: float = 0.0  # part of the income from natural resources that runs out within ten years, %
    timing: tuple = ()  # (name, first year, last year) for changes that don't last from the first year on. The last year can be None

    def __add__(self, other):
        return Scenario(**{n: getattr(self, n) + getattr(other, n) for n in NAMES}, timing=tuple(dict.fromkeys(self.timing + other.timing)))

    def used(self):
        """Without timing for changes that are zero"""
        return replace(self, timing=tuple((n, first, last) for n, first, last in self.timing if getattr(self, n, 0)))

    def check(self, start=None, end=None):
        for n in NAMES:
            low, high = LIMITS[n]
            value = getattr(self, n)
            if not low <= value <= high:  # also catches NaN
                raise DataError(f"The change in {n} must be from {low:g} to {high:g}, not {value:g}")
        if self.sale + self.lease + self.seizure > 100:
            raise DataError("Selling, leasing and handing over infrastructure can't add up to more than 100%")
        if self.default + self.relief > 100:
            raise DataError("A default and debt relief can't cancel more than 100% of the debt together")
        names = [n for n, _, _ in self.timing]
        for n, first, last in self.timing:
            if n not in NAMES or names.count(n) > 1:
                raise DataError(f"Give the years of each change once. '{n}' is unknown or given twice")
            if start is not None and not start < first <= end:
                raise DataError(f"The change in {n} must start from {start + 1} to {end}, not in {first}")
            if last is not None and last < first:
                raise DataError(f"The change in {n} can't end in {last}, before it starts in {first}")
        return self


NAMES = [f.name for f in fields(Scenario) if f.name != "timing"]
LIMITS = {"productivity": (-5, 5), "investment": (-20, 20), "government": (-15, 15), "budget": (-15, 15), "schooling": (-100, 200), "trade": (-10, 10),
          "world": (-10, 10), "oil": (-90, 400),
          "spending": (-4, 4), "rate": (-5, 5),  # these two: as far as past policy changes went
          "loan_cost": (0, 15), "default": (0, 90), "relief": (0, 90), "leak": (-30, 80), "sanctions": (0, 3), "agreement": (0, 50), "dumping": (0, 30), "dumping_farming": (0, 30),
          "sale": (0, 100), "lease": (0, 100), "seizure": (0, 100), "management": (-50, 50), "energy": (0, 50), "energy_saving": (0, 5), "resources": (0, 100)}
EVENTS = NAMES[NAMES.index("loan_cost"):]
TESTED = ("spending", "rate", "default")  # their effect on GDP was checked on past cases. The size of every other change is an assumption
WORLD_SHOCK_YEARS = 2

PRESETS = {
    "reforms": ("Productivity grows 1 point a year faster", Scenario(productivity=1)),
    "investment": ("Investment rises by 5% of GDP", Scenario(investment=5)),
    "schooling": ("Schooling rises 50% faster", Scenario(schooling=50)),
    "open-trade": ("Exports and imports grow 3% a year faster than normal, relative to GDP", Scenario(trade=3)),
    "deficit": ("Government spends 3% of GDP more, all of it borrowed", Scenario(spending=3)),
    "austerity": ("Government cuts its spending by 2% of GDP to borrow less", Scenario(spending=-2)),
    "rate-rise": ("The central bank raises its interest rate by 2 points, then slowly brings it back", Scenario(rate=2)),
    "debt-crisis": ("Lenders abroad get nervous and ask 5 points more interest, and in the third year the government defaults on 40% of its foreign debt",
                    Scenario(loan_cost=5, default=40), {"loan_cost": (1, 3), "default": (3, None)}),
    "sanctions": ("Average sanctions for five years", Scenario(sanctions=1), {"sanctions": (1, 5)}),
    "corruption": ("A further 30% of public investment is lost", Scenario(leak=30)),
    "infrastructure-sale": ("30% of the public infrastructure is sold to foreign owners to pay off debt", Scenario(sale=30)),
    "energy-shortage": ("After ten years, energy supply falls 25% short of what is needed", Scenario(energy=25)),
    "world-recession": ("World growth is 3 points below normal for two years", Scenario(world=-3)),
    "oil-shock": ("The oil price doubles and stays there", Scenario(oil=100)),
    "stagnation": ("Productivity grows 1 point a year slower and investment falls by 3% of GDP", Scenario(productivity=-1, investment=-3)),
}


def apply(scenario, settings):
    """The engine settings for a scenario"""
    s = scenario
    return replace(settings, extra_productivity=settings.extra_productivity + s.productivity, investment_change=s.investment, government_change=s.government,
                   budget_change=s.budget, schooling_boost=settings.schooling_boost * (1 + s.schooling / 100), extra_trade=s.trade / 100,
                   extra_spending=s.spending, rate_change=s.rate, events=tuple((n, getattr(s, n)) for n in EVENTS if getattr(s, n)), timing=s.timing)


DOUBT = 0.5  # the size of an assumed effect is 80% certain to be within this part of it, unless the user says otherwise
SPREAD = 1.2816  # an 80% range reaches this many standard deviations each way


def varied(scenario, count, doubt=DOUBT, seed=0):
    """The same scenario with other possible effect sizes: (scenario, strengths) for each draw.

    Policies with an estimated effect get a size from their likely range. The other changes become larger or smaller by up to the doubt"""
    names, random = [n for n in NAMES if getattr(scenario, n)], np.random.default_rng(seed)
    middle = [NormalDist().inv_cdf((i + 0.5) / count) for i in range(count)]
    luck = {n: random.permutation(middle) for n in names}  # evenly spread, so that a few draws are enough
    out = []
    for i in range(count):
        sizes, strengths = {}, []
        for n in names:
            z = float(luck[n][i])
            if n in EFFECTS:
                e = EFFECTS[n]
                strengths.append((n, 1 + z / SPREAD * ((e.high - e.size) if z > 0 else (e.size - e.low)) / e.size))
            else:
                sizes[n] = float(np.clip(getattr(scenario, n) * max(1 + z / SPREAD * doubt, 0), *LIMITS[n]))
        out.append((replace(scenario, **sizes), tuple(strengths)))
    return out


def preset(name, start, years):
    """A ready-made scenario for a forecast from this year. What would start after its end is left out"""
    _, scenario, *when = PRESETS[name]
    windows = when[0] if when else {}
    scenario = replace(scenario, **{n: 0.0 for n, (first, _) in windows.items() if first > years})
    return replace(scenario, timing=tuple((n, start + first, None if last is None else start + last) for n, (first, last) in windows.items() if first <= years))


def outside_path(scenario, data, start, years):
    """World growth and oil price for a scenario. World growth is normal (the average of the ten years before) apart from the shock"""
    if not scenario.world and not scenario.oil:
        return None
    past = data.values.loc[:start, ["world_growth", "oil_price"]]
    if past.loc[start - 9:start].isna().any().any():
        raise DataError(f"There is no world growth or oil price data before {start}, so this scenario can't be used")
    growth, price = past.world_growth.to_dict(), past.oil_price.to_dict()
    when = {n: (first, start + years if last is None else last) for n, first, last in scenario.timing}
    slump = when.get("world", (start + 1, start + WORLD_SHOCK_YEARS))
    dear = when.get("oil", (start + 1, start + years))
    for year in range(start + 1, start + years + 1):
        shock = scenario.world if slump[0] <= year <= slump[1] else 0
        growth[year] = float(np.mean([growth[y] for y in range(year - 10, year)])) + shock
        price[year] = past.oil_price[start] * (1 + scenario.oil / 100 * (dear[0] <= year <= dear[1]))
    return pd.DataFrame({"world_growth": growth, "oil_price": price})
