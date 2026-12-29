"""Events that can start and stop in chosen years: debt trouble, corruption, trade events, infrastructure deals and limits to growth.

Only the loss after a default was tested on past cases (python -m model4.calibration.events). Every other size here is an assumption, taken from
published studies where there are any. Nothing in this file acts unless a scenario switches it on.
"""
import numpy as np

from ..data import DataError

PHASE_IN = 5  # years over which changes in % of GDP are introduced, and taken back

# Debt
DEFAULT_INVESTMENT = -2.7  # points of GDP at the peak, in the years after a default. Tested
CLOSED_AFTER_DEFAULT = 4  # years without new loans from abroad
STOP = 30.0  # % risk of default at which lenders stop, when they are nervous
REPRICED = 0.25  # part of the foreign debt that takes on the new interest rate each year
MOST_EXTRA = 3.0  # lenders' extra charge can grow to this many times its first size

# Corruption and infrastructure
PUBLIC_INVESTMENT = 0.25  # part of investment that is public
INFRASTRUCTURE = 0.25  # part of the capital stock that is public infrastructure
PROFIT = 8.0  # yearly profit from infrastructure, % of its value
LEASE_PRICE = 0.9  # what 30 years of that profit is worth, compared with owning it for good

# Trade
SANCTIONED_TRADE = 0.10  # part of exports and imports lost under average sanctions
SANCTIONED_FDI = 0.5
FROZEN_RESERVES = 0.2
TRADE_YEARS = 10  # years until a trade agreement has its full effect
IDLE = 0.5  # part of the output lost to dumping that isn't made up for elsewhere
RECOVERY = 0.8  # part of the loss from dumping that is left a year after it ends
CHEAPER = 0.2  # points of inflation for each point of GDP of dumped goods, once

# Limits to growth
ENERGY_SHARE = 0.08  # energy costs as a part of GDP
ENERGY_SWAP = 0.3  # how easily other inputs replace energy: 0 = not at all, 1 = share for share
LIMIT_YEARS = 10  # a shortage builds up over these years

ONCE = ("rate", "default", "relief", "sale", "lease", "seizure")  # these happen in one year, so only their first year counts


class Plan:
    """When each change is on, by year after the start. Position 0 is the start year, when nothing has changed yet"""

    def __init__(self, sizes, timing, start, years, strength=()):
        self.sizes, self.years = {n: x for n, x in dict(sizes).items() if x}, years
        self.strength = dict(strength)  # how much larger the effect of a policy is than usual, 1 = the same
        self.windows = {n: (first - start, years if last is None else last - start) for n, first, last in timing}
        if sum(max(self.size(n), 0) for n in ("sale", "lease", "seizure")) > 100:
            raise DataError("Selling, leasing and handing over infrastructure can't add up to more than 100%")

    def size(self, name):
        return self.sizes.get(name, 0.0)

    def on(self, name):
        first, last = self.windows.get(name, (1, self.years))
        spot = np.arange(self.years + 1)
        return (spot >= max(first, 1)) & (spot <= last)

    def happens(self, name, year):
        """Whether something that happens once does so in this year"""
        return bool(self.size(name)) and year == max(self.windows.get(name, (1, 0))[0], 1)

    def ramp(self, name, length=PHASE_IN):
        """Rises from 0 to 1 while the change is on, and falls back afterwards"""
        count, out = 0, []
        for on in self.on(name):
            count = min(count + 1, length) if on else max(count - 1, 0)
            out.append(count / length)
        return np.array(out)

    def lingering(self, name, left=RECOVERY):
        """1 while the change is on. Afterwards it fades"""
        out, now = [], 0.0
        for on in self.on(name):
            now = 1.0 if on else now * left
            out.append(now)
        return np.array(out)


def energy_loss(shortage):
    """Part of output lost when energy supply is this far below what is needed. Small shortages cost little, large ones much more"""
    power = (ENERGY_SWAP - 1) / ENERGY_SWAP
    left = np.clip(1 - np.asarray(shortage, float), 0.05, None)
    return 1 - (1 - ENERGY_SHARE + ENERGY_SHARE * left ** power) ** (1 / power)


def output_effect(plan, industry, farming, rents):
    """Change in output from events other than policy, sanctions and default, in %. industry, farming, rents: % of GDP at the start"""
    total = np.zeros(plan.years + 1)
    for name, share in (("dumping", industry), ("dumping_farming", farming)):
        if plan.size(name):
            total -= IDLE * share * plan.size(name) / 100 * plan.lingering(name)
    if plan.size("energy"):
        saved = (1 + plan.size("energy_saving") / 100) ** np.cumsum(plan.on("energy_saving"))
        shortage = 1 - (1 - plan.size("energy") / 100 * plan.ramp("energy", LIMIT_YEARS)) * saved
        total -= 100 * energy_loss(np.maximum(shortage, 0))
    if plan.size("resources"):
        total -= rents * plan.size("resources") / 100 * plan.ramp("resources", LIMIT_YEARS)
    return total
