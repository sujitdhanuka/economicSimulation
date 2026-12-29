"""Many runs with different luck, and what a policy or a shock changes.

Each run with a change is compared with a run that has the same settings and seed but no change."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .economy import COLUMNS, CUSHION, Economy, Settings, balanced

WARM_UP = 96  # months before anything is measured, so that the start doesn't matter
YEARS = 7
START = 13  # month in which a change begins
RUNS = (20, 400)


def give_to_poor(e, size):
    """Share out a month's part of size % of GDP among the fifth of households with the smallest savings, with borrowed money"""
    poor = sorted(e.people, key=lambda p: p.money)[:len(e.people) // 5]
    each = size / 100 * e.normal_output() * e.price / len(poor)
    for p in poor:
        p.money += each
        p.income += each
    e.state.debt += each * len(poor)


def fail_bank(e, months):
    """The largest borrowers go bankrupt until the bank's own capital is gone. It then lends nothing for some months"""
    e.closed_bank = int(months)
    for firm in sorted(e.companies, key=lambda f: -f.loan):
        if e.bank.capital <= 0:
            break
        firm.fail()


# Every change is a function of the economy, the month since the warm-up (from 1) and its size
def _rate(e, month, size):
    e.rate_added = size if START <= month < START + 12 else 0.0


def _spending(e, month, size):
    e.state.extra = size / 100 / e.settings.government if START <= month < START + 24 else 0.0


def _transfer(e, month, size):
    if START <= month < START + 24:
        give_to_poor(e, size)


def _tax(e, month, size):
    e.state.tax_added = 0.0
    if START <= month < START + 24:
        e.state.tax_added = -size / 100 * 0.03


def _bank(e, month, size):
    if month == START:
        fail_bank(e, size)


def _energy(e, month, size):
    e.dearer = 1 + size / 100 * min(max(month - START + 1, 0) / 6, 1)


def _fear(e, month, size):
    e.mood = 1 - size / 100 if START <= month < START + 12 else 1.0


# name -> what happens, unit, usual size, lowest, highest, function
CHANGES = {
    "rate": ("The central bank adds to its interest rate for a year", "points", 2, -3, 5, _rate),
    "spending": ("The government buys more for two years, with borrowed money", "% of GDP", 2, -4, 6, _spending),
    "transfer": ("The poorest fifth of households get borrowed money for two years", "% of GDP", 2, 0, 6, _transfer),
    "tax": ("Taxes on income are lower for two years", "points", 3, -6, 6, _tax),
    "bank": ("The largest borrowers go bankrupt and take the bank with them. The state rescues it, but it lends nothing for a while", "months without loans", 12, 1, 36, _bank),
    "energy": ("Everything becomes dearer to make, and stays so", "%", 5, -10, 20, _energy),
    "fear": ("Households and firms get scared and spend less for a year", "%", 5, 0, 15, _fear),
}
RESULTS = {
    "gdp": ("GDP", "index, 100 = first year"), "growth": ("GDP growth", "% a year"), "inflation": ("Inflation", "% a year"), "unemployment": ("Unemployment", "% of workers"),
    "rate": ("Central bank interest rate", "%"), "debt": ("Government debt", "% of GDP"), "failed": ("Bankrupt firms", "% of firms a year"), "loans": ("Loans to firms", "% of GDP"),
}


def yearly(rows, before):
    """Yearly results of one run. rows: months x COLUMNS, starting with the last year of the warm-up"""
    y = np.asarray(rows).reshape(-1, 12, len(COLUMNS))
    column = {c: y[:, :, i] for i, c in enumerate(COLUMNS)}
    gdp, price = column["output"].sum(1), column["price"].mean(1)
    return np.stack([100 * gdp[1:] / gdp[1], 100 * (gdp[1:] / gdp[:-1] - 1), 100 * (price[1:] / price[:-1] - 1), 100 * column["unemployment"][1:].mean(1), column["rate"][1:].mean(1),
                     100 * column["debt"][1:, -1], 100 * column["failed"][1:].sum(1) / before, 100 * column["loans"][1:, -1]], axis=-1)


def one_run(job):
    """Yearly results of one seed: (years x results, inequality at the end, largest leak)"""
    settings, seed, change, size, years = job
    e = Economy(settings, seed)
    for _ in range(WARM_UP):
        e.step()
    act = CHANGES[change][-1] if change else None
    for month in range(1, 12 * years + 1):
        if act:
            act(e, month, size)
        e.step()
    return yearly(e.rows[WARM_UP - 12:], settings.firms), e.inequality(), e.leak()


_pool = None


def pool():
    """Worker processes, kept for the next call. Half of the processors stay free: more would only wait for memory and heat the computer"""
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(max((os.cpu_count() or 2) // 2, 1))
    return _pool


_kept = {}  # runs without a change, which are used again and again


def usual(settings, runs, years):
    key = settings, runs, years
    if key not in _kept:
        if len(_kept) > 20:
            _kept.clear()
        _kept[key] = many(settings, runs, years=years)
    return _kept[key]


def many(settings=Settings(), runs=100, change=None, size=0.0, years=YEARS, first_seed=0):
    settings = balanced(settings)
    out = list(pool().map(one_run, [(settings, first_seed + i, change, size, years) for i in range(runs)], chunksize=2))
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out]), max(o[2] for o in out)


def compare(change, size, settings=Settings(), runs=100, years=YEARS):
    """The same runs with and without a change, and what it does"""
    base, equal, leak = usual(settings, runs, years)
    new, equal_new, leak_new = many(settings, runs, change, size, years)
    effect = new - base
    i = list(RESULTS).index("gdp")
    effect[..., i] = 100 * (new[..., i] / base[..., i] - 1)  # GDP in %, everything else in points
    return dict(base=base, new=new, effect=effect, inequality=equal_new - equal, leak=max(leak, leak_new))


def summary(values):
    """Middle, 80% range over the runs, and how sure the average is"""
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9], axis=0)
    return dict(middle=middle, low=low, high=high, mean=values.mean(0), error=values.std(0, ddof=1) / np.sqrt(len(values)))
