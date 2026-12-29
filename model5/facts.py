"""Does the small economy behave like real ones?  python -m model5.facts

The checks and their limits were written down before the first run. None of them is built into the rules of the agents. The limits are wide, because
real countries differ a lot. They come from textbook knowledge of business cycles, not from an estimate of our own.
"""
import json
from pathlib import Path

import numpy as np

from .economy import Economy, Settings, balanced
from .experiments import WARM_UP, pool

YEARS = 25
RUNS = 100
FILE = Path(__file__).parent / "facts.json"  # the results shown on the page
# name -> what is measured, lowest, highest
FACTS = {
    "swings": ("Ups and downs: standard deviation of yearly GDP growth, points", 1.0, 4.0),
    "slumps": ("Years in which GDP falls, %", 3, 25),
    "lasting": ("GDP keeps its distance from the trend: correlation of the gap with last year's", 0.2, 0.9),
    "okun": ("More jobs when output grows: correlation of growth and the change in unemployment", -1.0, -0.4),
    "phillips": ("Prices rise faster when few are out of work: correlation of unemployment and inflation", -1.0, -0.2),
    "beveridge": ("Fewer open jobs when many are out of work: correlation", -1.0, -0.2),
    "investment": ("Investment swings more than output: ratio", 1.5, 6.0),
    "sizes": ("A few large firms: part of all workers in the largest tenth of firms, %", 25, 70),
    "inequality": ("Unequal savings: Gini coefficient", 45, 85),
    "failures": ("Firms that go bankrupt, % a year", 1, 12),
}


LAST = None  # the economy measured last, for a closer look


def measure(job):
    global LAST
    settings, seed = job
    e = Economy(settings, seed)
    for _ in range(WARM_UP + 12 * YEARS):
        e.step()
    LAST = e
    y = np.array(e.rows[WARM_UP:]).reshape(YEARS, 12, -1)
    gdp, price, jobless, vacant = np.log(y[:, :, 0].sum(1)), np.log(y[:, :, 1].mean(1)), y[:, :, 2].mean(1), y[:, :, 7].mean(1)
    invested = np.log((y[:, :, 5] * y[:, :, 0]).sum(1))
    growth, inflation = 100 * np.diff(gdp), 100 * np.diff(price)
    time = np.arange(YEARS)
    gap, invested_gap = (x - np.polyval(np.polyfit(time, x, 1), time) for x in (gdp, invested))

    def together(a, b):
        return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
    sizes = np.sort([len(f.workers) for f in e.companies])[::-1]
    return [growth.std(), 100 * (growth < 0).mean(), together(gap[1:], gap[:-1]), together(growth, np.diff(jobless)), together(jobless[1:], inflation), together(jobless, vacant),
            invested_gap.std() / gap.std(), 100 * sizes[:len(sizes) // 10].sum() / max(sizes.sum(), 1), e.inequality(), 100 * y[:, :, 6].sum() / YEARS / len(sizes)]


def check(settings=Settings(), runs=RUNS):
    """For each fact: the middle of all runs, the range of 80% of them, and whether the middle is inside the limits"""
    settings = balanced(settings)
    values = np.array(list(pool().map(measure, [(settings, i) for i in range(runs)], chunksize=2)))
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9], axis=0)
    return [dict(name=n, text=text, middle=float(m), low=float(a), high=float(b), least=least, most=most, passed=bool(least <= m <= most))
            for (n, (text, least, most)), m, a, b in zip(FACTS.items(), middle, low, high)]


if __name__ == "__main__":
    results = check()
    FILE.write_text(json.dumps([{k: round(x, 3) if isinstance(x, float) else x for k, x in f.items()} for f in results], indent=1))
    for f in results:
        print(f"{'passed' if f['passed'] else 'FAILED'}  {f['text']}: {f['middle']:.2f} (80% of runs {f['low']:.2f} to {f['high']:.2f}; expected {f['least']} to {f['most']})")
