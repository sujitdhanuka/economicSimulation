"""A yearly unemployment forecast. The other models don't cover it, so it stands on its own.

Of the simple rules tested on past years, "it stays where it is" missed by least, so that is the normal forecast. Policies move it.
"""
import numpy as np
import pandas as pd

from ..data import sources
from ..engine.events import Plan
from ..engine.policy import EFFECTS, effects

# 80% range by years ahead: log of actual / forecast in 187 countries since 1995. In countries left out, it held 79 to 82% of the time
LOW = (-0.150, -0.251, -0.326, -0.385, -0.444, -0.486, -0.541, -0.574, -0.607, -0.635)
HIGH = (0.123, 0.199, 0.255, 0.297, 0.330, 0.359, 0.384, 0.396, 0.401, 0.406)
OLDEST = 3  # years. An older figure says too little about the start
MEASURED = ("observed", "calculated", "user")


def income_group(code):
    table = sources.countries().set_index("code").income_group
    return table.get(code)


def policy_effects(data, start, years, scenario):
    """The effect of spending, interest rates, a default and sanctions on GDP and unemployment, with likely ranges"""
    scenario = scenario.used()
    plan = Plan([(n, getattr(scenario, n)) for n in EFFECTS], scenario.timing, start, years)
    return effects(plan, income_group(data.code))


def forecast_unemployment(data, start, years, scenario):
    """Unemployment with and without the policies, and the 80% range. None if the country has no recent figure"""
    known = data.values.unemployment.where(data.quality.unemployment.isin(MEASURED)).loc[start - OLDEST:start].dropna()
    if known.empty:
        return None
    now, change = float(known.iloc[-1]), policy_effects(data, start, years, scenario).unemployment
    table = pd.DataFrame({"normal": now, "forecast": now}, index=range(start, start + years + 1))
    table.loc[start + 1:, "forecast"] = np.clip(now + change.to_numpy(), 0, 100)
    for name, ends in (("low", LOW), ("high", HIGH)):
        table[name] = np.nan
        table.loc[start + 1:, name] = np.clip(table.forecast.loc[start + 1:] * np.exp(ends[:years]), 0, 100)
    return table
