"""The results that are forecast, and the scales on which errors are measured."""
import numpy as np
import pandas as pd

from ..data import BY_NAME
from ..engine.growth import Settings

YEARS = 10
FORECAST = Settings(momentum=0.5)  # forecasts start from recent growth, chosen on the training countries
HISTORY, MINIMUM_HISTORY = 15, 6  # years before the start used to measure how much a result usually swings

# result -> (name in the data, scale on which errors are measured)
RESULTS = {
    "gdp_real": ("gdp_real", "log"),
    "gdp_per_head": ("gdp_per_head", "log"),
    "population": ("population", "log"),
    "workers": ("employment", "log"),
    "fertility": ("fertility", "log"),
    "life_expectancy": ("life_expectancy", "linear"),
    "household_consumption": ("household_consumption", "linear"),
    "fixed_investment": ("fixed_investment", "log"),
    "government_consumption": ("government_consumption", "log"),
    "exports": ("exports", "log"),
    "imports": ("imports", "log"),
    "current_account": ("current_account", "linear"),
    "agriculture": ("agriculture", "logit"),
    "industry": ("industry", "logit"),
    "services": ("services", "logit"),
    "agriculture_jobs": ("agriculture_jobs", "logit"),
    "government_balance": ("government_balance", "linear"),
    "government_debt": ("government_debt", "log"),
    "private_credit": ("private_credit", "log"),
    "broad_money": ("broad_money", "log"),
    "inflation": ("inflation", "rate"),
    "lending_rate": ("lending_rate", "rate"),
}


def to_scale(name, x):
    scale = RESULTS[name][1]
    if scale == "log":
        return np.log(np.maximum(x, 1e-2))
    if scale == "logit":
        share = np.clip(np.asarray(x, float) / 100, 0.001, 0.999)
        return np.log(share / (1 - share))
    if scale == "rate":  # close to linear near zero and to logs when high, so that hyperinflations don't dominate
        return np.arcsinh(np.asarray(x, float) / 2)
    return x


def from_scale(name, y):
    source, scale = RESULTS[name]
    y = {"log": np.exp, "logit": lambda z: 100 / (1 + np.exp(-z)), "rate": lambda z: 2 * np.sinh(z), "linear": lambda z: z}[scale](y)
    v = BY_NAME[source]
    return np.clip(y, -np.inf if v.low is None else v.low, np.inf if v.high is None else v.high)


def usual_swing(data, start, name):
    """How much a result has moved from year to year before the start. NaN without enough measured years"""
    source = RESULTS[name][0]
    series = data.values[source].where(data.quality[source].isin(["observed", "user"])).loc[start - HISTORY:start]
    change = pd.Series(to_scale(name, series), index=series.index).diff().dropna()
    return float(change.std()) if len(change) >= MINIMUM_HISTORY else np.nan
