"""The standard forecast up to ten years ahead, with uncertainty ranges. The commands and the web app give the same answer."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..data import DataError, load_country
from ..engine.history import actual_values
from .past_errors import YEARS
from .scenarios import DOUBT, Scenario


@dataclass
class Forecast:
    name: str
    start: int
    end: int
    table: pd.DataFrame  # the average of the chosen models. The first row is the start year
    low: pd.DataFrame  # 80% range. Empty where there are too few past errors to learn from
    high: pd.DataFrame
    models: dict  # model -> its own table
    economic: pd.DataFrame  # the complete economic model, with its accounts
    actual: Optional[pd.DataFrame]  # what really happened, for forecasts made from a past year
    quality: pd.Series  # quality label of each start value
    official_population: float  # World Bank projection for the last year (NaN if there is none)
    chances: dict = field(default_factory=dict)  # in how many of the runs something happens, %

    def growth(self):
        """Average GDP growth up to the last year, % per year: central, low and high"""
        def rate(level):
            return 100 * ((level / self.table.gdp_real[self.start]) ** (1 / (self.end - self.start)) - 1)
        return rate(self.table.gdp_real[self.end]), rate(self.low.gdp_real[self.end]), rate(self.high.gdp_real[self.end])


def forecast(country, start=None, years=YEARS, overrides=None, scenario=Scenario(), models=None, runs=500, estimates=False, doubt=DOUBT):
    """Forecast a country from its latest data, or from an earlier year using only what was known about it then.

    estimates: start from the IMF's estimates for this year"""
    from ..models import DEFAULT, simulate_future, with_estimates  # here, because the models use this package too
    if not 1 <= years <= YEARS:
        raise DataError(f"Forecasts can be 1 to {YEARS} years long")
    if estimates and start is None:
        full = load_country(country, with_estimates(country, overrides))
    else:
        full = load_country(country, overrides)
    s = simulate_future(country, years, models or DEFAULT, runs, overrides, scenario, start=start, estimates=estimates, doubt=doubt)
    past = s.start < full.last_data_year
    actual = actual_values(full.values.loc[s.start:min(s.end, full.last_data_year)]) if past else None
    official = full.values.population.get(s.end, np.nan) if not past else np.nan
    quality = (load_country(country, overrides, until=s.start) if past else full).quality.loc[s.start]
    return Forecast(full.name, s.start, s.end, s.table, s.low.iloc[1:], s.high.iloc[1:], s.models, s.economic, actual, quality, float(official), s.chances)
