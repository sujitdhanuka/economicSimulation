"""Forecasts up to ten years ahead, with uncertainty ranges."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ..data import DataError, load_country
from ..engine.growth import simulate
from ..engine.history import actual_values
from . import past_errors
from .ranges import Ranges, for_country
from .scenarios import Scenario, apply, outside_path


@dataclass
class Forecast:
    name: str
    start: int
    end: int
    table: pd.DataFrame  # the central forecast. The first row is the start year
    low: pd.DataFrame  # 80% range, for the results in past_errors.RESULTS
    high: pd.DataFrame
    actual: Optional[pd.DataFrame]  # what really happened, for forecasts made from a past year
    quality: pd.Series  # quality label of each start value
    official_population: float  # World Bank projection for the last year (NaN if there is none)

    def growth(self):
        """Average GDP growth up to the last year, % per year: central, low and high"""
        def rate(level):
            return 100 * ((level / self.table.gdp_real[self.start]) ** (1 / (self.end - self.start)) - 1)
        return rate(self.table.gdp_real[self.end]), rate(self.low.gdp_real[self.end]), rate(self.high.gdp_real[self.end])


def forecast(country, start=None, years=past_errors.YEARS, overrides=None, scenario=Scenario(), errors=None):
    """Forecast a country from its latest data, or from an earlier year using only what was known then"""
    if not 1 <= years <= past_errors.YEARS:
        raise DataError(f"Forecasts can be 1 to {past_errors.YEARS} years long, because the ranges are only tested that far")
    scenario.check()
    full = load_country(country, overrides)
    start = full.last_data_year if start is None else start
    full.starting_point(start)
    past = start < full.last_data_year
    data = load_country(country, overrides, until=start) if past else full
    table = simulate(data, start, start + years, apply(scenario, past_errors.FORECAST), outside=outside_path(scenario, data, start, years))
    errors = past_errors.load() if errors is None else errors
    ranges = Ranges(errors[errors.country != full.code], until=start if past else None)  # never use the country's own errors
    low, high = for_country(ranges, data, start, table)
    actual = actual_values(full.values.loc[start:min(start + years, full.last_data_year)]) if past else None
    official = full.values.population.get(start + years, np.nan) if not past else np.nan
    return Forecast(full.name, start, start + years, table, low, high, actual, data.quality.loc[start], float(official))
