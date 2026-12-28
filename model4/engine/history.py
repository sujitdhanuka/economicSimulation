"""Runs the engine for past years and compares it with what really happened."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import DataError, load_country
from .economy import check_accounts
from .growth import Settings, growth_sources, simulate

BASELINE_YEARS, BASELINE_MINIMUM = 15, 5


@dataclass
class Comparison:
    name: str
    start: int
    end: int
    actual: pd.DataFrame
    blind: pd.DataFrame  # knows nothing after the start year
    guided: pd.DataFrame  # is given the actual world growth and oil price
    inputs: pd.DataFrame  # is given the actual investment, workers and skills
    baseline: pd.Series  # past GDP growth simply continues (None without enough history)
    quality: pd.Series  # quality label of each starting value in the blind run
    warnings: list  # things about the starting values that the user should know

    def gdp(self):
        """Real GDP, start year = 100"""
        runs = {"actual": self.actual.gdp_real, "blind": self.blind.gdp_real, "guided": self.guided.gdp_real, "inputs": self.inputs.gdp_real}
        if self.baseline is not None:
            runs["baseline"] = self.baseline
        return pd.DataFrame({name: 100 * s / s[self.start] for name, s in runs.items()})

    def growth(self):
        """Average GDP growth, % per year"""
        gdp = self.gdp()
        return 100 * ((gdp.loc[self.end] / gdp.loc[self.start]) ** (1 / (self.end - self.start)) - 1)

    def economy(self):
        """The main parts of the economy in the last year, next to the start year. % of GDP unless the name says otherwise"""
        names = ECONOMY + ["external_debt", "reserves"]
        return pd.DataFrame({f"actual {self.start}": self.actual.loc[self.start, names], f"actual {self.end}": self.actual.loc[self.end, names],
                             "blind": self.blind.loc[self.end, names], "guided": self.guided.loc[self.end, names]})

    def largest_imbalance(self):
        """The largest accounting error in any run, in % of GDP"""
        return max(check_accounts(t).max() for t in (self.blind, self.guided, self.inputs))

    def sources_of_growth(self):
        share = self.blind.attrs["capital_share"]
        return pd.DataFrame({"actual": growth_sources(self.actual, share), "blind": growth_sources(self.blind, share), "guided": growth_sources(self.guided, share),
                             "inputs": growth_sources(self.inputs, share)})


ECONOMY = ["household_consumption", "fixed_investment", "government_consumption", "exports", "imports", "gross_savings", "agriculture", "industry", "services",
           "agriculture_jobs", "industry_jobs", "services_jobs", "government_revenue", "government_balance", "government_debt", "private_credit", "broad_money",
           "inflation", "lending_rate", "current_account", "fdi", "remittances"]


def actual_values(values):
    v = values
    core = pd.DataFrame({"output": v.gdp_ppp, "gdp_real": v.gdp_real, "gdp_per_head": v.gdp_per_head, "capital": v.capital_stock, "workers": v.employment,
                         "skills": v.human_capital, "investment_share": v.fixed_investment, "population": v.population,
                         "working_age_share": v.share_working_age, "fertility": v.fertility, "life_expectancy": v.life_expectancy})
    dollars = pd.DataFrame({n: 100 * v[n] / v.gdp_usd for n in ("external_debt", "reserves")})  # % of GDP, as in the simulation
    return pd.concat([core, v[ECONOMY], dollars], axis=1)


def compare(country, start, end=None, overrides=None, settings=Settings()):
    """Simulate a country's past in blind and guided mode, next to its real data and a simple baseline"""
    full = load_country(country, overrides)
    end = end or full.last_data_year
    if end > full.last_data_year:
        raise DataError(f"{full.name} has data up to {full.last_data_year}, so later years can't be compared")
    if end <= start:
        raise DataError(f"The end year ({end}) must be after the start year ({start})")
    full.starting_point(start)  # stops with a clear message if the year has no data
    known = load_country(country, overrides, until=start)
    actual = actual_values(full.values.loc[start:end])
    given = pd.DataFrame({"investment_share": actual.investment_share / 100, "workers": actual.workers, "skills": actual.skills})
    blind = simulate(known, start, end, settings)
    guided = simulate(known, start, end, settings, outside=full.values[["world_growth", "oil_price"]])
    inputs = simulate(known, start, end, settings, given)

    past = known.values.gdp_real.loc[start - BASELINE_YEARS:start].dropna()
    baseline = None
    if len(past) > BASELINE_MINIMUM:
        rate = (past.iloc[-1] / past.iloc[0]) ** (1 / (past.index[-1] - past.index[0]))
        baseline = pd.Series(past.iloc[-1] * rate ** np.arange(end - start + 1), index=range(start, end + 1))
    return Comparison(full.name, start, end, actual, blind, guided, inputs, baseline, known.quality.loc[start], known.warnings(start))
