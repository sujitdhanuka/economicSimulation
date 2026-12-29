"""Spending, sectors, government, banks, prices and foreign trade, built around the output of the growth engine.

Everything is kept in current prices of the local currency. Shares and rates are in percent.
Four groups lend to and borrow from each other: households and firms, government, banks (with the central bank) and the
rest of the world. Every debt appears once as someone's asset and once as someone's liability.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import BY_NAME, sources
from ..data.country import _from_scale, _to_scale, income_effect
from .policy import PASS_THROUGH

SECTORS = ["agriculture", "industry", "services"]
JOBS = ["agriculture_jobs", "industry_jobs", "services_jobs"]

TRADE_GAP_SPEED = 0.04  # part of a current account surplus or deficit that trade corrects each year
FADE = 0.8  # part of a start-year imbalance in the data that is left a year later
US_LONG_RUN_INFLATION = 2.5
US_INFLATION_SPEED = 0.1
GAP_TO_INFLATION = 0.3
OIL_TO_INFLATION = 2.0  # points of inflation when the oil price rises by about 170%
DEBT_TO_INTEREST = 0.04  # points of real interest per point of government debt/GDP
INTEREST_TO_INVESTMENT = 0.03  # part of investment lost per point of real interest
BUDGET_REACTION = 0.05  # points of budget tightening per point of extra debt/GDP
BANK_SHARE_OF_DEBT = 0.5  # banks' part of the government debt that is not owed abroad
DEFICIT_LIMIT_FADE = 0.9  # part of a start-year deficit above the safe level that is still possible a year later
SAFE_DEFICIT = 5.0  # current account deficit, % of GDP, that lenders abroad accept without question
RESERVE_SPEED = 0.3
MINIMUM_CONSUMPTION = 35.0  # % of GDP. Investment gives way first, down to half
LEAST_CONSUMPTION = 10.0  # below this, imports fill the gap
MOST_FDI = 15.0  # % of GDP. Far larger flows pass through financial centres and don't last
PHASE_IN = 5  # years over which scenario changes in spending are introduced


@lru_cache(maxsize=None)
def _typical(name):
    """The middle country's level"""
    return float(sources.peers(BY_NAME[name]).groupby("country").value.mean().median())


@lru_cache(maxsize=None)
def _us_inflation():
    return sources.country_series("USA")[0].inflation


class Economy:
    def __init__(self, data, start, settings, fixed_investment):
        v = data.values.loc[:start]
        self.data, self.now, self.settings, self.start = data, v.loc[start], settings, start
        self.guessed = []  # items without any data, for which a neutral value is used
        now = self.now
        self.fixed_start = fixed_investment
        self.share = {"fixed_investment": fixed_investment, "government_consumption": self._recent("government_consumption"),
                      "government_balance": self._recent("government_balance")}
        self.exports, self.imports = self._recent("exports"), self._recent("imports")
        self.slopes = {n: income_effect(BY_NAME[n])[1] for n in SECTORS + JOBS + ["private_credit", "broad_money"]}
        self.finance = 1.0
        self.years = 0  # since the start
        self.gdp0 = float(now.gdp_nominal if pd.notna(now.gdp_nominal) else now.gdp_real)
        self.inflation = float(np.clip(data.usual_level("inflation", start, 10, "median"), -2, 60))
        us = _us_inflation().loc[start - 4:start].dropna()
        self.us_inflation = float(us.mean()) if len(us) else US_LONG_RUN_INFLATION
        # US$ amounts are converted at the rate implied by GDP in both currencies. The official rate can be far off, or in an older currency
        self.has_dollars = pd.notna(now.gdp_nominal) and pd.notna(now.gdp_usd)
        self.exchange = float(now.gdp_nominal / now.gdp_usd) if self.has_dollars else self._neutral("gdp_usd", 1.0)
        real = (v.lending_rate - v.inflation).loc[start - 9:start].median()
        if data.quality.at[start, "lending_rate"] == "user":
            real = now.lending_rate - self.inflation
        self.real_rate0 = float(np.clip(real, 0, 10))

        # start-year imbalances in the published data: kept visible and faded out
        self.discrepancy = 100 - (now.household_consumption + now.government_consumption + now.gross_investment + now.exports - now.imports)
        self.inventories = now.gross_investment - now.fixed_investment
        self.remittances, self.fdi = self._recent("remittances"), float(np.clip(self._recent("fdi"), -MOST_FDI, MOST_FDI))

        dollars = 100 * self.exchange / self.gdp0  # turns US$ into % of GDP
        debt = self._dollars("external_debt") * self.exchange
        self.foreign_debt = debt
        self.reserves = self._dollars("reserves") * self.exchange
        self.foreign_assets = 0.0  # held by households and firms, counted from the start year
        self.foreign_firms = 0.0  # foreign-owned business investment, counted from the start year
        income = self._dollars("net_primary_income") * dollars
        self.foreign_rate = float(np.clip(-income / (debt / self.gdp0 * 100), 0.01, 0.08)) if debt > 0 and income < 0 else 0.04
        self.other_income = income + self.foreign_rate * debt / self.gdp0 * 100
        balance = now.exports - now.imports + self.remittances + income
        self.unrecorded = float(now.current_account - balance)
        # wages earned abroad can be in both remittances and foreign income. Then the published parts add up to too much
        twice = min(self.remittances, max(self.other_income, 0), max(-self.unrecorded, 0))
        self.other_income -= twice
        self.unrecorded += twice
        self.last_current_account = float(now.current_account) - self.unrecorded
        self.deficit_limit = max(SAFE_DEFICIT, -float(now.current_account))
        self.reserve_ratio = self.reserves / max(now.imports / 100 * self.gdp0, 1e-9)

        self.debt = now.government_debt / 100 * self.gdp0
        self.debt_ratio0 = float(now.government_debt)
        self.revenue0, self.balance0 = float(now.government_revenue), float(now.government_balance)
        interest = now.interest_payments / 100 * now.government_revenue
        self.government_rate = float(np.clip(100 * interest / max(self.debt_ratio0, 1), 0, 25))
        self.primary0 = self.balance0 + self.government_rate * self.debt_ratio0 / 100
        public = self._dollars("public_external_debt", quiet=True) * self.exchange
        self.public_part = min(public, self.debt) / debt if debt > 0 else 0.0
        self.income0 = float(now.gdp_per_head)
        self.last_gdp = self.gdp0
        self.real_rate = self.real_rate0

    def _neutral(self, name, value):
        self.guessed.append(name)
        return value

    def _recent(self, name):
        return self.data.usual_level(name, self.start)

    def _dollars(self, name, quiet=False):
        value = self.now[name]
        if pd.notna(value) and self.has_dollars:
            return float(value)
        return 0.0 if quiet else self._neutral(name, 0.0)

    def _moves_with_income(self, name, income):
        v = BY_NAME[name]
        return _from_scale(v, _to_scale(v, self.now[name]) + self.slopes[name] * np.log(income / self.income0))

    def _sectors(self, income):
        row = {}
        for names in (SECTORS, JOBS):
            new = {n: self._moves_with_income(n, income) for n in names} if self.settings.sectors else {n: float(self.now[n]) for n in names}
            total = sum(self.now[n] for n in names) / sum(new.values())
            row.update({n: x * total for n, x in new.items()})
        return row

    def first_year(self, given_investment=None):
        """The start year, exactly as published"""
        now = self.now
        self.fixed = self.fixed_start if given_investment is None else given_investment
        row = dict(fixed_investment=now.fixed_investment, inventories=self.inventories, government_consumption=now.government_consumption, exports=now.exports,
                   imports=now.imports, household_consumption=now.household_consumption, discrepancy=self.discrepancy,
                   inflation=now.inflation, lending_rate=now.lending_rate, remittances=now.remittances,
                   foreign_income=now.current_account - (now.exports - now.imports + now.remittances) - self.unrecorded, unrecorded=self.unrecorded,
                   current_account=now.current_account, fdi=now.fdi, government_revenue=self.revenue0, government_interest=self.primary0 - self.balance0,
                   other_government_spending=self.revenue0 - self.primary0 - now.government_consumption, government_balance=self.balance0,
                   private_credit=now.private_credit, broad_money=now.broad_money, **self._sectors(self.income0))
        row.update(foreign_borrowing=np.nan, reserve_change=np.nan, foreign_asset_change=np.nan, revaluation=np.nan)
        return self._finish(row, self.gdp0)

    def next_year(self, real_growth, income, gap=0.0, oil_change=0.0, given_investment=None, higher_rate=0.0):
        """One year of the whole economy. real_growth is this year's output divided by last year's. higher_rate: points on top of the normal policy rate"""
        s, now = self.settings, self.now
        # prices
        self.inflation += s.inflation_speed * (s.long_run_inflation - self.inflation)
        inflation = self.inflation + GAP_TO_INFLATION * 100 * gap + OIL_TO_INFLATION * oil_change
        self.us_inflation += US_INFLATION_SPEED * (US_LONG_RUN_INFLATION - self.us_inflation)
        gdp = self.last_gdp * real_growth * (1 + inflation / 100)
        percent = 100 / gdp

        # stocks owed in foreign currency change value with the exchange rate
        change = (1 + inflation / 100) / (1 + self.us_inflation / 100) - 1
        self.exchange *= 1 + change
        revaluation = change * (self.reserves + self.foreign_assets - self.foreign_debt)  # gain for the whole country
        public_revaluation = change * min(self.public_part * self.foreign_debt, max(self.debt, 0))
        self.foreign_debt *= 1 + change
        self.reserves *= 1 + change
        self.foreign_assets *= 1 + change
        opening_debt = self.debt
        self.debt += public_revaluation

        # interest rates: more government debt makes borrowing dearer
        debt_ratio = opening_debt * percent
        self.real_rate = self.real_rate0 + DEBT_TO_INTEREST * (debt_ratio - self.debt_ratio0)
        lending_rate = max(self.real_rate + inflation + PASS_THROUGH * higher_rate, 0)
        self.government_rate += 0.15 * (max(lending_rate - 2, 0) - self.government_rate)

        # spending
        self.years += 1
        phase = min(self.years / PHASE_IN, 1)
        if s.shares_move:
            for name, speed in (("fixed_investment", s.investment_speed), ("government_consumption", s.government_speed), ("government_balance", s.budget_speed)):
                self.share[name] += speed * (_typical(name) - self.share[name])
            correction = TRADE_GAP_SPEED * self.last_current_account / 2
            self.exports = max(self.exports * (1 + s.trade_growth) - correction, 0)
            self.imports = max(self.imports * (1 + s.trade_growth) + correction, 0)
        fixed = max(self.share["fixed_investment"] + phase * s.investment_change, 0)
        government = max(self.share["government_consumption"] + phase * s.government_change + s.extra_spending, 0)
        exports, imports = self.exports, self.imports
        if s.interest_affects_investment:
            fixed *= float(np.clip(1 - INTEREST_TO_INVESTMENT * (self.real_rate - self.real_rate0), 0.5, 1.2))
        if given_investment is not None:
            fixed = given_investment
        self.inventories *= FADE
        self.discrepancy *= FADE
        self.unrecorded *= FADE

        # foreign payments: a deficit that lenders won't accept forces imports down and exports up
        foreign_income = self.other_income - self.foreign_rate * self.foreign_debt * percent
        rest = self.remittances + foreign_income + self.unrecorded
        self.deficit_limit = SAFE_DEFICIT + DEFICIT_LIMIT_FADE * (self.deficit_limit - SAFE_DEFICIT)
        excess = max(-(exports - imports + rest) - self.deficit_limit, 0)
        imports, exports = max(imports - excess / 2, 0), exports + excess / 2
        consumption = 100 - fixed - self.inventories - government - exports + imports - self.discrepancy
        if consumption < MINIMUM_CONSUMPTION and given_investment is None:
            fixed -= min(MINIMUM_CONSUMPTION - consumption, fixed / 2)
            consumption = 100 - fixed - self.inventories - government - exports + imports - self.discrepancy
        if consumption < LEAST_CONSUMPTION and given_investment is None:
            imports += LEAST_CONSUMPTION - consumption
            consumption = LEAST_CONSUMPTION
        current_account = exports - imports + rest
        self.last_current_account = current_account - self.unrecorded

        # how the rest of the world is paid
        target = self.reserve_ratio * imports / 100 * gdp
        reserve_change = RESERVE_SPEED * (target - self.reserves)
        needed = -current_account / 100 * gdp - self.fdi / 100 * gdp + reserve_change
        from_assets = min(max(needed, 0), self.foreign_assets)
        borrowing = max(needed - from_assets, -self.foreign_debt)
        asset_change = borrowing - needed
        self.foreign_debt += borrowing
        self.reserves += reserve_change
        self.foreign_assets += asset_change
        self.foreign_firms += self.fdi / 100 * gdp

        # government budget: tightens as debt rises. Revenue and other spending each take half of the change
        interest = self.government_rate / 100 * opening_debt * percent
        balance = self.share["government_balance"] + phase * s.budget_change - s.extra_spending + BUDGET_REACTION * (debt_ratio - self.debt_ratio0)
        change_needed = (government + interest + balance) - (now.government_consumption + self.primary0)
        revenue = self.revenue0 + change_needed / 2
        other = revenue - government - interest - balance
        self.debt -= balance / 100 * gdp

        self.fixed, self.last_gdp = fixed, gdp
        self.finance *= 1 + s.finance_growth
        row = dict(fixed_investment=fixed, inventories=self.inventories, government_consumption=government, exports=exports, imports=imports,
                   household_consumption=consumption, discrepancy=self.discrepancy, inflation=inflation, lending_rate=lending_rate,
                   remittances=self.remittances, foreign_income=foreign_income, unrecorded=self.unrecorded, current_account=current_account, fdi=self.fdi,
                   government_revenue=revenue, government_interest=interest, other_government_spending=other, government_balance=balance,
                   private_credit=self._moves_with_income("private_credit", income) * self.finance, broad_money=self._moves_with_income("broad_money", income) * self.finance,
                   foreign_borrowing=borrowing * percent, reserve_change=reserve_change * percent, foreign_asset_change=asset_change * percent,
                   revaluation=revaluation * percent, **self._sectors(income))
        return self._finish(row, gdp)

    def _finish(self, row, gdp):
        """Add what everyone owns and owes at the end of the year, in % of GDP"""
        percent = 100 / gdp
        debt = self.debt * percent
        abroad = min(self.public_part * self.foreign_debt * percent, max(debt, 0))
        at_banks = BANK_SHARE_OF_DEBT * (debt - abroad)
        row.update(gdp_nominal=gdp, exchange_rate=self.exchange, government_debt=debt, debt_owed_abroad=abroad, debt_owed_to_banks=at_banks,
                   debt_owed_to_households=debt - abroad - at_banks, external_debt=self.foreign_debt * percent, reserves=self.reserves * percent,
                   private_foreign_assets=self.foreign_assets * percent, foreign_firms=self.foreign_firms * percent,
                   gross_savings=row["fixed_investment"] + row["inventories"] + row["discrepancy"] + row["current_account"] - row["unrecorded"])
        row["other_bank_funds"] = row["private_credit"] + at_banks + row["reserves"] - row["broad_money"]
        return row


def balance_sheets(row):
    """Who owns and owes what in one year, in % of GDP. Every line adds up to zero: one side's debt is the other side's asset"""
    r = row
    private_foreign_debt = r.external_debt - r.debt_owed_abroad
    lines = {
        "Bank loans": (-r.private_credit, 0, r.private_credit, 0),
        "Money and deposits": (r.broad_money, 0, -r.broad_money, 0),
        "Other bank funds": (r.other_bank_funds, 0, -r.other_bank_funds, 0),
        "Government debt": (r.debt_owed_to_households, -r.government_debt, r.debt_owed_to_banks, r.debt_owed_abroad),
        "Private debt abroad": (-private_foreign_debt, 0, 0, private_foreign_debt),
        "Foreign reserves": (0, 0, r.reserves, -r.reserves),
        "Private assets abroad": (r.private_foreign_assets, 0, 0, -r.private_foreign_assets),
        "Foreign-owned firms": (-r.foreign_firms, 0, 0, r.foreign_firms),
    }
    return pd.DataFrame.from_dict(lines, orient="index", columns=["Households and firms", "Government", "Banks", "Rest of world"])


def check_accounts(table):
    """The largest imbalance in any year for each accounting rule, in % of GDP. All should be zero"""
    t = table
    size = t.gdp_nominal
    before = t.shift(1)

    def flow(column):  # change in a stock, in % of this year's GDP
        return t[column] - before[column] * before.gdp_nominal / size

    sheets = {year: balance_sheets(row) for year, row in t.iterrows()}
    country_wealth = t.reserves + t.private_foreign_assets - t.external_debt - t.foreign_firms
    results = {
        "GDP = consumption + investment + government + exports - imports": t.household_consumption + t.fixed_investment + t.inventories
        + t.government_consumption + t.exports - t.imports + t.discrepancy - 100,
        "Current account is fully paid for": t.current_account + t.fdi + t.foreign_borrowing - t.reserve_change - t.foreign_asset_change,
        "Country's wealth abroad changes by the current account": country_wealth - country_wealth.shift(1) * before.gdp_nominal / size - t.current_account - t.revaluation,
        "Government debt changes by the budget balance": flow("government_debt") + t.government_balance - _public_revaluation(t),
        "Every debt has a lender": pd.Series({y: s.sum(axis=1).abs().max() for y, s in sheets.items()}),
        "Banks' assets equal what they owe": pd.Series({y: s["Banks"].sum() for y, s in sheets.items()}),
    }
    return pd.Series({name: float(x.abs().max()) for name, x in results.items()})


def _public_revaluation(t):
    before = t.shift(1)
    change = t.exchange_rate / before.exchange_rate - 1
    return change * before.debt_owed_abroad * before.gdp_nominal / t.gdp_nominal
