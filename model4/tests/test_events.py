"""Tests for events that start and stop: debt trouble, corruption, trade events, infrastructure and limits to growth. They never go online."""
import numpy as np
import pandas as pd
import pytest

from model4.calibration import events as evidence
from model4.data import DataError, load_country, sources
from model4.engine import check_accounts, simulate
from model4.engine.debt import LEVELS, default_risk, level
from model4.engine.events import Plan, energy_loss
from model4.engine.policy import DEFAULT, SANCTIONS
from model4.forecast import PRESETS, Scenario, forecast
from model4.forecast.past_errors import FORECAST
from model4.forecast.scenarios import EVENTS, LIMITS, NAMES, TESTED, apply, outside_path, preset


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a test tried to go online")
    monkeypatch.setattr(sources, "_download", fail)


def engine(code, years=10, when=(), **changes):
    data = load_country(code)
    start = data.last_data_year
    scenario = Scenario(**changes, timing=tuple((n, start + a, None if b is None else start + b) for n, a, b in when)).used().check(start, start + years)
    return simulate(data, start, start + years, apply(scenario, FORECAST), outside=outside_path(scenario, data, start, years))


def gap(code, column="gdp_real", **changes):
    new, old = engine(code, **changes)[column], engine(code)[column]
    return (100 * (new / old - 1) if column == "gdp_real" else new - old).to_numpy()


# ---------- start and end years
@pytest.mark.parametrize("name", [n for n in NAMES if n != "management"])  # that only works on infrastructure that was sold
def test_nothing_happens_before_the_first_year(name):
    size = {"world": -3, "oil": 50, "spending": 2, "sanctions": 1, "energy_saving": 2, "schooling": 100}.get(name, 5)
    others = {"energy": 20} if name == "energy_saving" else {}
    old, new = engine("PAK", **others), engine("PAK", when=((name, 4, None),), **others, **{name: size})
    pd.testing.assert_frame_equal(old.iloc[:4], new.iloc[:4])
    assert not np.allclose(old.iloc[4:].fillna(0), new.iloc[4:].fillna(0))


def test_a_change_from_the_first_year_to_the_end_is_the_usual_one():
    for name, size in (("spending", 2), ("investment", 5), ("trade", 3), ("oil", 50), ("rate", 1), ("productivity", 1), ("schooling", 50)):
        pd.testing.assert_frame_equal(engine("IND", **{name: size}), engine("IND", when=((name, 1, None),), **{name: size}))
    pd.testing.assert_frame_equal(engine("IND", world=-3), engine("IND", when=(("world", 1, 2),), world=-3))  # a slump of two years


def test_changes_end():
    spending = gap("USA", "government_consumption", when=(("spending", 3, 5),), spending=2)
    assert spending == pytest.approx([0, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0], abs=1e-9)
    path = gap("USA", when=(("spending", 3, 5),), spending=2)
    assert path[3] > 1.5 and path[6] < -0.5  # stopping works like a cut
    invested = gap("USA", "fixed_investment", when=(("investment", 1, 3),), investment=5)
    assert invested[:7] == pytest.approx([0, 1, 2, 3, 2, 1, 0], abs=1e-6)
    faster = gap("USA", when=(("productivity", 1, 3),), productivity=1)
    assert faster[3] == pytest.approx(3, abs=0.2) and faster[-1] == pytest.approx(3, abs=0.7)


@pytest.mark.parametrize("name, size", [("productivity", 1), ("schooling", 100)])
def test_a_change_works_the_same_whenever_it_starts(name, size):
    for code in ("USA", "PAK", "IND"):
        now, later = gap(code, **{name: size}), gap(code, when=((name, 4, None),), **{name: size})
        assert (np.diff(now) > 0).all() and now[1:8] == pytest.approx(later[4:], rel=0.35, abs=0.1)


def test_wrong_years_are_refused():
    for timing in ((("spending", 2020, None),), (("spending", 2040, None),), (("spending", 2030, 2028),), (("nothing", 2030, None),), (("rate", 2028, None), ("rate", 2029, None))):
        with pytest.raises(DataError):
            Scenario(spending=1, rate=1, timing=timing).check(2025, 2035)


# ---------- all events
@pytest.mark.parametrize("code", ["IND", "PAK", "LKA", "NGA", "SAU", "TUV", "SOM", "ZWE"])
def test_accounts_balance_and_nothing_breaks(code):
    has_debt = np.isfinite(engine(code).default_risk.iloc[0])
    for name in EVENTS:
        if name in ("loan_cost", "default", "relief", "seizure") and not has_debt:
            continue
        for size in {x for x in LIMITS[name] if x}:
            extra = {"energy_saving": {"energy": 50}, "management": {"sale": 100}}.get(name, {})
            table = engine(code, **{name: size}, **extra)
            assert check_accounts(table).max() < 1e-6, name
            assert np.isfinite(table.gdp_real).all() and (table.gdp_real > 0).all() and (table.exports >= 0).all() and (table.lending_rate >= 0).all()


@pytest.mark.parametrize("code", ["PAK", "LKA", "ZWE"])
def test_everything_at_once(code):
    table = engine(code, loan_cost=15, default=60, relief=30, leak=80, sanctions=3, dumping=30, dumping_farming=30, sale=40, lease=30, seizure=30, management=-50, energy=50, resources=100, spending=-4, rate=5)
    assert check_accounts(table).max() < 1e-6 and table[["agriculture", "industry", "services", "household_consumption"]].min().min() >= 0
    assert (table.gdp_real > 0).all() and table.default_risk.between(0, 100).all()


def test_ready_made_events_run_and_short_forecasts_leave_out_what_comes_later():
    for name in PRESETS:
        preset(name, 2025, 10).check(2025, 2035)
        preset(name, 2025, 1).used().check(2025, 2026)
    assert preset("debt-crisis", 2025, 2).default == 0 and preset("debt-crisis", 2025, 10).default == 40
    assert set(TESTED) <= set(NAMES)


# ---------- debt
def test_risk_moves_the_right_way():
    middle = default_risk(20, 4, 3)
    assert default_risk(40, 4, 3) > middle > default_risk(10, 4, 3) and default_risk(20, 1, 3) > middle > default_risk(20, 4, 8)
    assert np.isnan(default_risk(np.nan, 4, 3)) and 0 < default_risk(1e9, 0, -90) < 100
    assert [level(x) for x in (1, 7, 60)] == ["low", "raised", "high"] and [t for t, _ in LEVELS][:2] == [5, 12]


def test_risk_knows_countries_that_got_into_trouble():
    def risk(code, year):
        return simulate(load_country(code, until=year), year, year + 1).default_risk.iloc[0]
    assert risk("LKA", 2021) > 12 and risk("ARG", 2000) > 12 and risk("IND", 2021) < 5
    assert np.isnan(risk("USA", 2021))


def test_a_default():
    path = gap("PAK", default=40)
    assert path.min() == pytest.approx(DEFAULT.size, abs=0.8) and abs(path[-1]) < abs(path.min()) * 0.6
    new, old = engine("PAK", default=40), engine("PAK")
    assert new.debt_cancelled.iloc[1] > 1 and new.external_debt.iloc[1] < old.external_debt.iloc[1] and new.government_debt.iloc[1] < old.government_debt.iloc[1]
    assert (new.fixed_investment - old.fixed_investment).min() == pytest.approx(-2.7, abs=0.3)
    assert new.current_account.iloc[1:4].min() > -0.01  # nobody lends
    assert np.abs(gap("PAK", relief=40)).max() < 1e-9  # agreed relief costs no growth


def test_nervous_lenders_start_a_spiral():
    new, old = engine("PAK", loan_cost=5), engine("PAK")
    assert new.external_debt.iloc[-1] > old.external_debt.iloc[-1] and new.debt_payments.iloc[-1] > old.debt_payments.iloc[-1]
    assert new.default_risk.iloc[-1] > old.default_risk.iloc[-1] and new.gdp_real.iloc[-1] < old.gdp_real.iloc[-1]


def test_countries_without_debt_figures_get_a_clear_message():
    for name in ("default", "relief", "seizure", "loan_cost"):
        with pytest.raises(DataError, match="foreign debt"):
            engine("USA", **{name: 5})


# ---------- corruption and infrastructure
def test_lost_investment_builds_nothing():
    new, old = engine("NGA", leak=40), engine("NGA")
    assert (new.fixed_investment - old.fixed_investment).abs().max() < 1e-6 and new.capital.iloc[-1] < old.capital.iloc[-1]
    assert new.investment_lost.iloc[-1] == pytest.approx(0.1 * new.fixed_investment.iloc[-1], rel=0.01) and (old.investment_lost == 0).all()
    assert gap("NGA", leak=-20)[-1] > 0


def test_infrastructure_deals():
    old, sale, lease, taken = engine("IND"), engine("IND", sale=30), engine("IND", lease=30), engine("PAK", seizure=10)
    paid = sale.infrastructure_sold.iloc[1]
    assert paid > lease.infrastructure_sold.iloc[1] > 1 and old.government_debt.iloc[1] - sale.government_debt.iloc[1] == pytest.approx(paid, abs=0.01)
    assert (sale.foreign_income < old.foreign_income).iloc[1:].all() and sale.foreign_firms.iloc[1] > old.foreign_firms.iloc[1]
    assert np.abs(gap("IND", sale=30)).max() < 1e-9 and gap("IND", sale=30, management=20)[-1] > 0 > gap("IND", sale=30, management=-20)[-1]
    before = engine("PAK")
    assert taken.debt_swapped.iloc[1] == pytest.approx(before.external_debt.iloc[1] - taken.external_debt.iloc[1], abs=0.15)
    with pytest.raises(DataError):
        engine("IND", sale=60, lease=60)


# ---------- trade
def test_sanctions_last_and_leave_a_mark():
    path = gap("IND", when=(("sanctions", 1, 4),), sanctions=1)
    assert path[2:5] == pytest.approx([SANCTIONS.size] * 3, abs=0.3) and path[6] < -2.4 and path[-1] > path[4] / 2
    new, old = engine("IND", sanctions=1), engine("IND")
    assert (new.exports < old.exports).iloc[1:].all() and (new.fdi < old.fdi).iloc[1:].all() and new.frozen_reserves.iloc[2] > 0


def test_trade_agreement_changes_trade_only():
    new, old = engine("IND", agreement=20), engine("IND")
    assert (new.exports + new.imports).iloc[-1] / (old.exports + old.imports).iloc[-1] == pytest.approx(1.2, abs=0.02)
    assert np.abs(gap("IND", agreement=20)).max() < 1e-9


def test_dumping_hurts_one_sector_and_lowers_prices_once():
    new, old = engine("IND", dumping=10), engine("IND")
    change = new - old
    assert change.industry.iloc[1] < -1 and change.services.iloc[1] > 0 and change.imports.iloc[1] > 1 and change.gdp_real.iloc[1] < 0
    assert change.inflation.iloc[1] < -0.2 and abs(change.inflation.iloc[3]) < 0.05


# ---------- limits to growth
def test_shortages():
    assert energy_loss(0) == 0 and energy_loss(0.4) > 2.5 * energy_loss(0.2) > 0
    assert gap("IND", energy=30)[-1] < gap("IND", energy=30, energy_saving=2)[-1] < 0
    assert gap("IND", energy=10, energy_saving=5)[-1] == pytest.approx(0, abs=1e-9)  # technology only makes up for a shortage
    assert gap("SAU", resources=50)[-1] < 5 * gap("PAK", resources=50)[-1] < 0


def test_plan():
    plan = Plan({"spending": 1, "sale": 0}, (("spending", 2003, 2004), ("world", 2001, None)), 2000, 6)
    assert plan.on("spending").tolist() == [False, False, False, True, True, False, False] and plan.on("world").sum() == 6
    assert plan.ramp("spending", 5).tolist() == [0, 0, 0, 0.2, 0.4, 0.2, 0] and not plan.happens("sale", 1)


def test_the_other_models_get_the_same_effect():
    start = load_country("PAK").last_data_year
    changed = Scenario(default=40, timing=(("default", start + 2, None),))
    normal, new = (forecast("PAK", models=["boosted"], runs=20, scenario=s) for s in (Scenario(), changed))
    found = (100 * (new.table.gdp_real / normal.table.gdp_real - 1)).to_numpy()
    assert found == pytest.approx(gap("PAK", when=(("default", 2, None),), default=40), abs=0.05) and np.abs(found[:2]).max() < 1e-9


# ---------- the evidence
def test_reading_the_default_file(tmp_path):
    pytest.importorskip("openpyxl")
    names = ["k2", "k3", "DEBT_COUNTRY", "GROUP", "DEBT_YEAR", "DEBT_FC_BANK_LOANS_2026", "DEBT_FC_BONDS_2026"]
    rows = [["TERMS"] + [None] * 6, names, ["AR_2001", "ARG_2001", "Argentina", "EME", 2001, 5, 80.5], ["AR_2002", "ARG_2002", "Argentina", "EME", 2002, None, 90]]
    pd.DataFrame(rows).to_excel(tmp_path / "d.xlsx", sheet_name="Debt_2026.csv", header=False, index=False)
    assert evidence.read_defaults(tmp_path / "d.xlsx").to_dict() == {("ARG", 2001): 85.5, ("ARG", 2002): 90}


def test_a_default_starts_once():
    index = pd.MultiIndex.from_product([["PAK"], range(1990, 2002)], names=["country", "year"])
    panel = pd.DataFrame({"gdp_real": 100.0, "gdp_usd": 1e9, "exports": 20.0, "imports": 20.0, "fixed_investment": 20.0, "reserves": 1e8}, index)
    amount = pd.Series(0.0, index, name="amount")
    amount.loc[[("PAK", y) for y in (1995, 1996, 1998)]] = 20.0  # US$ millions = 2% of GDP
    cases = evidence.default_cases(panel, amount)
    assert cases.starts[cases.starts > 0].index.tolist() == [("PAK", 1995)] and cases.soon.loc["PAK"].loc[1992:1994].tolist() == [1, 1, 1]
