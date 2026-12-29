"""Money must balance, luck must be repeatable, and firms and people must stay within what is possible."""
import numpy as np
import pytest

from model5.economy import Economy, Settings
from model5.experiments import CHANGES, WARM_UP, fail_bank, one_run, yearly

SMALL = Settings(households=300, firms=30)


@pytest.fixture(scope="module")
def economy():
    e = Economy(SMALL, 1)
    worst = 0.0
    for _ in range(72):
        e.step()
        worst = max(worst, e.leak())
    e.worst = worst
    return e


def test_money_balances_every_month(economy):
    assert economy.worst < 1e-9


def test_the_same_seed_gives_the_same_result(economy):
    again, other = Economy(SMALL, 1), Economy(SMALL, 2)
    for _ in range(72):
        again.step(), other.step()
    assert again.rows == economy.rows
    assert other.rows != economy.rows


def test_people_and_firms_stay_possible(economy):
    assert all(p.money >= -1e-9 for p in economy.people)
    assert all(f.price > 0 and f.loan >= -1e-9 and f.capital >= 0 for f in economy.companies)
    assert sum(len(f.workers) for f in economy.companies) <= len(economy.people)
    rows = np.array(economy.rows)
    assert np.isfinite(rows).all() and (rows[:, 0] > 0).all() and ((0 <= rows[:, 2]) & (rows[:, 2] <= 1)).all()


@pytest.mark.parametrize("settings", [
    Settings(households=300, firms=30, growth=-4, people=5), Settings(households=300, firms=30, growth=4, people=-2, target=0),
    Settings(households=300, firms=30, target=30, normal=0.25), Settings(households=300, firms=30, debt=1.5, government=0.30, normal=0.02),
    Settings(households=300, firms=30, debt=0.1, government=0.06), Settings(households=60, firms=6)])
def test_extreme_countries_still_balance(settings):
    e = Economy(settings, 3)
    for _ in range(60):
        e.step()
    assert e.leak() < 1e-9 and np.isfinite(np.array(e.rows)).all()


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("end", [3, 4])
def test_the_largest_changes_still_balance(change, end):
    values, unequal, leak = one_run((SMALL, 5, change, CHANGES[change][end], 3))
    assert leak < 1e-9 and np.isfinite(values).all() and 0 <= unequal <= 100


def test_a_change_does_nothing_before_it_starts():
    base, new = one_run((SMALL, 4, None, 0.0, 2))[0], one_run((SMALL, 4, "rate", 3.0, 2))[0]
    assert (base[0] == new[0]).all() and (base[1] != new[1]).any()


def test_a_bank_failure_takes_firms_and_loans_with_it(economy):
    e = Economy(SMALL, 6)
    for _ in range(WARM_UP):
        e.step()
    loans = sum(f.loan for f in e.companies)
    fail_bank(e, 6)
    assert sum(f.loan for f in e.companies) < loans and e.leak() < 1e-9
    e.step()
    assert e.leak() < 1e-9


def test_yearly_results_use_the_year_before():
    rows = np.ones((36, 10))
    rows[12:24, 0], rows[24:, 0] = 1.1, 1.21
    y = yearly(rows, 100)
    assert y[:, 0] == pytest.approx([100, 110]) and y[:, 1] == pytest.approx([10, 10])
