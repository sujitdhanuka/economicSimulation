"""The agents and what they do each month.

Everyone holds money as deposits at the one bank. Every payment takes from one deposit and adds to another, so nothing can leak:
    loans to firms + government debt = deposits of households + deposits of firms + the bank's own capital
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import exp
from operator import attrgetter

import mesa


@dataclass(frozen=True)
class Settings:
    households: int = 1000
    firms: int = 100
    # the country
    growth: float = 1.5  # productivity growth, % a year
    people: float = 0.0  # growth of the workforce, % a year. Output is scaled by it; the number of agents stays the same
    target: float = 2.0  # inflation the central bank aims for, %
    government: float = 0.18  # what the government buys, part of normal output
    debt: float = 0.6  # government debt at the start, part of yearly output
    normal: float = 0.06  # part of the workers without a job in normal times
    # behaviour
    price_speed: float = 0.057  # largest change of a firm's profit margin when it revises prices
    scarcity: float = 0.3  # how strongly prices react to goods running short or piling up
    rivals: float = 2.7  # how strongly firms follow the prices of others
    revise: float = 0.39  # chance each month that a firm revises its price
    wage_speed: float = 0.026  # largest monthly rise in wages at a firm that can't find workers
    slack: float = 0.69  # how much unemployment slows wage growth
    expect: float = 0.57  # how far wages follow recent inflation instead of the central bank's target
    learn: float = 0.26  # how fast firms change their expected sales
    fire: float = 0.6  # part of the workers no longer needed who lose their job each month
    search: int = 4  # firms that a buyer or job seeker looks at
    habit: float = 0.06  # how fast households get used to a new income
    spend_income: float = 0.88  # part of usual income that households spend. balanced() finds the value that suits a country
    spend_wealth: float = 0.045  # part of their savings that they spend each month
    rate_saving: float = 0.79  # how much more households save when interest rates are high
    rate_investment: float = 3.5  # how much less firms invest then
    luck: float = 0.0091  # monthly ups and downs in each firm's productivity
    build: float = 85.0  # months that firms take to close a gap in their capital
    catch_up: float = 0.013  # part of the lead or lag in productivity that a firm loses each month
    pay_gap: float = 0.62  # differences in skill and pay between people
    leverage: float = 0.65  # most debt a firm can have, part of what it owns


CAPITAL = 24.0  # months of output that the capital stock is worth
WEAR = 0.006  # of capital, a month
USUAL_MARGIN, MARGIN = 1.5, (1.1, 2.4)  # price / labour cost, and its limits
STOCK = 0.5  # goods in stock that firms aim for, months of sales
REPAY = 0.01  # of a loan, a month
SPREAD = 2.5  # points between the policy rate and loans
NORMAL_REAL = 1.0  # real policy rate in normal times, %
BENEFIT = 0.5  # of the average wage after tax
CUSHION = 0.08  # the bank's capital, part of its loans, below which it stops lending more
OWNERS = 0.1  # part of households who own the firms and the bank


price_of = attrgetter("price")


class Household(mesa.Agent):
    def __init__(self, model, money):
        super().__init__(model)
        self.money, self.firm, self.income, self.usual, self.usual_firm = money, None, 0.0, 0.0, None
        self.skill = model.skills()  # output and pay, compared with the average worker
        self.spends = model.random.uniform(0.2, 1.8)  # how fast savings are spent: some people are patient, others aren't

    def look_for_work(self):
        model = self.model
        if self.firm is not None and model.random.random() > 0.03:
            return  # most people with a job don't look for another
        best, wage = None, self.firm.wage * 1.03 if self.firm is not None else 0.0
        for firm in model.some(model.hiring):
            if firm.vacancies > 0 and firm.wage > wage:
                best, wage = firm, firm.wage
        if best is not None:
            if self.firm is not None:
                self.firm.workers.remove(self)
            best.hire(self)

    def shop(self):
        model, s = self.model, self.model.settings
        self.usual = self.usual * (1 + (s.growth + model.target) / 1200) + s.habit * (self.income - self.usual)  # people expect the usual rise
        budget = min(s.spend_income * model.thrift * self.usual + s.spend_wealth * self.spends * self.money, self.money)
        self.income = 0.0
        if budget > 0:
            self.usual_firm = model.buy(self, budget, 4, self.usual_firm)


class Firm(mesa.Agent):
    def __init__(self, model, productivity, wage, margin, sales, owner):
        super().__init__(model)
        self.productivity, self.wage, self.margin, self.owner = productivity, wage, margin, owner
        self.price = margin * wage / productivity
        self.expected = self.wanted = sales  # goods a month
        self.stock, self.capital = STOCK * sales, CAPITAL * sales * 1.15  # stock: goods ready to sell. capital: in goods
        self.money = self.loan = 0.0
        self.workers, self.vacancies, self.unfilled, self.earned, self.costs, self.invest, self.age = [], 0, 0, 0.0, 0.0, 0.0, 0

    def hire(self, person):
        person.firm = self
        self.workers.append(person)
        self.vacancies -= 1

    def power(self):
        return sum([p.skill for p in self.workers])

    def worth(self):
        return self.capital * self.model.price + self.stock * self.price + self.money - self.loan

    def plan(self):
        """Expect sales, set the price and wage, and decide how many workers and how much new capital are needed"""
        model, s, chance = self.model, self.model.settings, self.model.random.random
        self.age += 1
        self.expected = max(self.expected * (1 + s.growth / 1200) + s.learn * (self.wanted - self.expected), 0.0)
        self.productivity *= exp(s.growth / 1200 + s.luck * model.random.gauss(0, 1) - s.catch_up * (self.productivity / model.productivity - 1))
        if chance() < s.revise:
            # dearer when goods run short, cheaper when they pile up or rivals ask less, and back towards the usual margin
            short = min(max(1 - self.stock / (STOCK * self.expected + 1e-9), -1), 1)
            self.margin *= 1 + s.price_speed * (s.scarcity * short + s.rivals * (model.price / self.price - 1) + 4 * (USUAL_MARGIN / self.margin - 1))
            self.margin = min(max(self.margin, MARGIN[0]), MARGIN[1])
            self.price = self.margin * self.wage / self.productivity * model.dearer
        usual = (s.expect * model.inflation + (1 - s.expect) * model.target + s.growth) / 1200
        pull = s.wage_speed * chance() if self.unfilled > 0 else 0.0
        self.wage *= 1 + max(usual + pull - s.slack / 12 * (model.unemployment - s.normal), 0.0)  # wages are not cut
        target = max(self.expected + 0.3 * (STOCK * self.expected - self.stock), 0.0)
        target = min(target, self.capital / CAPITAL)
        need = target / self.productivity
        need = int(need) + (chance() < need - int(need))
        extra = len(self.workers) - need
        if extra > 0:
            leave = extra * s.fire
            for _ in range(int(leave) + (chance() < leave - int(leave))):
                self.workers.pop(model.random.randrange(len(self.workers))).firm = None
        self.vacancies = self.unfilled = max(need - len(self.workers), 0)
        gap = CAPITAL * self.expected * 1.15 - self.capital
        self.invest = max((WEAR + s.growth / 1200) * self.capital + gap / s.build, 0.0) * model.appetite

    def finance(self):
        """Borrow what is missing for wages and new capital, if the bank agrees"""
        model = self.model
        wages, investment = self.wage * self.power(), self.invest * model.price
        short = wages + investment - self.money
        if short > 0:
            room = model.settings.leverage * (self.worth() + self.loan) - self.loan
            given = min(short, max(room, 0.0)) if model.bank.lends else 0.0
            self.loan += given
            self.money += given
            model.bank.loans += given
            if self.money < wages:  # wages come first. People who can't be paid leave
                while self.workers and self.money < self.wage * self.power():
                    self.workers.pop().firm = None
            self.invest = min(self.invest, max(self.money - self.wage * self.power(), 0.0) / model.price)

    def produce(self):
        model, tax = self.model, self.model.state.tax
        power, net = self.power(), self.wage * (1 - tax)
        paid = self.wage * power
        self.money -= paid
        for person in self.workers:
            person.money += net * person.skill
            person.income += net * person.skill
        model.state.debt -= paid * tax
        made = self.productivity * power
        self.stock += made
        model.made += made
        self.costs, self.earned, self.wanted = paid, 0.0, 0.0
        self.unfilled = self.vacancies

    def buy_capital(self):
        if self.invest > 0:
            before = self.model.sold
            self.model.buy(self, min(self.invest * self.model.price, self.money), 4, None)
            self.capital += self.model.sold - before
            self.model.invested += self.model.sold - before
        self.capital *= 1 - WEAR

    def close_month(self):
        """Pay interest, repay, share out profits. Firms that can't pay go bankrupt"""
        model = self.model
        bank = model.bank
        interest = self.loan * model.loan_rate / 1200
        profit = self.earned - self.costs - interest
        due = interest + REPAY * self.loan
        if self.money < interest or self.worth() < 0:
            return self.fail()
        self.money -= interest
        bank.capital += interest
        back = min(due - interest, self.money)
        self.money -= back
        self.loan -= back
        bank.loans -= back
        if profit > 0:
            tax = profit * model.state.tax * 0.6
            tax = min(tax, self.money)
            self.money -= tax
            model.state.debt -= tax
            spare = self.money - 1.5 * self.costs
            share = min(0.6 * (profit - tax), max(spare, 0.0))
            if spare > 3 * self.costs:
                share += 0.1 * (spare - 3 * self.costs)
            self.money -= share
            self.owner.money += share
            self.owner.income += share

    def fail(self):
        """The bank takes the money that is left and writes off the rest. A new firm takes over the premises"""
        model, bank = self.model, self.model.bank
        paid = min(self.money, self.loan)
        self.money -= paid
        bank.loans -= self.loan
        bank.capital -= self.loan - paid
        model.failed += 1
        model.written_off += self.loan - paid
        self.loan, self.age = 0.0, 0
        for person in self.workers:
            person.firm = None
        self.workers = []
        self.capital *= 0.7
        self.owner = model.random.choice(model.owners)
        start = 0.3 * self.owner.money
        self.owner.money -= start
        self.money += start
        self.productivity, self.wage = model.productivity * model.random.uniform(0.9, 1.1), model.wage
        self.margin = model.margin
        self.price = self.margin * self.wage / self.productivity * model.dearer
        self.expected = self.wanted = max(0.5 * model.mean_sales, 0.01)


class Bank:
    def __init__(self, capital):
        self.capital, self.loans, self.lends = capital, 0.0, True


class State:
    def __init__(self, debt, tax):
        self.debt, self.tax, self.usual_tax, self.extra, self.tax_added = debt, tax, tax, 0.0, 0.0


class Economy(mesa.Model):
    """One run. The same settings and seed always give the same result"""

    def __init__(self, settings=Settings(), seed=0):
        super().__init__(rng=seed)
        s = self.settings = settings
        random = self.random
        self.month, self.price, self.productivity, self.wage, self.margin = 0, 1.0, 1.0, 1 / USUAL_MARGIN, USUAL_MARGIN
        self.target, self.inflation, self.unemployment = s.target, s.target, s.normal
        self.rate, self.rate_added, self.dearer, self.mood = self.target + NORMAL_REAL, 0.0, 1.0, 1.0
        self.loan_rate, self.thrift, self.appetite = self.rate + SPREAD, 1.0, 1.0
        self.made = self.sold = self.invested = self.written_off = 0.0
        self.failed, self.prices, self.closed_bank = 0, [], 0
        output = s.households * (1 - s.normal)  # goods a month
        self.mean_sales = output / s.firms
        wealth = [random.lognormvariate(0, 0.8) for _ in range(s.households)]
        scale = 5 * output / sum(wealth)
        self.people = [Household(self, w * scale) for w in wealth]
        self.owners = random.sample(self.people, max(int(OWNERS * s.households), 1))
        sizes = [random.lognormvariate(0, 0.6) for _ in range(s.firms)]
        self.companies = [Firm(self, random.uniform(0.9, 1.1), self.wage, self.margin, output * x / sum(sizes), random.choice(self.owners)) for x in sizes]
        for f in self.companies:
            f.loan = 0.3 * f.capital
            f.money = 1.5 * f.expected
        at_work = random.sample(self.people, int(output))
        places = random.choices(self.companies, [f.expected for f in self.companies], k=len(at_work))
        for person, firm in zip(at_work, places):
            person.firm = firm
            firm.workers.append(person)
        for person in self.people:
            person.usual = 0.55 * person.skill if person.firm else 0.3 * person.skill
        self.bank = Bank(0.0)
        self.bank.loans = sum(f.loan for f in self.companies)
        self.state = State(12 * s.debt * output, (s.government + 0.02 + s.debt * (NORMAL_REAL - s.growth) / 100) / 0.73)
        self.bank.capital = 0.15 * self.bank.loans
        # the rest of what the bank owes is spread over the households, so that everything adds up
        rest = self.bank.loans + self.state.debt - self.bank.capital - sum(f.money for f in self.companies)
        share = rest / sum(p.money for p in self.people)
        for p in self.people:
            p.money *= share
        self.start_debt = s.debt
        self.hiring, self.rows = [], []
        self.year_output, self.year_value = 12 * output, 12 * output

    def skills(self):
        return self.random.lognormvariate(-0.5 * self.settings.pay_gap ** 2, self.settings.pay_gap)

    def some(self, group):
        """A few at random. One may come up twice, which costs a look"""
        chance, n = self.random.random, len(group)
        return [group[int(chance() * n)] for _ in range(self.settings.search)]

    # ---------- the market for goods
    def buy(self, buyer, budget, tries, usual):
        """Look at a few firms and buy from the cheapest, then the next if it runs out. Returns the firm to go back to"""
        options = self.some(self.companies)
        if usual is not None:
            options.append(usual)
        options.sort(key=price_of)
        first = options[0]
        for firm in options[:tries]:
            if firm.stock <= 0:
                continue
            cost = min(budget, firm.stock * firm.price)
            amount = cost / firm.price
            firm.stock -= amount
            firm.wanted += amount
            firm.earned += cost
            firm.money += cost
            if buyer is None:
                self.state.debt += cost
            else:
                buyer.money -= cost
            self.sold += amount
            budget -= cost
            if budget <= 1e-9:
                break
        if budget > 1e-9:
            first.wanted += budget / first.price  # it turned a buyer away
        return first

    # ---------- one month
    def step(self):
        s, bank, state = self.settings, self.bank, self.state
        self.made = self.sold = self.invested = 0.0
        self.failed = 0
        self.set_rate()
        for firm in self.mixed(self.companies):
            firm.plan()
        self.hiring = [f for f in self.companies if f.vacancies > 0]
        if self.hiring:
            for person in self.mixed(self.people):
                person.look_for_work()
        for firm in self.mixed(self.companies):
            firm.finance()
        for firm in self.companies:
            firm.produce()
        self.pay_benefits()
        sales = [("home", p) for p in self.people] + [("firm", f) for f in self.companies]
        budget = s.government * self.normal_output() * self.price * (1 + state.extra)
        sales += [("state", None)] * 50
        self.random.shuffle(sales)
        for kind, agent in sales:
            if kind == "home":
                agent.shop()
            elif kind == "firm":
                agent.buy_capital()
            else:
                self.buy(None, budget / 50, 4, None)
        for firm in self.mixed(self.companies):
            firm.close_month()
        interest = max(state.debt, 0) * self.rate / 1200
        state.debt += interest
        bank.capital += interest
        self.run_bank()
        self.measure()
        self.set_tax()
        self.month += 1

    def mixed(self, agents):
        agents = list(agents)
        self.random.shuffle(agents)
        return agents

    def normal_output(self):
        return self.settings.households * (1 - self.settings.normal) * self.productivity

    def set_rate(self):
        """The central bank raises its rate when inflation is above target or few people are out of work"""
        wish = self.target + NORMAL_REAL + 2 * (self.inflation - self.target) - 50 * (self.unemployment - self.settings.normal)
        self.rate = max(0.85 * (self.rate - self.rate_added) + 0.15 * wish, 0.0)
        self.rate = max(self.rate + self.rate_added, 0.0)
        self.loan_rate = self.rate + SPREAD
        expected = self.settings.expect * self.inflation + (1 - self.settings.expect) * self.target
        gap = min(max(self.rate - expected - NORMAL_REAL, -10), 10) / 100
        self.thrift = (1 - self.settings.rate_saving * gap) * self.mood
        self.appetite = max(1 - self.settings.rate_investment * gap, 0.0) * self.mood

    def pay_benefits(self):
        amount = BENEFIT * self.wage * (1 - self.state.tax)
        for person in self.people:
            if person.firm is None:
                person.money += amount * person.skill
                person.income += amount * person.skill
                self.state.debt += amount * person.skill

    def set_tax(self):
        """Taxes rise slowly when debt is above where it started"""
        state = self.state
        ratio = state.debt / max(self.year_value, 1e-9)
        state.tax = min(max(state.tax + 0.03 * (state.usual_tax + 0.25 * (ratio - self.start_debt) - state.tax) + state.tax_added, 0.05), 0.6)
        state.usual_tax += 0.0005 * (ratio - self.start_debt)

    def run_bank(self):
        bank = self.bank
        if bank.capital < 0:  # the state rescues the bank with new debt
            need = 0.5 * CUSHION * bank.loans - bank.capital
            bank.capital += need
            self.state.debt += need
        self.closed_bank = max(self.closed_bank - 1, 0)
        bank.lends = self.closed_bank == 0 and bank.capital >= CUSHION * bank.loans * 0.5
        spare = bank.capital - 0.15 * bank.loans
        if spare > 0:
            share = 0.2 * spare / len(self.owners)
            bank.capital -= 0.2 * spare
            for owner in self.owners:
                owner.money += share
                owner.income += share

    def measure(self):
        firms = self.companies
        made = max(self.made, 1e-9)
        value = sum(f.earned for f in firms)
        self.price = value / self.sold if self.sold > 0 else self.price
        jobs = sum(len(f.workers) for f in firms)
        self.unemployment = 1 - jobs / len(self.people)
        self.productivity = sum(f.productivity for f in firms) / len(firms)
        self.wage = sum(f.wage for f in firms) / len(firms)
        self.margin = sum(f.margin for f in firms) / len(firms)
        self.mean_sales = self.sold / len(firms)
        self.prices.append(self.price)
        if len(self.prices) > 12:
            self.inflation += 0.3 * (100 * (self.price / self.prices[-13] - 1) - self.inflation)
        self.year_value += made * self.price - self.year_value / 12
        size = exp(self.settings.people / 1200 * self.month)
        self.rows.append((made * size, self.price, self.unemployment, self.rate, self.state.debt / self.year_value, self.invested / made, self.failed,
                          sum(f.unfilled for f in firms) / len(self.people), self.bank.loans / self.year_value, self.state.tax))

    # ---------- checks and results
    def leak(self):
        """Money that is missing or too much, part of all deposits. Always zero apart from rounding"""
        deposits = sum(p.money for p in self.people) + sum(f.money for f in self.companies)
        return abs(self.bank.loans + self.state.debt - deposits - self.bank.capital) / deposits

    def inequality(self):
        """Gini coefficient of savings: 0 = all the same, 100 = one person has everything"""
        money = sorted(max(p.money, 0.0) for p in self.people)
        n, total = len(money), sum(money)
        return 100 * (2 * sum(i * x for i, x in enumerate(money, 1)) / (n * total) - (n + 1) / n)


COLUMNS = ["output", "price", "unemployment", "rate", "debt", "investment", "failed", "vacancies", "loans", "tax"]


@lru_cache(maxsize=256)
def balanced(settings, months=180, seeds=2):
    """The same settings, with the household spending at which unemployment is normal on average.

    Without it, a country with a large government or high debt would always run too hot or too cold"""
    found = []
    for seed in range(seeds):
        model = Economy(settings, 1000 + seed)
        spend = settings.spend_income
        for month in range(months):
            model.step()
            miss = model.unemployment - settings.normal + (model.rate - model.target - NORMAL_REAL) / 100 * -0.5
            spend = min(max(spend + 0.03 * miss, 0.3), 1.8)
            model.settings = replace(settings, spend_income=spend)
            if month >= months / 2:
                found.append(spend)
    return replace(settings, spend_income=round(sum(found) / len(found), 4))
