"""The game "Run a country": choose policies for each of eight years, while things go wrong at random.

A twin of the economy, with the same luck at the start and the same events, gets no policies. It shows what your choices changed."""
import random

from .countries import Tuned, prepare, settle_down
from .economy import balanced
from .experiments import fail_bank, give_to_poor

YEARS = 8
ROOM = 8.0  # % of GDP that can be spent in all. Higher taxes and cuts add to it
TAX_WORTH = 0.6  # % of GDP that a point of tax brings in
# name -> label, unit, lowest, highest, what it does
POLICIES = {
    "rate": ("Interest rate", "points", -3, 3, "Higher: less borrowing, lower inflation, fewer jobs"),
    "spending": ("Government purchases", "% of GDP", -3, 3, "Higher: more jobs at once, more debt"),
    "transfer": ("Help for the poorest fifth", "% of GDP", 0, 3, "They spend much of it soon, so firms sell more and hire. More debt"),
    "tax": ("Taxes on income", "points", -5, 5, "Higher: less debt, less spending by households"),
}
EVENTS = {
    "bank": "The bank failed with its largest borrowers. The state rescued it, but it lends nothing for nine months.",
    "energy": "Energy became dearer. Making things costs 5% more from now on.",
    "fear": "Bad news from abroad. Households and firms spend 5% less for a year.",
    "boom": "Good news everywhere. Households and firms spend 4% more for a year.",
    "bargain": "Energy became cheaper again. Making things costs 4% less from now on.",
}


class Game:
    def __init__(self, start, seed):
        luck = random.Random(seed)
        self.start, self.year, self.room, self.history = start, 0, ROOM, []
        settings = balanced(start.settings, 150, 1)
        self.mine, self.twin = (prepare(start, seed, Tuned(), settings) for _ in range(2))
        years = sorted(luck.sample(range(1, YEARS - 1), 3))  # the first and the last year are quiet
        self.events = dict(zip(years, luck.sample(list(EVENTS), 3)))
        self.unequal = [self.mine.inequality(), self.twin.inequality()]
        self.months = len(self.mine.rows)
        self.leak = 0.0

    @staticmethod
    def cost(policy):
        return policy["spending"] + policy["transfer"] - TAX_WORTH * policy["tax"]

    def play(self, policy):
        """One year. The policies hold for this year only"""
        event = self.events.get(self.year)
        self.room -= self.cost(policy)
        for e, chosen in ((self.mine, policy), (self.twin, dict.fromkeys(POLICIES, 0.0))):
            shock = 0.0
            if event == "bank":
                fail_bank(e, 9)
            elif event in ("energy", "bargain"):
                e.dearer *= 1.05 if event == "energy" else 0.96
            elif event in ("fear", "boom"):
                shock = -0.05 if event == "fear" else 0.04
            e.rate_added, e.state.extra = chosen["rate"], chosen["spending"] / 100 / e.settings.government
            e.state.tax += (chosen["tax"] - getattr(e, "tax_chosen", 0.0)) / 100
            e.state.usual_tax += (chosen["tax"] - getattr(e, "tax_chosen", 0.0)) / 100
            e.tax_chosen = chosen["tax"]
            for month in range(12):
                settle_down(e, self.start)
                calm, e.mood = e.mood, e.mood + shock
                if chosen["transfer"]:
                    give_to_poor(e, chosen["transfer"])
                e.step()
                e.mood = calm
            self.leak = max(self.leak, e.leak())
        self.year += 1
        self.history.append(dict(policy=policy, event=EVENTS.get(event)))
        return self

    def results(self, which):
        """Growth, inflation, unemployment and debt for the year before the start and each year played"""
        e = self.mine if which == "mine" else self.twin
        rows = e.rows[self.months - 24:]
        out = []
        for i in range(1, len(rows) // 12):
            now, before = rows[12 * i:12 * i + 12], rows[12 * i - 12:12 * i]
            total = lambda r, k: sum(x[k] for x in r)
            out.append(dict(growth=100 * (total(now, 0) / total(before, 0) - 1), inflation=100 * (total(now, 1) / total(before, 1) - 1), unemployment=100 * total(now, 2) / 12, debt=100 * now[-1][4], rate=total(now, 3) / 12))
        return out

    def score(self, which):
        """0 to 100. Jobs, steady prices, growth, debt and equality all count, so no single policy wins"""
        s, years = self.start.settings, self.results(which)
        played = years[1:]
        if not played:
            return dict(total=None, parts=[])
        mean = lambda f: sum(f(y) for y in played) / len(played)
        e = self.mine if which == "mine" else self.twin
        wider = e.inequality() - self.unequal[0 if which == "mine" else 1]
        parts = [("Growth", 6 * (mean(lambda y: y["growth"]) - s.growth - s.people)), ("Jobs", -4 * (mean(lambda y: y["unemployment"]) - 100 * s.normal)),
                 ("Prices", -4 * max(mean(lambda y: abs(y["inflation"] - s.target)) - 1, 0)), ("Debt", -0.5 * (played[-1]["debt"] - years[0]["debt"])), ("Equality", -1.0 * wider)]
        parts = [(n, max(min(x, 20), -20)) for n, x in parts]
        return dict(total=round(max(min(60 + sum(x for _, x in parts), 100), 0)), parts=[(n, round(x)) for n, x in parts])
