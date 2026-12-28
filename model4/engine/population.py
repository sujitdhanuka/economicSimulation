"""Population by single year of age: births, deaths, migration and the schooling of each age group."""
import numpy as np

AGES = np.arange(101)
CHILD, WORKING, OLD = AGES < 15, (AGES >= 15) & (AGES < 65), AGES >= 65
WOMEN = 0.49  # women as a share of the population
MAX_SCHOOLING = 14.0

_births_by_age = np.where((AGES >= 15) & (AGES < 50), np.exp(-0.5 * ((AGES - 28) / 6.5) ** 2), 0)
BIRTHS_BY_AGE = _births_by_age / _births_by_age.sum()


def _death_rates(level):
    """Death rate at each age: child and accident deaths, plus deaths rising with age.

    level near 1 is a high-mortality country and values near 0 a low-mortality one. The constants
    are fitted to typical life tables for life expectancies from 40 to 80.
    """
    return level * (0.1494 * np.exp(-1.031 * AGES) + 0.00488) + level ** 0.326 * 0.0000409 * np.exp(0.1043 * AGES)


def _life_expectancy(level):
    alive = np.exp(-np.cumsum(_death_rates(level)))
    return 0.5 + alive.sum()


_LEVELS = np.geomspace(6, 1e-4, 300)
_EXPECTANCIES = np.array([_life_expectancy(x) for x in _LEVELS])


def survival(life_expectancy):
    """Chance of living one more year at each age, for a given life expectancy"""
    level = np.exp(np.interp(life_expectancy, _EXPECTANCIES, np.log(_LEVELS)))
    return np.exp(-_death_rates(level))


class Population:
    def __init__(self, total, share_under_15, share_working_age, share_over_64, life_expectancy, fertility, birth_rate, schooling, schooling_pace):
        shares = np.array([share_under_15, share_working_age, share_over_64], float)
        shares /= shares.sum()
        alive = np.cumprod(np.r_[1, survival(life_expectancy)[:-1]])

        def shape(growth):
            return alive * np.exp(-growth * AGES)

        # the past growth rate that best matches the ratio of children to working-age people
        options = np.linspace(-0.03, 0.06, 181)
        ratios = np.array([shape(g)[CHILD].sum() / shape(g)[WORKING].sum() for g in options])
        people = shape(options[np.abs(ratios - shares[0] / shares[1]).argmin()])
        for group, share in zip((CHILD, WORKING, OLD), shares):
            people[group] *= share * total / people[group].sum()
        self.people = people
        # make births match the measured birth rate, within reason
        self.birth_factor = float(np.clip(birth_rate / 1000 * total / self._births(fertility, 1), 0.75, 1.25))
        # each age group had schooling_pace fewer years of schooling than the one born a year later
        self.pace = schooling_pace
        profile = np.maximum(schooling + schooling_pace * (np.average(AGES, weights=people * WORKING) - AGES), 0)
        average = np.average(profile, weights=people * WORKING)
        self.schooling_by_age = np.minimum(profile * (schooling / average if average > 0 else 0), MAX_SCHOOLING)

    def _births(self, fertility, factor):
        return factor * fertility * WOMEN * (self.people * BIRTHS_BY_AGE).sum()

    @property
    def total(self):
        return self.people.sum()

    @property
    def working_age(self):
        return self.people[WORKING].sum()

    @property
    def schooling(self):
        """Average years of schooling of the working-age population"""
        return np.average(self.schooling_by_age, weights=self.people * WORKING)

    def step(self, fertility, life_expectancy, migration_rate):
        """Move forward one year. migration_rate is net arrivals as a share of the population"""
        births = self._births(fertility, self.birth_factor)
        arrivals = migration_rate * self.total * self.people * WORKING / self.working_age
        chance = survival(life_expectancy)
        living = np.maximum(self.people + arrivals, 0) * chance
        newborn_schooling = min(self.schooling_by_age[0] + self.pace, MAX_SCHOOLING)
        self.schooling_by_age = np.r_[newborn_schooling, self.schooling_by_age[:-2], np.average(self.schooling_by_age[-2:], weights=living[-2:] + 1e-12)]
        self.people = np.r_[births * np.sqrt(chance[0]), living[:-2], living[-2:].sum()]
