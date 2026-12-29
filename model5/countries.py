"""Start the small economy from the published figures of a real country, using the data of model 4.

Only totals are known: growth, prices, jobs, government. How income, savings and firm sizes are spread is the same in every country,
because there are no figures on single households and firms.
"""
from dataclasses import dataclass, replace

import numpy as np

from model4.data import DataError, load_country

from .economy import Economy, Settings, balanced

COUNTRIES = {"IND": "India", "USA": "United States", "DEU": "Germany", "BRA": "Brazil"}  # offered on the page
SETTLE, STEER = 72, 24  # months before the start: first normal times, then towards the country's unemployment
FASTEST = 4.0  # % a year of growth per worker that this economy can finance. Any more is added to the results as plain scaling
MEASURED = ("observed", "calculated", "interpolated", "user")


@dataclass(frozen=True)
class Tuned:
    """Chosen on the training countries (python -m model5.forecast_test --tune)"""
    recent: float = 0.5  # weight of growth in the last 5 years, compared with the last 15
    calm: float = 0.02  # part of the distance to usual inflation that the central bank's aim closes each month
    recover: float = 0.03  # part of an unusual mood that is gone a month later


@dataclass(frozen=True)
class Start:
    settings: Settings
    inflation: float
    unemployment: float


def start_values(country, year=None, tuned=Tuned(), households=1000):
    """What is known about the country in that year, and nothing later"""
    data = load_country(country, until=year)
    year = data.last_data_year if year is None else year
    v, q = data.values, data.quality

    def known(name, years, needed=1):
        if name not in v:
            return np.array([])
        x = v[name].loc[year - years + 1:year].where(q[name].loc[year - years + 1:year].isin(MEASURED)).dropna()
        return x.to_numpy(float) if len(x) >= needed else np.array([])

    gdp, people = np.log(v.gdp_real.loc[year - 15:year].dropna()), np.log(v.population.loc[year - 5:year].dropna())
    inflation, jobless = known("inflation", 10, 5), known("unemployment", 10, 3)
    missing = [n for n, x, least in (("GDP", gdp, 11), ("inflation", inflation, 5), ("unemployment", jobless, 3)) if len(x) < least]
    if missing or gdp.index[-1] != year:
        raise DataError(f"{data.name} has too few figures up to {year} for the small economy: {', '.join(missing) or 'GDP'}")
    long, short = 100 * (gdp.iloc[-1] - gdp.iloc[0]) / (len(gdp) - 1), 100 * (gdp.iloc[-1] - gdp.iloc[-6]) / 5
    grow = float(np.clip(tuned.recent * short + (1 - tuned.recent) * long, -4, 10))
    more = float(np.clip(100 * (people.iloc[-1] - people.iloc[0]) / max(len(people) - 1, 1), -2, 5))
    government, debt = known("government_consumption", 5), known("government_debt", 5)
    settings = Settings(households=households, firms=households // 10, growth=round(min(grow - more, FASTEST), 2), people=round(more + max(grow - more - FASTEST, 0), 2), target=round(float(np.clip(np.median(inflation), 0, 30)), 1),
                        government=round(float(np.clip(government.mean() if len(government) else 16, 6, 30)) / 100, 3), debt=round(float(np.clip(debt[-1] if len(debt) else 55, 10, 150)) / 100, 2),
                        normal=round(float(np.clip(jobless.mean(), 2, 25)) / 100, 3))
    return Start(settings, float(np.clip(inflation[-1], -3, 40)), float(np.clip(jobless[-1], 1, 35)) / 100)


def prepare(start, seed, tuned=Tuned(), settings=None):
    """An economy that has reached the start: normal for a while, then steered to the country's inflation and unemployment"""
    e = Economy(settings or balanced(start.settings, 150, 1), seed)
    for month in range(SETTLE + STEER):
        if month == SETTLE // 2:
            e.target = start.inflation
        if month >= SETTLE:  # more or less spending until as many people have work as in the country
            e.mood = min(max(e.mood + 0.1 * (e.unemployment - start.unemployment), 0.85), 1.15)
        e.step()
    return e


def settle_down(e, start, tuned=Tuned()):
    """After the start, mood and inflation go back to what is usual"""
    e.mood += tuned.recover * (1 - e.mood)
    e.target += tuned.calm * (start.settings.target - e.target)


def run_country(job):
    """Months of one run, from the last year before the start"""
    start, seed, years, tuned, settings = job
    e = prepare(start, seed, tuned, settings)
    for _ in range(12 * years):
        settle_down(e, start, tuned)
        e.step()
    return np.array(e.rows[SETTLE + STEER - 12:]), e.leak()


def yearly_forecast(rows):
    """Growth of GDP (log, %), inflation (%) and unemployment (%) in each year after the start"""
    y = rows.reshape(-1, 12, rows.shape[1])
    gdp, price = np.log(y[:, :, 0].sum(1)), y[:, :, 1].mean(1)
    return np.stack([100 * np.diff(gdp), 100 * (price[1:] / price[:-1] - 1), 100 * y[1:, :, 2].mean(1)], axis=-1)
