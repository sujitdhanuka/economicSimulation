"""The risk that a government stops paying its private lenders abroad, from three warning signs known at the time.

Fitted on 103 developing countries since 1975 (python -m model4.calibration.events). In countries left out of the estimate, the
"high" level came before 52% of the defaults, and was a false alarm in 14% of the other years.
"""
import numpy as np

# chance of a default within three years = 1 / (1 + e^-z), z = constant + the sum of each number * sign
CONSTANT, SERVICE, RESERVES, GROWTH = -4.49, 1.06, -0.71, -0.08
SERVICE_LIMITS, RESERVE_LIMITS, GROWTH_LIMITS = (0.5, 100), (0.1, 20), (-10, 12)
LEVELS = ((5.0, "low"), (12.0, "raised"), (float("inf"), "high"))  # upper ends, %


def default_risk(service, months, growth):
    """Chance of a default within three years, in %.

    service: payments on foreign debt, % of exports. months: imports covered by the foreign reserves. growth: of GDP, % a year over three years"""
    if not np.isfinite([service, months, growth]).all():
        return np.nan
    z = (CONSTANT + SERVICE * np.log(np.clip(service, *SERVICE_LIMITS)) + RESERVES * np.log(np.clip(months, *RESERVE_LIMITS))
         + GROWTH * np.clip(growth, *GROWTH_LIMITS))
    return float(100 / (1 + np.exp(-z)))


def level(risk):
    return next(name for top, name in LEVELS if risk < top)
