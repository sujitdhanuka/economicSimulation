# How model 4 works

The equations, settings and sources behind the simulator. The [README](README.md) explains how to use it and how accurate it is.

One step is one year. "Start" means the start year. Nothing later than the start is used, except where stated. ln is the natural logarithm.

## Output

```
output  = productivity × capital^a × (skills × workers)^(1 − a) × e^gap
capital next year = capital × (1 − depreciation) + efficiency × investment share × output
```

- **a**, capital's share: 1 − the labour share of income (average of 5 years), kept between 0.2 and 0.6
- **depreciation**: the published rate at the start
- **efficiency**: capital actually gained per unit of investment in the 10 years before the start, kept between 0.3 and 3
- **productivity** at the start: whatever makes the first equation match published GDP
- **gap**: a temporary boom or slump, zero unless world growth or oil prices are given

GDP per head and GDP in local prices grow in line with output.

### Productivity

```
productivity growth = productivity_weight × (base + gap effect × ln(US productivity / own) + skills effect × ln(skills)), kept between −1% and 4%
```

The three numbers in brackets are fitted for each start year by least squares, on ten-year periods in all countries that ended by the start
(Penn World Table). The most extreme 2% at each end are capped. With fewer than 60 cases, growth is zero. US productivity keeps its average growth of the last 20 years.

### Skills

```
skills index = e^(0.134 × years up to 4 + 0.101 × years 5 to 8 + 0.068 × years above 8)
```

These are the returns to schooling used by the Penn World Table. Each new generation gets a little more schooling than the last. The pace is a mix of the country's own pace
over 10 years and the typical country's (`own_schooling_weight`). Average schooling rises as better-educated young people replace those who retire.
A changed pace also counts for people who are already adults, in the years in which the change is on.

### Workers

A constant share of people aged 15 to 64 has a job, unless `job_growth` is set.

## Population

People are followed by single year of age, from 0 to 100+. Each year:

- **deaths** follow an age pattern fitted to typical life tables, set by life expectancy
- **births** = fertility × women by age, scaled at the start to match the published birth rate (by at most 25%)
- **migration** starts at its 5-year average per head and fades (`migration_fade`)

Fertility and life expectancy change as they usually did in all countries before the start, given the level reached:

```
yearly change in ln(fertility)     = c0 + c1 × ln(fertility) + c2 × ln(income per head) + c3 × life expectancy
yearly change in life expectancy   = d0 + d1 × life expectancy + d2 × ln(income per head)
```

Both are fitted on five-year periods. Limits: at least 1.2 births per woman and at most 88 years, unless the country is already beyond them. Before 1965 there is no history to fit, so both stay constant.

## Spending, % of GDP

- **Investment, government consumption and the budget balance** start from a 5-year average and move each year by a fixed part of the distance to the typical country's level (`investment_speed`, `government_speed`, `budget_speed`).
- **Exports and imports** grow by `trade_growth` a year relative to GDP. Each year they also correct 4% of the current account surplus or deficit, half each.
- **Deficits**: a current account deficit above 5% of GDP (or the start-year deficit, fading by 10% a year) is not financed, so imports fall and exports rise.
- **Household consumption** is what is left. Below 35% of GDP investment gives way, down to half. Below 10% imports fill the gap.

If the published start-year figures don't add up to GDP, the difference is shown as `discrepancy` and fades by 20% a year.

## Sectors, jobs, credit and money

Each moves with income per head as it differs across countries: a straight line against ln(income per head), on a logit scale for shares and a log scale for credit and money.
The country keeps its own starting distance from that line. Sector and job shares keep their start-year total. Credit and money also grow by `finance_growth`.

## Prices and interest

- **Inflation** starts from the 10-year middle value and moves towards `long_run_inflation` by `inflation_speed` a year. Add 0.3 points per point of output gap, and 2 points × the change in ln(oil price).
- **Exchange rate**: follows the difference with US inflation, which moves towards 2.5%.
- **Lending rate** = inflation + a real rate: the 10-year middle value, plus 0.04 points per point of extra government debt.

## Government

- **Debt** grows by the deficit and by exchange-rate changes on the part owed abroad.
- **Interest** on the debt moves by 15% a year towards the lending rate minus 2 points.
- **The budget** tightens by 0.05 points of GDP for each point of debt above the start. Revenue and other spending each take half of any change needed.
- Half of the debt not owed abroad is held by banks, and half by households and firms.

## The rest of the world

```
current account = exports − imports + remittances + net income from abroad + unrecorded
new borrowing   = −current account − foreign direct investment + increase in reserves
```

- **Net income from abroad** is interest on foreign debt plus other income, which stays constant relative to GDP. Wages that are in both remittances and foreign income are counted once.
- **Reserves** move by 30% a year towards their start-year ratio to imports.
- **Foreign direct investment** stays at its 5-year average, at most 15% of GDP either way.

## Who owes whom

Households and firms, the government, banks (with the central bank) and the rest of the world. Every debt appears once as an asset and once as a liability. Checked every year:
spending adds up to GDP, each line of the balance sheet adds up to zero, and every change in debt matches a payment or an exchange-rate change.

## World growth and oil

Used in the "guided" run and in scenarios:

```
gap = gap_fade × last year's gap + world_effect × (world growth − its average over 10 years) + oil effect, kept between −15% and 15%
oil effect = oil_effect × (income from natural resources − 5% of GDP, if positive) × change in ln(oil price)
```

## Short-term policy

Extra government spending and the policy interest rate change output on top of the gap above (`engine/policy.py`):

```
output = normal output × exp((0.9 × spending × S − 0.8 × rate × R) / 100)
S = 1, 1, 0.6, 0.4, 0.2, 0.1, then 0          years 1, 2, 3 …
R = 0.2, 0.7, 1, 0.8, 0.5, 0.3, 0.15, then 0
```

- **Spending** (points of GDP) raises government consumption and the deficit from the first year on, and stays.
- **Start and end**: every change can be limited to certain years. Changes in % of GDP are phased in and out over five years, except spending, which starts and stops at once. Ending extra spending works like a cut.
- **The policy rate** (points) loses 40% of the change each year. 80% of it reaches the lending rate.
- **Unemployment** rises by 0.45 points in high-income countries, and 0.2 elsewhere, for each % that policy takes off output.
- **Inflation** is not affected. The push is left out of the gap that moves prices, because no reliable effect was found.

The sizes come from the test in `calibration/policy.py`. The timing, the fading of the rate, the 80% and the unemployment numbers follow published studies and are assumptions.

## Events

`engine/events.py` and `engine/debt.py`. A default and sanctions change output like short-term policy (`engine/policy.py`), and unemployment with it:

```
default    GDP % = −5.2 × (0.4, 0.7, 0.9, 1, 1, 0.9, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, then 0)
sanctions  GDP % = −2.8 × strength × (0.5, then 1 while they last and for three years, then 0.75, 0.5, 0.25, 0)
```

- **Default**: the chosen part of the government's foreign debt is cancelled. Investment falls by up to 2.7 points of GDP with the same timing. The output lost through the smaller capital stock is part of the 5.2%, so it isn't counted twice.
  For four years foreigners lend nothing new, so imports fall until the current account balances.
- **Risk of default** within three years = 1 / (1 + e^−z), with z = −4.49 + 1.06 × ln(debt payments, % of exports) − 0.71 × ln(reserves, months of imports) − 0.08 × (GDP growth, % a year over three years).
  Low is below 5%, high from 12%. Fitted on 103 countries since 1975. It is only shown and never lowers the normal forecast.
- **Nervous lenders** (`loan_cost`): 25% of the foreign debt takes on the higher rate each year. The extra charge grows with debt payments, up to three times, and new loans stop above a risk of 30%.
- **Corruption** (`leak`): a quarter of investment is counted as public. The lost part is still spent, but doesn't become capital.
- **Infrastructure**: a quarter of the capital stock. A sale pays for government debt. After that 8% of its value goes abroad each year as profit. A 30-year lease brings 90% of the price. A seizure cancels foreign debt of the same value.
- **Sanctions** also cut trade by 10% and foreign investment by half, and freeze 20% of reserves, times their strength.
- **Trade agreement**: exports and imports rise in equal steps over ten years.
- **Dumping**: imports replace part of a sector's output. Half of the loss is made up for in the rest of the economy. Prices fall once by 0.2 points per point of GDP.
- **Energy**: a shortage builds up over ten years. Energy is 8% of costs and hard to replace (elasticity 0.3), so losses grow faster than the shortage. Saving energy each year makes up for part of it, but not for more than the shortage.
- **Resources**: the lost part of the income from natural resources comes off output and exports, over ten years.

## Forecasts

Forecasts use `momentum` = 0.5: half of the gap between recent growth (the mean of the last 5 and 10 years) and the model's first-year growth is added, and fades by 20% a year.
A scenario comes on top of this: what it adds to the first year's growth is left out of that gap.

The standard forecast is the average of this model and the boosted trees described below.

The 80% range is the middle 80% of the errors in past simulations of other countries, for the same number of years ahead. Errors are measured on a log, logit or similar scale. They are first divided by
√(how much that result usually swings in the country / in the typical country), kept between √0.4 and √2.5, and then multiplied back for the country being forecast. Government debt and the lending rate skip this step.

**Starting from this year's estimates** (optional). GDP, GDP per head, population and the exchange rate continue from the last measured year with the IMF's growth. Inflation and the current account are taken as they are.
Reserves and foreign debt keep their ratio to GDP, and everything else is estimated as usual. The learned models see last year's value where there is no estimate.

## The quarterly simulation

`models/quarterly.py` is separate from the yearly models. For each result it predicts the change over the next 1 to 20 quarters from the levels and changes of all results, the result's own averages, and the world median.
A forecast from a quarter only learns from figures up to that quarter. The figures are today's revised ones, which were not all known at the time.

- **Boosted trees** and a **linear model** learn from all countries. **Return to normal** closes half of the gap to the country's five-year average, half of that within a year.
- A value that isn't published yet is replaced by the last one, up to four quarters old.
- **80% ranges** come from the misses of the same models in other countries, in simulations from every second quarter since 2016. They are fitted to how much a country's figures usually swing, with half weight: without it, calm countries got ranges that were too wide and restless ones too narrow. The country itself is left out.
- Results are simulated separately, so spending doesn't add up to GDP exactly.

## The learned models

`boosted`, `neural` and `similar` (in `models/`) have no economic rules. For every country and year in the training period they see:

- the level of 21 results, such as investment, fertility or debt (not GDP itself, because local prices can't be compared)
- their yearly change over the last 1, 3, 5 and 10 years
- how much GDP growth has swung over the last 10 years

They learn the average yearly change of all 22 results over the next 1, 2, 3, 5, 7, 10, 15 and 20 years. A simulation uses the first 10 years, adds them to the country's history, and asks again.
At most 12,000 examples are used, and the most extreme 1% at each end are capped.

- **boosted**: 60 rounds of trees with 12 leaves, learning rate 0.1, absolute error
- **neural**: 5 networks with layers of 64 and 32, 12 passes
- **similar**: the 60 nearest cases, weighted by closeness

GDP per head is GDP divided by population. Changed starting values, scenarios and world growth have the effect that the economic model finds.
Several models are averaged on the scale used for errors: logs for amounts, logit for shares.

**Spending adds up to GDP.** The learned models know nothing of this rule, so their results are corrected every year, for each model, for the average and for the single runs shown:

```
total = consumption + investment + government + exports − imports
g = (100 + 0.8^years × (total at the start − 100) − total) / (consumption + investment + government + exports + imports)
consumption, investment, government and exports × (1 + g), imports × (1 − g)
```

If the published start-year figures don't add up, that gap fades by 20% a year, as in the economic model. The correction makes the parts fit together. It does not make them more accurate on average:
in past simulations the errors stayed within about 1% of what they were, apart from the neural network, which gained up to 3% after 20 to 30 years in the test countries.
The ranges are measured for each result separately, so their ends don't add up. The current account, debt and credit of the learned models are not tied to the rest.

### Runs

A run = the average of the models + a past error path. An error path is reality minus simulation, year by year, from one of about 1,000 past simulations of other countries.
If more years are needed, another path follows. The paths are scaled so that the middle 80% match the measured errors for that many years ahead, and are wider for countries whose numbers swing more.
Beyond the years that could be measured, the width grows with the square root of time.

**Short training periods.** The errors are measured after training on all years since 1960. The learned models were also trained on the last 10, 15, 25 and 40 years before each start.
Where 80% of the misses then reached further, the range is made wider by the same factor, by group of models, result and time ahead (at most 2 times). Lengths in between are interpolated.

## All settings

Change them with `Settings(name=value)` in Python.

| Setting | Default | Meaning |
|---|---|---|
| `productivity_weight` | 0.25 | How far to trust the productivity rule: 0 = no growth, 1 = fully |
| `own_schooling_weight` | 0.5 | A country's own recent schooling trend, compared with the typical country's |
| `own_trend_weight` | 0.0 | How far a country's own recent productivity trend continues at first |
| `schooling_boost` | 1.0 | Multiplies the pace at which schooling rises |
| `job_growth` | 0.0 | Yearly growth of the share of working-age people who have a job, slowing as it nears the maximum |
| `investment_speed` | 0.074 | Yearly move of investment towards the typical country's share of GDP |
| `government_speed` | 0.016 | The same for government consumption |
| `budget_speed` | 0.038 | The same for the budget balance |
| `trade_growth` | 0.01 | Yearly growth of exports and imports as a share of GDP |
| `inflation_speed` | 0.1 | Yearly move of inflation towards its long-run level |
| `long_run_inflation` | 4.0 | % a year |
| `finance_growth` | 0.0025 | Yearly growth of credit and money relative to GDP, on top of the effect of income |
| `migration_fade` | 0.9 | Share of the migration rate that carries over to the next year |
| `shares_move` | True | Investment, government and trade shares of GDP change over time |
| `interest_affects_investment` | False | Government debt raises interest rates, which lowers investment |
| `sectors` | True | Output and jobs move from agriculture to industry and services as income rises |
| `sector_gain` | 0.0 | How far moving workers to more productive sectors adds to growth, on top of the productivity rule |
| `world_effect` | 0.5 | Points of output lost when world growth is a point below normal |
| `oil_effect` | 0.3 | How strongly exporters of oil and other resources gain when the oil price rises |
| `gap_fade` | 0.6 | Part of a boom or slump that is left a year later |
| `momentum` | 0.0 | How far growth starts from the country's own recent rate instead of the model's. Used for forecasts |
| `momentum_fade` | 0.8 | Part of that push that is left a year later |
| `extra_productivity` | 0.0 | Points of productivity growth per year |
| `investment_change` | 0.0 | Points of GDP |
| `government_change` | 0.0 | Government consumption, points of GDP |
| `budget_change` | 0.0 | Budget balance, points of GDP. Negative = a larger deficit |
| `extra_spending` | 0.0 | Government spending paid for by borrowing, points of GDP |
| `rate_change` | 0.0 | Policy interest rate in the first year, points |
| `extra_trade` | 0.0 | Extra yearly growth of exports and imports as a share of GDP |
| `events` | () | Names and sizes of the events above |
| `timing` | () | Name, first year and last year of each change that is not on all the time |
| `strength` | () | How much larger the effect of a policy is than usual, by name. Used to draw effect sizes at random |

`python -m model4.calibration --fit` tests other values. Constants without a setting are at the top of `engine/events.py`, `engine/economy.py`, `engine/growth.py`, `engine/population.py` and `engine/demography.py`.

## What was estimated and what was assumed

- **Fitted for each start year**, on earlier data only: productivity, fertility and life expectancy.
- **Chosen by testing** on countries kept apart from the final test: the speeds, `trade_growth`, `finance_growth`, `productivity_weight` and `momentum`. The settings switched off by default were tested too and didn't help.
- **From cross-country data for 2000–2010**: typical levels, and how sectors, jobs, credit and money differ with income. A simulation from 1975 therefore knows a little about the future.
- **Tested on past cases**: the effects of spending, interest rates and defaults. The sizes of all other events are assumptions.
- **Assumed**, not tested one by one: the reactions of budgets, interest rates, exchange rates and reserves, who holds government debt, and long-run US inflation.

## Data

| Source | Used for |
|---|---|
| World Bank, World Development Indicators and Worldwide Governance Indicators (CC BY 4.0) | Most variables, world growth |
| World Bank, population projections (CC BY 4.0) | Shown next to forecasts, not used by them |
| Barro-Lee, through the World Bank | Years of schooling, for information |
| Penn World Table 11.0, Feenstra, Inklaar and Timmer (CC BY 4.0), doi:10.34894/FABVLR | Capital, productivity, employment, skills, labour share, depreciation |
| World Bank, International Debt Statistics (CC BY 4.0) | Payments on foreign debt, for the risk of default (`risk.csv`) |
| Our World in Data | Oil price |
| IMF, World Economic Outlook and quarterly statistics | Shown for comparison. This year's estimates only when a forecast starts from them |
| Adler, Allen, Ganelli and Leigh (2024), IMF Working Paper 24/210 | Testing the spending and tax effects. Not included here |
| Choi, Willems and Yoo (2024), Journal of Monetary Economics | Testing the interest rate effect. Not included here |
| Bank of Canada and Bank of England, [Sovereign Default Database](https://www.bankofcanada.ca/2023/07/technical-report-124/) (2026) | Testing the effects and warning signs of a default. Not included here |
| World Bank, [Content of Deep Trade Agreements](https://datacatalog.worldbank.org/search/dataset/0039575) | Testing the effects of trade agreements. Not included here |
| Studies on [interest rates](https://arxiv.org/html/2509.19591v1), [spending](https://www.nber.org/papers/w16479) and [unemployment](https://www.nber.org/papers/w18668) | Ranges, timing and the link to unemployment |

Every variable, its source code and how gaps are filled are listed in `data/variables.py`. Published values that can't be right are left out. Most come from mixing old and new currencies after a reform (limits in `POSSIBLE`, `data/sources.py`).
