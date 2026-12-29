# Model 5: a small economy of people and firms

1,000 households, 100 firms, a bank, a government and a central bank act month by month. Booms, slumps and bankruptcies are not programmed: they come out of what everyone does.
This is called an agent-based model. It is built with [Mesa](https://mesa.readthedocs.io), a free Python package.

Use it to see how effects spread and who is hit. **It is not used for forecasts**: it was tested, and it did not improve them enough.

## Use

```bash
python -m pip install -r model4/requirements.txt -r model5/requirements.txt
python -m model5.web              # the page, http://127.0.0.1:5005
python -m model5.facts            # does it behave like real economies? About 3 minutes
python -m model5.forecast_test    # would it improve model 4's forecasts? Uses the saved forecasts
```

The page has four parts:

- **Experiments**: change the interest rate, government spending, help for the poorest fifth, taxes, energy costs or confidence, or let the bank fail. Each run is compared with a run that has the same luck but no change.
- **Run a country**: a game over eight years with a limited budget and three surprises. The score counts growth, jobs, steady prices, debt and equality, so that no single extreme policy wins every time.
- **Can you trust it?**: the checks below.
- **How it works**: the rules in short.

## Does it behave like real economies?

The checks and their limits were written down before the first run. Results of 100 runs of 25 years:

| Check | Result | Expected | |
|---|---|---|---|
| Ups and downs: standard deviation of yearly GDP growth, points | 1.48 | 1.0 to 4.0 | passed |
| Years in which GDP falls, % | 12.50 | 3 to 25 | passed |
| GDP keeps its distance from the trend: correlation of the gap with last year's | 0.45 | 0.2 to 0.9 | passed |
| More jobs when output grows: correlation of growth and the change in unemployment | -0.95 | -1.0 to -0.4 | passed |
| Prices rise faster when few are out of work: correlation of unemployment and inflation | -0.36 | -1.0 to -0.2 | passed |
| Fewer open jobs when many are out of work: correlation | -0.55 | -1.0 to -0.2 | passed |
| Investment swings more than output: ratio | 4.47 | 1.5 to 6.0 | passed |
| A few large firms: part of all workers in the largest tenth of firms, % | 27.01 | 25 to 70 | passed |
| Unequal savings: Gini coefficient | 55.09 | 45 to 85 | passed |
| Firms that go bankrupt, % a year | 3.04 | 1 to 12 | passed |

Six of the ten passed at first. The behaviour settings were then chosen, out of 130 random sets, to meet all of them. So this shows that the model *can* behave like real economies.
It doesn't prove that it does so for the right reasons.

## Would it improve forecasts?

No. The small economy forecast growth, inflation and unemployment 1 to 5 years ahead from six start years (1995 to 2020), knowing nothing later. Three behaviours and its weight were chosen
on 26 training countries. The result was then counted in 36 other countries (182 cases). Average miss:

| | This model | Model 4 | "Nothing changes" |
|---|---|---|---|
| GDP growth, points a year | 2.90 | **2.50** | 2.66 |
| Inflation, on a scale that dampens very high rates | 72 | **62** | 75 |
| Unemployment, points | 2.67 | 1.24 | 1.24 |

The rule was fixed before the first result: it joins model 4's average only if that improves the forecast in at least 90% of random draws of the 36 countries.

- **GDP and inflation: failed.** With a weight of 15%, the misses were 0.6% smaller, and smaller in 87% of the draws.
- **Unemployment: failed.** The misses became 6% larger.

## What the experiments show

Average of 60 pairs of runs in the typical economy. The change begins in year 2. The uncertainty of these averages is about 0.1 to 0.3 points for the first two years and more later.

| Change | GDP in years 2, 3 and 4 | Unemployment, largest change | Inflation, largest change |
|---|---|---|---|
| Interest rate +2 points for a year | −0.5%, −0.9%, −0.2% | +0.6 | −0.5 |
| Government buys 2% of GDP more for two years | +0.5%, +0.7%, +0.2% | −0.9 | +0.8 |
| Poorest fifth gets 2% of GDP a year for two years | +0.1%, +0.8%, +0.5% | −1.0 | +1.0 |
| Income tax 3 points lower for two years (phased in) | −0.1%, +0.4%, +0.6% | −0.6 | +0.7 |
| Largest borrowers and the bank fail, no loans for a year | −10.2%, −8.5%, −5.9% | +8.7 | −3.8 |
| Everything 5% dearer to make | −0.4%, −2.6%, −2.8% | +2.7 | +3.4 |
| Households and firms spend 5% less for a year | −1.2%, −0.7%, +0.2% | +1.1 | −0.7 |

Two results to note:

- Help for the poorest fifth does not make savings more equal seven years later (Gini +0.35 points, ± 0.12). Probably the money is spent and ends up with the owners of the firms.
- A bank failure is very severe here, because there is only one bank and nobody else to borrow from.

The direction of these effects is more reliable than their size. The sizes were not fitted to studies of real policies.

## The model in detail

The description follows the ODD format (overview, design concepts, details), the usual standard for agent-based models.

### Overview

**Purpose.** Show how the choices of single households and firms add up to growth, inflation, unemployment and debt, and what policies and shocks change.

**Agents and what describes them.**

| Agent | Has |
|---|---|
| Household | Savings, employer, skill (sets output and pay), usual income, patience (how fast it spends savings), the shop it used last |
| Firm | Productivity, workers, capital, goods in stock, price, wage, profit margin, money, loan, expected sales, owner |
| Bank | Its own capital and all loans. All money is held as deposits there |
| Government | Debt and tax rate |
| Central bank | Interest rate |

A step is one month. There is no map. Output is scaled by the growth of the workforce, while the number of agents stays the same.

**What happens each month, in this order.** Where agents act one after another, the order is random.

1. The central bank sets its rate: higher when inflation is above its aim or unemployment is below normal.
2. Firms update expected sales. Some revise their price: up when stocks run low, down when rivals are cheaper, always drawn back to a usual margin. Wages follow prices and productivity, and rise faster when a firm can't find workers.
   Firms dismiss workers they don't need and offer open jobs.
3. People without a job, and 3% of the others, look at four hiring firms and take the best pay.
4. Firms borrow what they need for wages and new capital, up to a limit that depends on what they own. If the money isn't enough, wages come first.
5. Firms make goods and pay wages. The state takes taxes and supports people without a job.
6. Households, firms and the state buy. Each looks at four firms and starts with the cheapest.
7. Firms pay interest, repay, and share out profits. Those that can't pay, or owe more than they own, go bankrupt. The bank writes off the loan and a new firm takes over.
8. The bank shares out profits, or is rescued by the state if its capital is gone. Taxes rise slowly when debt is above where it started.

### Design concepts

- **What emerges**: business cycles, the link between unemployment and inflation, firm sizes, unequal savings and bankruptcies.
- **Behaviour**: simple rules of thumb. Nobody calculates the best possible choice.
- **Expectations**: sales follow recent sales plus usual growth. Wages follow a mix of recent inflation and the central bank's aim.
- **Meeting**: agents see only a few firms at a time, so prices and wages differ.
- **Chance**: the order of acting, who meets whom, productivity shocks, and the start. The same seed always gives the same run.
- **Money balances**: loans to firms + government debt = deposits of households and firms + the bank's own capital. A test checks this every month and after the largest shocks.

### Details

**Start.** Savings, skills and firm sizes are spread at random (lognormal). Eight years run before anything is measured, so that the start doesn't matter.
Household spending is set so that unemployment is normal on average.

**Data for real countries** (from model 4, nothing later than the start): growth of output per person, population growth, usual inflation and unemployment, government purchases and government debt.
Growth above 4% a year per person is more than this economy can finance, so the rest is added as plain scaling.

**Settings.** All are in `Settings` in [economy.py](economy.py), with a comment for each. The behaviour settings are assumptions chosen with the checks above. They are the same for all countries.

## Limits

- There is no data here on single households and firms, so how they differ is an assumption. It is the same in every country.
- No foreign trade, housing, share prices or supply chains.
- One bank, so no bank runs or lending between banks.
- 100 firms are few: one large bankruptcy moves the whole economy. Look at many runs, not one.
- The game uses 500 households, to be quick. Its score is made for fun and is not a judgement of real policies.

## Files

| File | Content |
|---|---|
| `economy.py` | The agents and their month |
| `experiments.py` | Many runs, and changes compared with no change |
| `facts.py`, `facts.json` | The checks and their last results |
| `countries.py` | Starting from a real country |
| `forecast_test.py`, `.csv`, `.json` | The test against model 4, its forecasts and results |
| `game.py` | The rules of "Run a country" |
| `web/` | The page |
| `tests/` | `python -m pytest model5` |
