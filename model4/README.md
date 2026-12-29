# Model 4: country growth simulator

Simulates a country's economy from any start year since 1960, compares it with what really happened, and forecasts the next ten years with ranges.
[MODEL.md](MODEL.md) lists the equations, settings and sources.

## Install

Python 3.12 is what it was tested with. From the project's main folder:

```bash
python -m pip install -r model4/requirements.txt
```

## Web app

```bash
python -m model4.web
```

Then open http://127.0.0.1:5004. It runs on your computer only and can't be reached from others. Use `--port` for another port.

The page opens with the forecast in one sentence. The rest is in tabs:

- **Forecast**: the main results, with all 23 charts and a table one click away, and two more on foreign debt where there are figures
- **What if**: changes and starting values, with their effect always in view
- **Past accuracy**: the models learn from the training years, then simulate the years after them without looking at what happened, next to the real numbers
- **Latest data**: the newest yearly and quarterly figures
- **Details**: what to know about the figures, where growth came from, and who owns and owes what

"Advanced" holds the training years, number of runs and models. You can:

- choose any country and its training years. All years since 1960 is the standard and works best; 10 is the least
- choose one or more models. The result is their average
- choose the number of runs, from 20 to 5,000. More runs give steadier ranges, not a more accurate middle
- show single runs, each model, or give the simulation the actual world growth and oil price
- open any chart in a larger window with the zoom icon in its corner
- change the starting values of the simulation or the forecast: 15 main ones, and 24 more under Advanced
- try a ready-made or your own "what if" change, such as government spending, a debt crisis, sanctions or an energy shortage, and choose the years in which it starts and ends
- see the newest yearly and quarterly figures, and the IMF's outlook next to the forecast
- choose the year the forecast starts from: an earlier one, to compare it with what really happened, or this year with the IMF's estimates
- switch to quarterly data, to simulate and forecast quarter by quarter
- download all results as a CSV

Changing one value also moves the numbers linked to it, so that the start stays consistent:

- **Population**: a larger or smaller country that is otherwise the same
- **GDP per head, capital, workers or skills**: productivity takes up the difference
- **Investment, government consumption, exports or imports**: household consumption takes up the difference
- **A sector, job or age share**: the other shares make room

A value entered for only the start year is used as it is. Otherwise the model averages recent years. This also holds for `--data` files.

For a country that isn't in the sources, use the commands below.

## Models, training years and runs

```bash
python -m model4.models India --train 1960 2000                              # train, simulate 2000 to today, compare
python -m model4.models India --train 1960 2000 --models boosted --runs 2000
python -m model4.models India                                                # forecast
python -m model4.models --check                                              # how often the 80% ranges were right
```

| Model | How it works |
|---|---|
| `economic` | Growth theory with balanced accounts, described below |
| `boosted` | Machine learning: many small decision trees, each correcting the ones before |
| `neural` | Machine learning: the average of five small neural networks |
| `similar` | Finds the 60 past situations most like this one and follows what happened next |

The last three are non-linear. They learn from all countries' training years, and look at the simulated country again every 10 years. New training years take up to half a minute the first time.

**Runs.** Each run is one possible path. Its ups and downs are copied from how reality departed from past simulations of other countries, so a run has booms and slumps like a real economy.
Which years they fall in is random: no model can know in 1975 that Covid comes in 2020. The thick line leaves such shocks out, so it stays smoother than reality.

**How good they are.** Average GDP miss in the 36 test countries, compared with the economic model alone (100). Starts from 1975 to 2020. The standard choice was made on the 76 training countries only:

| | after 5 years | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Economic + boosted (standard) | 89 | 87 | 85 | 89 | 97 |
| Boosted | 84 | 84 | 84 | 91 | 104 |
| Neural | 92 | 88 | 96 | 104 | 117 |
| Similar | 87 | 85 | 85 | 85 | 98 |
| All four | 87 | 84 | 83 | 86 | 96 |

- In the 76 training countries, only the averages that include the economic model beat it by a few percent. The learned models alone were worse there after 10 years.
- No model is best everywhere. For 2000-2025, boosted trees come closest for China, the economic model for Germany and Brazil.
- Reality was inside the 80% range 81% of the time in 112 countries, with ranges made from the other countries, and 79 to 80% for GDP up to 40 years ahead. In all 211 countries that can be simulated, small islands included, it was 74%.
- Training on fewer years usually makes the learned models worse. After 10 years of training, 80% of the misses of boosted trees reached about 10% further on average, and those of the standard choice about 4%. The 80% ranges are widened to match, and the web app says so.
  In the 36 test countries, with the widening learned from the other 76, this brought boosted trees from 71% back to 75% inside the range, the same as with full training there.
- Spending adds up to GDP in every model. This makes the results fit together; it did not make them more accurate on average.
- Correcting a model by its own misses in the training years was tried too. It made later GDP worse, so it is left out.
- Over 40 to 50 years the learned models can go too far, mostly for credit and trade. Credit in the USA from 1975 reaches 400% of GDP.

After changing a model, run `python -m model4.models --rebuild` (about 11 minutes). Trained models are kept in `data/cache/trained`, which is safe to delete.

## Country data

Run these from the project's main folder.

```bash
python -m model4.data India 1975
```

The data of all 217 countries is saved in `data/cache` (50 MB), so everything works offline. Three have no GDP data: Gibraltar, North Korea and the British Virgin Islands.
They can only be used with your own values. To get newer figures:

```bash
python -m model4.data India --refresh 1975             # one country
python -m model4.data --download-all --refresh         # all of them, a few minutes
```

If a download fails, the saved copy is kept. A damaged file is downloaded again by itself.

Options: `--data my_values.csv` (your own values), `--export out.csv` (save every year), `--refresh` (download again), `--variables` (list variable names).

## This year and quarterly figures

The World Bank publishes a year after it ends. For anything newer, the IMF's figures are used:

```bash
python -m model4.data India --latest                   # yearly figures with this year's estimates, and the last 8 quarters
python -m model4.data --latest --refresh               # download the newest ones for all countries, about half a minute
python -m model4.data India --latest --export q.csv    # save all quarters since 2010
python -m model4.forecast India --latest               # start the forecast from this year's estimates
```

- **Yearly**: the World Economic Outlook, for 190 of the 217 countries. It comes out in April and October. Figures for this year are estimates, not measurements, so the standard forecast doesn't start from them.
- **Quarterly**, since 2010: growth, inflation, unemployment, spending and trade as shares of GDP, the current account, lending rates and exchange rates. Inflation covers 196 countries and GDP growth 108. Many poorer countries publish no quarterly GDP.
- The quarterly simulation below uses them. The yearly models work with whole years and don't learn from quarters.
- Growth from a year earlier uses unadjusted figures where possible. Shares of GDP are seasonally adjusted where possible, except the current account.
- Some countries, such as India, use fiscal years for yearly figures but calendar quarters for quarterly ones.
- Quarterly values are left out when they contradict the IMF's own yearly figures. China's GDP level moved to a new base year in 2026, which looked like 9% growth. Its quarterly growth therefore stops in 2025.

## Quarterly simulation

```bash
python -m model4.models.quarterly India                               # the next 8 quarters
python -m model4.models.quarterly India --from 2023Q1 --quarters 12   # knowing nothing later, next to what really happened
python -m model4.models.quarterly                                     # how good the models were in the past
```

In the web app, set "Data" to "Quarterly". It covers growth, inflation, unemployment, lending rates, spending, trade and the current account, up to 20 quarters.

- Three models: boosted trees, a linear model, and a simple return to normal. They learn from all countries since 2010. Their average is the default, because it was the most reliable from a year ahead.
- Tested on past quarters since 2016: from a year ahead, growth is missed by 17 to 27% less than when assuming that nothing changes, and inflation by up to 15% less. For spending shares and lending rates the gain is small.
- The economic model isn't included, because capital, skills and most accounts are only published by year. So there are no "what if" changes or starting values to edit.
- A new starting quarter is trained once, which takes about ten seconds.

## Your own data

A CSV with the columns `year,variable,value` and, if you like, `note`. Your values replace downloaded ones:

```
year,variable,value,note
1975,unemployment,6.5,national survey
```

For a country that isn't in the sources, leave out the country name. `gdp_real` and `population` are then required. Add `gdp_per_head` (2015 US$) too: it is needed to estimate the capital stock and gives better estimates elsewhere:
`python -m model4.data 1975 --data my_country.csv`

## Quality labels

| Label | Meaning |
|---|---|
| user | You entered it |
| observed | Published by the source. Some of these are the source's own estimates |
| calculated | Follows from other data, such as 100% minus the other shares |
| interpolated | Between two years with data |
| projected | World Bank population projection |
| estimated | Outside the years with data, based on the nearest years |
| assumed | No data for this country, so typical of other countries |
| missing | No value, and no sensible way to estimate one |

How each variable is estimated is set in `data/variables.py`.

Some published values can't be right, such as Somalia's government debt of over 1,000,000% of GDP. They usually mix old and new currencies. Values outside the limits in `data/sources.py` (`POSSIBLE`) count as missing.

## Sources

- World Bank: World Development Indicators, Worldwide Governance Indicators, International Debt Statistics, population projections (CC BY 4.0), and Barro-Lee schooling data
- Penn World Table 11.0, Groningen Growth and Development Centre (CC BY 4.0), doi:10.34894/FABVLR
- Our World in Data: crude oil price
- International Monetary Fund: World Economic Outlook, and quarterly national accounts, prices, labour, balance of payments, interest and exchange rates (data.imf.org)

## Simulation

```bash
python -m model4.engine India 1975
```

Simulates from the start year to the latest data and compares the result with reality. Add an end year, `--data` or `--export` if you like.

- **blind**: knows nothing about the country after the start year
- **guided**: also knows the actual path of world growth and the oil price
- **inputs**: is given the actual investment, workers and skills, so what remains is mostly the error in productivity
- **baseline**: GDP keeps growing at its rate of the previous 15 years

### Growth

Each year, output = productivity x capital^a x (skills x workers)^(1-a), plus a temporary boom or slump.

| Part | How it moves |
|---|---|
| Capital | Loses the measured depreciation and gains investment |
| Workers | A constant share of the working-age population, simulated by single year of age |
| Skills | Young people get more schooling than the people who retire. The pace is halfway between the country's own and the typical country's |
| Productivity | A catch-up rule: faster when far behind the US and when skills are higher. Refitted for each start year on earlier data from all countries |
| Fertility and life expectancy | Change as they usually did at that level and income, learned from all countries before the start year |
| Booms and slumps | Only in the guided run: half of any unusual world growth, which then fades. Resource exporters also gain from dearer oil |

### The rest of the economy

| Part | How it moves |
|---|---|
| Investment, government consumption, budget balance | Move towards the typical country's level |
| Exports and imports | Grow by 1% a year relative to GDP. Deficits and surpluses are slowly corrected |
| Household consumption | What is left, so that spending adds up to GDP |
| Sectors, jobs, credit, money | Change with income per head, as they differ across countries |
| Government | Tightens its budget as debt rises. Interest follows the lending rate |
| Prices | Inflation moves from its recent level towards 4%. Dearer oil and booms raise it |
| Foreign debt and reserves | Follow from the current account, foreign investment and a target for reserves |

The accounts are checked every year: spending adds up to GDP, every debt has a lender, and every change in debt matches a payment
or a change in the exchange rate. If the published start-year figures don't add up, the difference is shown as `discrepancy` or `unrecorded` and fades out.

Two blocks are off, because they did not make results better. Turn them on with `Settings(sector_gain=0.5)` (workers moving to more
productive sectors) and `Settings(interest_affects_investment=True)`.

### How accurate it is

```bash
python -m model4.calibration            # the 36 test countries, about a minute
python -m model4.calibration India      # one country
python -m model4.calibration --fit      # look for better settings, about 5 minutes
```

Settings were chosen on 76 countries without India, using results up to 2005 only. A new value had to reduce the error in all four
groups (two halves of the countries, early and late start years), and was then moved only halfway. One setting changed: credit and
money now grow 0.25% a year faster relative to GDP. An earlier, looser fit changed ten settings and did not hold up on new countries.

The table shows 36 other countries, picked at random and never used for choosing settings. It gives the middle error after 18 years, for
start years 1975, 1985, 1995 and 2005. The simple guess is that past growth continues for GDP, and that nothing changes for everything else.

| Result | Unit | Runs | Error | Simple guess | Better than the guess |
|---|---|---|---|---|---|
| GDP growth | points per year | 115 | 1.81 | 2.48 | 65% |
| Population | % | 117 | 5.67 | 33.6 | 92% |
| Workers | % | 107 | 11.2 | 35.7 | 83% |
| Skills | % | 96 | 4.52 | 16.1 | 89% |
| Fertility | births per woman | 117 | 0.40 | 1.07 | 68% |
| Life expectancy | years | 117 | 1.82 | 6.58 | 91% |
| Investment | % of GDP | 76 | 3.37 | 6.96 | 78% |
| Household consumption | % of GDP | 88 | 8.98 | 8.92 | 53% |
| Government consumption | % of GDP | 91 | 3.36 | 3.69 | 60% |
| Exports | % of GDP | 87 | 10.9 | 10.9 | 54% |
| Imports | % of GDP | 87 | 10.1 | 12.0 | 60% |
| Current account | % of GDP | 84 | 4.28 | 4.74 | 57% |
| Budget balance | % of GDP | 25 | 1.30 | 2.69 | 72% |
| Inflation | points | 81 | 4.50 | 7.50 | 53% |
| Lending rate | points | 37 | 4.00 | 4.31 | 38% |
| Private credit | % of GDP | 68 | 7.97 | 10.2 | 57% |
| Broad money | % of GDP | 83 | 12.1 | 11.4 | 61% |
| Agriculture | % of GDP | 94 | 3.53 | 6.63 | 67% |
| Services | % of GDP | 86 | 6.02 | 6.20 | 56% |
| Jobs in agriculture | % of jobs | 72 | 5.24 | 8.45 | 82% |

After 48 years (19 runs), the middle error in GDP growth is 1.34 points a year, against 2.16 for the guess.

## Forecasts

```bash
python -m model4.forecast India                             # ten years from the latest data
python -m model4.forecast India --from 2010                 # as it would have been made in 2010, next to what happened
python -m model4.forecast India --compare                   # all ready-made scenarios side by side
python -m model4.forecast India --scenario reforms          # one scenario; repeat to combine several
python -m model4.forecast India --investment 5 --oil 50     # your own changes (see --help)
python -m model4.forecast India --rate 2 --spending -1      # short-term policy, with its effect year by year
python -m model4.forecast India --spending 2 --when spending 2028 2031     # only in these years
python -m model4.forecast Pakistan --scenario debt-crisis   # events, described below
python -m model4.forecast --check                           # how often the 80% ranges were right
```

This is the same forecast as in the web app: the average of the economic model and boosted trees, trained on all years. `--models` chooses others, and `--models economic` gives the economic model alone.
`--export FILE` saves every year with its range. In the economic model, forecasts start from the country's own recent growth: half of the gap between that and the model's
growth is carried over, and the push fades by 20% a year. This was chosen on the 76 training countries, where it cut the average GDP error by about 4%.

### The 80% ranges

The ranges come from past simulations of 112 countries (start years 1975 to 2020, up to 50 years ahead), always leaving out the country being simulated. They are wider for countries whose numbers swing more.

- Each country was tested with ranges made from the others: 81% of all measured values were inside, and 80% for GDP at 5, 10, 20 and 40 years ahead.
- The 80% is an average. Countries hit by wars or crises miss more often.
- Each range is for one result at a time. All of them being right at once is less likely than 80%.
- Government debt has few measured cases, so its range is very wide and rough.
- With `--from`, the forecast itself uses nothing later than that year, but the width of the range is learned from other countries' errors up to today.
- After changing a model, run `python -m model4.models --rebuild`. A test fails if you forget.

### Scenarios

Scenarios show what the model does when one thing changes. They are not predictions.

- Every change can start and end in chosen years. Without that, it lasts from the first year to the end, except world growth, which changes for two years.
- Productivity, investment and schooling change growth. World growth causes a slump that fades.
- Dearer oil raises output only for countries with large resource income. Elsewhere it only raises prices for a while.
- Trade, government consumption that is paid for and budgets change who spends and who owes, but not growth. In reality they may well affect it.
- Extra government spending (borrowed) and the central bank's interest rate move growth and unemployment for a few years, as described next.

#### Random effect sizes and chances

A scenario is also run with 24 other effect sizes, and the 500 runs are spread over them:

- Interest rate, government spending, default and sanctions get a size from their likely range (see below).
- For all other changes you choose how sure you are of the size: "within half" (`--doubt 50`, the usual setting) means 80% sure that it is within half of what you entered.
- The middle line doesn't change. The ranges hardly grow, because general uncertainty is much larger than doubt about one change.
- Forecasts without a change are the same as before.

The page then shows the chance that the economy is smaller at the end than at the start, and the chance of at least one year of shrinking.
In 278 past ten-year forecasts, the first was given 10% on average and came true in 10%. The second was given 65% and came true in 73%, so it is somewhat too low.
Single chances are rougher than these averages: economies given 15 to 30% were smaller after ten years in only 8% of 52 cases.

### The game "Beat the model"

Open **Play** in the web app. You see 15 years of a hidden country and a few clues, and guess how fast it grew in the next ten. Then you see what happened and what the model said without
knowing it. A perfect guess is worth 100 points, and each point of growth a year that you are off costs 25. The score stays in your browser.

### Short-term policy

| Change | Effect on GDP at its peak | Likely range | Peak | Unemployment |
|---|---|---|---|---|
| Government spending +1% of GDP, borrowed | +0.9% | 0 to +1.6% | Years 1 and 2 | -0.4 points in high-income countries, -0.2 elsewhere |
| Interest rate +1 point, back to normal over a few years | -0.8% | -1.4 to -0.25% | Year 3 | +0.4 or +0.2 points |

Both effects then fade. The likely range covers published studies and our own test, so it is wide. The size is the same for every country, because adjusting it for trade, debt or income did not make it reliably better.

**How it was tested.** `python -m model4.calibration.policy` looks at what followed 324 deliberate budget changes in 31 countries and interest rate surprises in 171. It estimates the effect on four fifths of the countries and predicts the rest. A policy is only included if that beats "no effect" in at least 90% of random draws of countries:

| Policy | Beats "no effect" | Included |
|---|---|---|
| Government spending | 99% | Yes |
| Interest rate | 98% | Yes |
| Taxes | 4% | No |

- GDP and unemployment are scored together, because one change in demand drives both in the model. Scored on GDP alone, spending (89%) and the interest rate (83%) just miss 90%.
- Taxes did show an effect on GDP in the 17 richer countries, but not on unemployment, and not in Latin America.
- No policy had a reliable effect on inflation, so none is included. Most studies find that higher rates lower it a little.
- The spending test only covers richer and Latin American countries, and mostly cuts. For others, such as India, the effect is less certain. The page says so.
- Changes are limited to 4% of GDP and 5 points, about as far as the past changes went.
- The two datasets belong to their publishers and are not in this repository. The start of `calibration/policy.py` says where to get them.

**Unemployment** has its own simple forecast: it stays where it is. That missed by least among the rules tested on 187 countries. Its 80% range held 79 to 82% of the time in countries left out. There is no simulated past for it.

### Events

"Tested" means that the size beats "no effect" in at least 90% of random draws of countries, as for short-term policy. Everything else is an assumption: it shows what would follow if the size were right.
Assumptions never enter the normal forecast, and the page and the command name them.

| Event | What it does | Size |
|---|---|---|
| Default | Cancels part of the government's foreign debt. No new loans from abroad for four years, and less investment | GDP -5.2% at its peak in years 4 and 5, likely -9.5 to -3.3%, then fading. **Tested** |
| Lenders abroad ask more interest | A quarter of the foreign debt takes on the new rate each year. Lenders ask even more as payments grow, and stop when the risk of default passes 30% | Assumption |
| Agreed debt relief | Cancels debt without the losses of a default | Assumption |
| Corruption | Part of public investment is paid for but builds nothing | Assumption |
| Sanctions | Less trade and foreign investment, and frozen reserves. No recovery in the first three years after they end | GDP -2.8%, from published studies. Assumption |
| Trade agreement | More exports and imports over ten years. No effect on GDP | Assumption |
| Dumping | Cheap imports replace part of industry or farming. Half of that isn't made up for elsewhere. Prices fall once | Assumption |
| Infrastructure sold, leased or taken by lenders | Lowers debt now, but the profits then go abroad. New owners may run it better or worse | Assumption |
| Energy shortage | Costs little at first and much more when large. Saving energy makes up for part of it | Assumption |
| Natural resources run out | Takes away that part of the country's income within ten years | Assumption |

Events with foreign debt only work for countries that report it to the World Bank, mostly developing ones. Trade events are with the rest of the world as a whole, not with single countries.

**Risk of default.** The page shows how likely the government is to default on private lenders abroad within three years, from three warning signs: payments on foreign debt, reserves and growth.
In countries left out of the estimate, a high level (12% or more) came before 52% of defaults, and was a false alarm in 14% of the other years. So it misses about half. It isn't meant for countries that are in default already.

**What was tested.** `python -m model4.calibration.events`, about two minutes:

| Question | Result | Used |
|---|---|---|
| Does GDP fall after a default? (119 defaults, 74 countries) | -5.2%, beats "no effect" 94% | Yes |
| Does investment fall? | -2.7 points of GDP, 95% | Yes |
| Does trade grow after a trade agreement? | No clear effect, 0% | Only as an assumption |
| Does GDP grow after one? | No, 37% | No |
| Do countries with weak control of corruption need a wider range? | GDP fell below the range 15% of the time instead of 10%, but a wider range is better in only 81% of draws | No. The page mentions it |

- Sanctions could not be tested, because the databases of past sanctions can only be had by registering or accepting terms.
- A default often comes with a bank, currency or political crisis. The test can't tell these apart, so its loss includes part of theirs.
- The files behind these tests are not in this repository. The start of `calibration/events.py` says where to get them.

### Known limits

- Neither the full economy nor calibration made GDP growth more accurate than the Phase 2 engine. They add the rest of the picture.
- Before 1965 there are no earlier years to learn from, so fertility and life expectancy stay the same in those simulations.
- A few start years have a published capital stock far too small for the economy, such as Azerbaijan in 1990. Growth is then much too fast at first. The program warns about it.
- Government debt can fall below zero for countries with lasting surpluses, such as Norway. That means the government has savings.
- Short-term policy leaves out taxes and inflation, and treats a boom and a slump alike. Studies find that spending works better in a slump.
- Not in the model: black markets, foreign aid, competing groups in a society, and trade between named countries.
- The risk of default later in a forecast depends on the forecast itself, so it is less reliable than today's.
- Productivity is hard to predict. Reforms, wars and crises are not in the model.
- Investment booms like India's are only partly captured.
- Household consumption absorbs the errors of everything else, so it is no more accurate than assuming no change.
- Population is too high for some countries, such as India, and too low for others. Migration waves are not predicted.
- For India, continuing past growth predicts GDP better than the model does over 18 years.
- Budget balance, lending rate and most 48-year results rest on few measured cases.
- Some rules are assumptions, not estimates: long-run inflation of 4%, banks holding half of domestic government debt, the reaction of budgets and interest rates to debt.
- Typical levels, and links with income, come from 2000-2010. The blind run sees that much of the future.
- The government data cover central government only. Private assets abroad and foreign-owned firms are counted from the start year.
- The data are today's revised figures, not what was published at the time. Real forecasts also start from more estimated values than the past ones did, so their ranges are somewhat too narrow.

## Tests

```bash
python -m pytest model4
```

The slowest of them train models. They take a few minutes and don't need the internet.
