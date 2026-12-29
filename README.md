# Economic simulation

Five models of how an economy works, from a two-line consumption loop to a simulator for 217 real countries. Each runs in your browser.

![The country growth simulator, showing India](docs/screenshot.jpg)

| Model | What it simulates | Start it with | Address |
|---|---|---|---|
| **1. Consumption and income** | What one household group earns is spent, and becomes the next period's income | `python first_model.py` | http://127.0.0.1:5001 |
| **2. Savings and interest** | Adds a savings rate that changes over time, interest and inflation | `python 2nd_model.py` | http://127.0.0.1:5002 |
| **3. Four sectors** | Households, firms, a bank and the government, with taxes, loans and repayments. Shows the average of 10,000 random runs | `python 3rd_model.py` | http://127.0.0.1:5003 |
| **4. Country growth simulator** | Real countries: trains on past years, simulates the later ones, compares them with what happened, and forecasts ten years with ranges | `python -m model4.web` | http://127.0.0.1:5004 |
| **5. People and firms** | 1,000 households and 100 firms that work, trade, borrow and go bankrupt month by month. For policy experiments, and a game in which you run a country | `python -m model5.web` | http://127.0.0.1:5005 |

Models 1 to 3 use invented numbers and show how the parts of an economy depend on each other. Model 4 uses published data. Model 5 can start from the published totals of a country, but how its people and firms behave is assumed.

## Install

Tested with Python 3.12.

```bash
git clone https://github.com/sujitdhanuka/economicSimulation.git
cd economicSimulation
python -m pip install -r model4/requirements.txt
```

Model 5 also needs:

```bash
python -m pip install -r model5/requirements.txt
```

Models 1 to 3 also need:

```bash
python -m pip install matplotlib plotly
```

All five models can only be opened on the computer they run on. Models 1 to 3 start in debug mode, so don't put them on a public server as they are.

## Model 4: country growth simulator

Choose a country, the years to train on and one or more models. The simulator learns from those years, simulates the years after them without looking at what happened, and shows both side by side.

- **Four models**: growth theory with balanced accounts, boosted trees, a neural network, and similar past situations. The result is the average of the ones you choose.
- **23 results**: growth, population, jobs, unemployment, spending, trade, sectors, debt, credit, inflation and more.
- **Ranges**: up to 5,000 runs, with 80% ranges measured on past simulations of 112 countries.
- **What if**: change the starting values, or try more investment, a world recession, a debt crisis, sanctions, corruption or an energy shortage, in the years you choose.
- **Chances**: how likely the economy is to be smaller at the end, allowing for doubt about the size of a change.
- **Debt risk**: how likely a government is to stop paying its lenders abroad, for countries with figures on their foreign debt.
- **Newest figures**: this year's IMF estimates and quarterly data up to the third quarter of 2026.
- **Yearly or quarterly**: simulate and forecast year by year, or quarter by quarter since 2010, from a starting point you choose.
- **Play**: guess how a hidden country went on, and see whether you beat the model.
- **Works offline**: the data of all countries is included.

The same from the command line:

```bash
python -m model4.models India --train 1960 2000    # train, simulate 2000 to today, compare
python -m model4.forecast India                    # forecast the next ten years
```

Keep its limits in mind: no model can foresee reforms, wars or pandemics, and the ranges are wide for good reason. It is a tool for learning and exploring, not financial or policy advice.

More about it:

- [model4/README.md](model4/README.md): how to use it, how accurate it is and its known limits
- [model4/MODEL.md](model4/MODEL.md): equations, settings and sources
- [model5/README.md](model5/README.md): the small economy, its checks, and why it isn't used for forecasts

## Folders

| Path | Contents |
|---|---|
| `first_model.py`, `2nd_model.py`, `3rd_model.py` | Models 1 to 3 |
| `templates/`, `static/` | Their pages, styles and scripts |
| `model4/` | Model 4: data, engine, learned models, forecasts, web app and tests |
| `model5/` | Model 5: agents, experiments, game, checks, web page and tests |

## Tests

```bash
python -m pytest model4 model5
```

They cover models 4 and 5, take a few minutes and don't need the internet.

## Data sources

World Bank (CC BY 4.0), Penn World Table 11.0 (CC BY 4.0, doi:10.34894/FABVLR), Barro-Lee schooling data, the IMF and Our World in Data. Details are in [model4/README.md](model4/README.md#sources).
