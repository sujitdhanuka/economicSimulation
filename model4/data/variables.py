"""The list of variables model 4 uses, where each one comes from and how its gaps are filled."""
from dataclasses import dataclass
from typing import Optional

WDI, WGI, EDU, PWT, OWID = "World Bank WDI", "World Bank WGI", "Barro-Lee (World Bank)", "Penn World Table 11.0", "Our World in Data"
WB_SOURCE_ID = {WDI: 2, WGI: 3, EDU: 12}

# How a value outside the years with data is estimated:
#   income   nearest value, moved by how the variable changes with income per head across countries
#   ratio    nearest ratio to another variable, multiplied by that variable
#   nearest  middle value of the five nearest years with data (for series that jump around)
#   none     never estimated


@dataclass(frozen=True)
class Variable:
    name: str
    label: str
    unit: str
    block: str
    source: str
    code: str
    fill: str = "income"
    scale: str = "linear"  # scale used to interpolate and estimate: linear, log or logit (0-100 shares)
    low: Optional[float] = None
    high: Optional[float] = None
    ratio_to: Optional[str] = None
    world: bool = False  # the same series for every country
    required: bool = False


def _v(*args, **kw):
    if kw.get("scale") == "logit":
        kw.setdefault("low", 0), kw.setdefault("high", 100)
    if kw.get("scale") == "log":
        kw.setdefault("low", 0)
    return Variable(*args, **kw)


GDP = "% of GDP"
VARIABLES = [
    # Output
    _v("gdp_real", "Real GDP", "local currency, constant prices", "Output", WDI, "NY.GDP.MKTP.KN", "ratio", "log", ratio_to="gdp_ppp", required=True),
    _v("gdp_nominal", "Nominal GDP", "local currency", "Output", WDI, "NY.GDP.MKTP.CN", "none", "log"),
    _v("gdp_usd", "Nominal GDP", "US$", "Output", WDI, "NY.GDP.MKTP.CD", "none", "log"),
    _v("gdp_per_head", "Real GDP per head", "2015 US$", "Output", WDI, "NY.GDP.PCAP.KD", "none", "log"),
    _v("gdp_ppp", "Real GDP, comparable with capital stock", "million 2021 US$", "Output", PWT, "rgdpna", "ratio", "log", ratio_to="gdp_real"),
    # Production
    _v("capital_stock", "Capital stock", "million 2021 US$", "Production", PWT, "rnna", "ratio", "log", ratio_to="gdp_ppp"),
    _v("depreciation", "Depreciation rate", "share per year", "Production", PWT, "delta", "nearest", low=0, high=1),
    _v("labour_share", "Labour share of income", "share", "Production", PWT, "labsh", "nearest", low=0, high=1),
    _v("employment", "People employed", "million", "Production", PWT, "emp", "ratio", "log", ratio_to="population"),
    _v("hours_worked", "Hours worked per worker", "hours per year", "Production", PWT, "avh", "income", "log"),
    _v("human_capital", "Human capital index", "index", "Production", PWT, "hc", "income", "log"),
    _v("productivity", "Productivity (TFP) over time", "2021 = 1", "Production", PWT, "rtfpna", "nearest", "log"),
    _v("productivity_vs_us", "Productivity (TFP) compared with the US", "US = 1", "Production", PWT, "ctfp", "nearest", "log"),
    # Demand
    _v("household_consumption", "Household consumption", GDP, "Demand", WDI, "NE.CON.PRVT.ZS", low=0),
    _v("government_consumption", "Government consumption", GDP, "Demand", WDI, "NE.CON.GOVT.ZS", low=0),
    _v("gross_investment", "Total investment, including inventories", GDP, "Demand", WDI, "NE.GDI.TOTL.ZS"),
    _v("fixed_investment", "Fixed investment", GDP, "Demand", WDI, "NE.GDI.FTOT.ZS", low=0),
    _v("gross_savings", "Gross savings", GDP, "Demand", WDI, "NY.GNS.ICTR.ZS"),
    # Population
    _v("population", "Population", "people", "Population", WDI, "SP.POP.TOTL", "none", "log", required=True),
    _v("share_under_15", "Population aged 0-14", "% of population", "Population", WDI, "SP.POP.0014.TO.ZS", scale="logit"),
    _v("share_working_age", "Population aged 15-64", "% of population", "Population", WDI, "SP.POP.1564.TO.ZS", scale="logit"),
    _v("share_over_64", "Population aged 65+", "% of population", "Population", WDI, "SP.POP.65UP.TO.ZS", scale="logit"),
    _v("fertility", "Fertility", "births per woman", "Population", WDI, "SP.DYN.TFRT.IN", scale="log"),
    _v("birth_rate", "Birth rate", "per 1,000 people", "Population", WDI, "SP.DYN.CBRT.IN", scale="log"),
    _v("death_rate", "Death rate", "per 1,000 people", "Population", WDI, "SP.DYN.CDRT.IN", scale="log"),
    _v("life_expectancy", "Life expectancy", "years", "Population", WDI, "SP.DYN.LE00.IN", low=0, high=120),
    _v("infant_mortality", "Infant mortality", "per 1,000 births", "Population", WDI, "SP.DYN.IMRT.IN", scale="log"),
    _v("net_migration", "Net migration", "people per year", "Population", WDI, "SM.POP.NETM", "nearest"),
    _v("urban_share", "Urban population", "% of population", "Population", WDI, "SP.URB.TOTL.IN.ZS", scale="logit"),
    # Education and work
    _v("schooling_years", "Average years of schooling, age 15+", "years", "Education and work", EDU, "BAR.SCHL.15UP", scale="log"),
    _v("secondary_enrolment", "Secondary school enrolment (gross)", "%", "Education and work", WDI, "SE.SEC.ENRR", scale="log"),
    _v("participation", "Labour force participation, age 15+", "%", "Education and work", WDI, "SL.TLF.CACT.ZS", "nearest", low=0, high=100),
    _v("unemployment", "Unemployment", "% of labour force", "Education and work", WDI, "SL.UEM.TOTL.ZS", "nearest", low=0, high=100),
    # Sectors
    _v("agriculture", "Agriculture", GDP, "Sectors", WDI, "NV.AGR.TOTL.ZS", scale="logit"),
    _v("industry", "Industry", GDP, "Sectors", WDI, "NV.IND.TOTL.ZS", scale="logit"),
    _v("services", "Services", GDP, "Sectors", WDI, "NV.SRV.TOTL.ZS", scale="logit"),
    _v("agriculture_jobs", "Jobs in agriculture", "% of jobs", "Sectors", WDI, "SL.AGR.EMPL.ZS", scale="logit"),
    _v("industry_jobs", "Jobs in industry", "% of jobs", "Sectors", WDI, "SL.IND.EMPL.ZS", scale="logit"),
    _v("services_jobs", "Jobs in services", "% of jobs", "Sectors", WDI, "SL.SRV.EMPL.ZS", scale="logit"),
    _v("arable_land", "Arable land", "hectares", "Sectors", WDI, "AG.LND.ARBL.HA", "nearest", "log"),
    # Government
    _v("tax_revenue", "Tax revenue, central government", GDP, "Government", WDI, "GC.TAX.TOTL.GD.ZS", "nearest", low=0),
    _v("government_spending", "Spending, central government", GDP, "Government", WDI, "GC.XPN.TOTL.GD.ZS", "nearest", low=0),
    _v("government_debt", "Debt, central government", GDP, "Government", WDI, "GC.DOD.TOTL.GD.ZS", "nearest", low=0),
    _v("government_revenue", "Revenue, central government", GDP, "Government", WDI, "GC.REV.XGRT.GD.ZS", "nearest", low=0),
    _v("government_balance", "Budget balance, central government", GDP, "Government", WDI, "GC.NLD.TOTL.GD.ZS", "nearest"),
    _v("interest_payments", "Interest payments, central government", "% of revenue", "Government", WDI, "GC.XPN.INTP.RV.ZS", "nearest", low=0),
    # Money and banks
    _v("inflation", "Consumer price inflation", "% per year", "Money and banks", WDI, "FP.CPI.TOTL.ZG", "nearest"),
    _v("gdp_deflator_inflation", "Inflation, GDP deflator", "% per year", "Money and banks", WDI, "NY.GDP.DEFL.KD.ZG", "nearest"),
    _v("broad_money", "Broad money", GDP, "Money and banks", WDI, "FM.LBL.BMNY.GD.ZS", scale="log"),
    _v("private_credit", "Credit to the private sector", GDP, "Money and banks", WDI, "FS.AST.PRVT.GD.ZS", scale="log"),
    _v("lending_rate", "Bank lending rate", "% per year", "Money and banks", WDI, "FR.INR.LEND", "nearest"),
    _v("bad_loans", "Bad loans", "% of loans", "Money and banks", WDI, "FB.AST.NPER.ZS", "nearest", low=0, high=100),
    # Foreign trade and finance
    _v("exports", "Exports", GDP, "Foreign trade", WDI, "NE.EXP.GNFS.ZS", scale="log"),
    _v("imports", "Imports", GDP, "Foreign trade", WDI, "NE.IMP.GNFS.ZS", scale="log"),
    _v("exchange_rate", "Exchange rate", "local currency per US$", "Foreign trade", WDI, "PA.NUS.FCRF", "none", "log"),
    _v("current_account", "Current account balance", GDP, "Foreign trade", WDI, "BN.CAB.XOKA.GD.ZS", "nearest"),
    _v("fdi", "Foreign direct investment, inflow", GDP, "Foreign trade", WDI, "BX.KLT.DINV.WD.GD.ZS", "nearest"),
    _v("remittances", "Remittances received", GDP, "Foreign trade", WDI, "BX.TRF.PWKR.DT.GD.ZS", "nearest", low=0),
    _v("reserves", "Foreign reserves, including gold", "US$", "Foreign trade", WDI, "FI.RES.TOTL.CD", "none", "log"),
    _v("external_debt", "External debt", "US$", "Foreign trade", WDI, "DT.DOD.DECT.CD", "none", "log"),
    _v("public_external_debt", "External debt of the public sector", "US$", "Foreign trade", WDI, "DT.DOD.DPPG.CD", "none", "log"),
    _v("net_primary_income", "Net income from abroad, excluding remittances", "US$", "Foreign trade", WDI, "BN.GSR.FCTY.CD", "none"),
    # Structural factors
    _v("electricity_use", "Electricity use per head", "kWh per year", "Structure", WDI, "EG.USE.ELEC.KH.PC", scale="log"),
    _v("energy_use", "Energy use per head", "kg oil equivalent per year", "Structure", WDI, "EG.USE.PCAP.KG.OE", scale="log"),
    _v("electricity_access", "People with electricity", "% of population", "Structure", WDI, "EG.ELC.ACCS.ZS", scale="logit"),
    _v("research_spending", "Research and development", GDP, "Structure", WDI, "GB.XPD.RSDV.GD.ZS", scale="log"),
    _v("government_effectiveness", "Government effectiveness", "about -2.5 to 2.5", "Structure", WGI, "GOV_WGI_GE.EST", "nearest"),
    _v("rule_of_law", "Rule of law", "about -2.5 to 2.5", "Structure", WGI, "GOV_WGI_RL.EST", "nearest"),
    _v("inequality", "Income inequality (Gini)", "0-100", "Structure", WDI, "SI.POV.GINI", "nearest", low=0, high=100),
    _v("resource_rents", "Income from natural resources", GDP, "Structure", WDI, "NY.GDP.TOTL.RT.ZS", "nearest", low=0),
    # Outside factors
    _v("world_growth", "World GDP growth", "% per year", "Outside factors", WDI, "NY.GDP.MKTP.KD.ZG", "nearest", world=True),
    _v("oil_price", "Crude oil price", "US$ per barrel", "Outside factors", OWID, "crude-oil-prices", "nearest", "log", world=True),
]
BY_NAME = {v.name: v for v in VARIABLES}

# Population series the World Bank also projects to 2050 (its "Population estimates and projections" database)
PROJECTED = ["population", "share_under_15", "share_working_age", "share_over_64", "fertility", "birth_rate", "death_rate", "life_expectancy", "net_migration"]
