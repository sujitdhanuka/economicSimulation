"""Which countries are used to choose settings and which are kept for testing."""

# India is left out, so that it stays a fair test
TRAINING = """
    AGO ALB ARG AUS AUT BEL BFA BGR BOL BRA CAN CHE CHL CHN CIV CMR COL CRI DEU DNK DOM ECU EGY ESP FIN FRA GBR GRC GTM HKG HND HUN IDN IRL IRN
    IRQ ISR ITA JAM JPN KEN KOR LKA MAR MEX MOZ MYS NER NGA NLD NOR NZL PER PHL POL PRT PRY ROU RUS RWA SAU SDN SEN SGP SLV SWE THA TUN TUR TZA
    URY USA VEN ZAF ZMB ZWE
""".split()

# Picked at random. Never used to choose settings, so don't use them for fitting. The forecast ranges do learn from their errors
FINAL_TEST = """
    ARM AZE BDI BEN BGD BIH COD COG CZE ETH GEO GHA GIN HRV HTI JOR KAZ KWT LBN LVA MDG MMR MNG MRT MWI NIC NPL OMN SRB SVK SYR TGO TJK UGA UZB
    VNM
""".split()
