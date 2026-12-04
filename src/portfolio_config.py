"""Version 4: one-pixel primary restoration-screening scenario (6.25 ha).

Pmin=1 is a raster-pixel eligibility scenario, NOT proof every site is a
feasible stand-alone restoration project. Country/LULC/STP screens remain.
Pmin=10 and 25 remain sensitivity checks, no change to unit costs.
"""
PRIMARY_PMIN = 1
PIXEL_AREA_HA = 6.25
PRIMARY_PMIN_AREA_HA = PRIMARY_PMIN * PIXEL_AREA_HA
PMIN_VALUES = (1, 10, 25)
PRIMARY_PORTFOLIO_LABEL = "Pmin1 pixel-eligible portfolio"
