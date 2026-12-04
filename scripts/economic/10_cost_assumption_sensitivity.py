#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_cost_assumption_sensitivity.py

Q04s — COST-ASSUMPTION SENSITIVITY
==================================

QUESTION-LED ROLE
-----------------
Scripts 07-09 established the primary economic result using a fixed restoration-
cost mapping. Q04s now asks:

    Does the conclusion that observation-window sensitivity propagates into
    restoration-investment allocation remain when plausible restoration-cost
    assumptions change?

This script DOES NOT change:
  • the Q03 convergent-degradation diagnosis;
  • the selected land systems;
  • the 10-year LULC stability screen;
  • country jurisdiction;
  • connected-patch feasibility;
  • the Annual/seasonal eligible pixels.

Only the COST ASSUMPTION changes.

This is deliberate: it isolates whether the financial conclusions are being
driven by the chosen intervention-cost mapping rather than by the underlying
spatial reallocation of eligible land.

PRIMARY INPUTS
--------------
Script-08 country-bounded eligible rasters:
    08_eligible_STP_{window}_Pmin{1,10,25}.tif

WINDOWS
-------
    Annual
    Jan_Mar
    Apr_Jun
    Jul_Sep
    Oct_Dec

PRIMARY Pmin
------------
    1 pixel = 6.25 ha

COST SCENARIOS
--------------
P0_PRIMARY
    Cropland   -> Conservation agriculture -> 897.07 US$/ha
    Tree cover -> Forest management        -> 185.26 US$/ha
    Shrubland  -> Grazing management proxy -> 631.17 US$/ha
    Grassland  -> Grazing management       -> 631.17 US$/ha

S1_EQUAL_UNIT_COST
    All included LULCs = 1 US$/ha.
    This is NOT a plausible restoration-cost estimate. It is a structural
    diagnostic: if displacement remains high here, the finding is not created
    by differences among the LULC-specific cost rates.

S2_TREE_PASSIVE_REGEN
    Tree cover cost = 513.04 US$/ha (Passive regeneration);
    all other primary costs unchanged.

S3_TREE_ANR
    Tree cover cost = 803.71 US$/ha (Assisted natural regeneration);
    all other primary costs unchanged.

S4_CROPLAND_AGRONOMIC
    Cropland cost = 1,079.29 US$/ha (Agronomic other);
    all other primary costs unchanged.

S5_COMBINED_ANR_AGRONOMIC
    Tree cover = 803.71 US$/ha (ANR)
    Cropland   = 1,079.29 US$/ha (Agronomic other)
    Shrubland / Grassland remain 631.17 US$/ha.

S6_NO_SHRUBLAND
    Shrubland is excluded from the COSTED financial portfolio.
    This does NOT reclassify the underlying ecological eligibility raster.
    It tests whether the headline financial result depends on treating
    shrubland as a grazing/rangeland-management cost proxy.

SOURCE VALUES
-------------
The restoration-type median costs are the 2024-US$/ha values already adopted
from the Verhoeven et al. (2024) cost database/supplement in this analysis.

INTERPRETATION BOUNDARY
-----------------------
Outputs are prospective direct project-cost scenarios only.

Do NOT interpret them as:
  • realised expenditure;
  • financial loss;
  • wasted investment;
  • restoration benefits;
  • benefit-cost ratios;
  • return on investment.

OUTPUTS
-------
10_cost_sensitivity_scenario_register.csv
10_cost_sensitivity_budget_summary.csv
10_cost_sensitivity_displacement_summary.csv
10_cost_sensitivity_persistence_summary.csv
10_cost_sensitivity_primary_pmin_robustness.csv
10_cost_sensitivity_identity_audit.csv

Designed for direct execution in Spyder / standard Python.
No argparse is used.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio


# Shared primary portfolio configuration, also importable when run standalone.
import sys as _sys
from pathlib import Path as _PortfolioPath
_ProjectDir = _PortfolioPath(__file__).resolve().parents[2]
if str(_ProjectDir) not in _sys.path:
    _sys.path.insert(0, str(_ProjectDir))
from src.portfolio_config import PRIMARY_PMIN, PRIMARY_PMIN_AREA_HA

# =============================================================================
# CONFIG
# =============================================================================

ECONOMIC_OUTPUT_DIR = Path(
    workspace_path('analysis/outputs/economic')
)

WINDOWS = ["Annual", "Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]
SEASONS = ["Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]

PMIN_VALUES = [1, 10, 25]

PIXEL_AREA_HA = 6.25

ELIGIBLE_RASTERS = {
    pmin: {
        w: ECONOMIC_OUTPUT_DIR / f"08_eligible_STP_{w}_Pmin{pmin}.tif"
        for w in WINDOWS
    }
    for pmin in PMIN_VALUES
}

LULC_LABELS = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}

ALL_LULC_CODES = [1, 4, 5, 6]


# =============================================================================
# COST SCENARIOS
# =============================================================================

COST_SCENARIOS = {
    "P0_PRIMARY": {
        "scenario_order": 0,
        "scenario_type": "Primary",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 897.07,
            4: 185.26,
            5: 631.17,
            6: 631.17,
        },
        "description": (
            "Primary Verhoeven-median mapping: conservation agriculture; "
            "forest management; grazing-management proxy for shrubland; "
            "grazing management for grassland."
        ),
    },

    "S1_EQUAL_UNIT_COST": {
        "scenario_order": 1,
        "scenario_type": "Structural diagnostic",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 1.0,
            4: 1.0,
            5: 1.0,
            6: 1.0,
        },
        "description": (
            "Equal 1 US$/ha diagnostic. Not a restoration-cost estimate; "
            "isolates the spatial-allocation effect from cost-rate heterogeneity."
        ),
    },

    "S2_TREE_PASSIVE_REGEN": {
        "scenario_order": 2,
        "scenario_type": "Alternative intervention mapping",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 897.07,
            4: 513.04,
            5: 631.17,
            6: 631.17,
        },
        "description": (
            "Tree cover mapped to Passive regeneration median (513.04 US$/ha); "
            "other primary costs unchanged."
        ),
    },

    "S3_TREE_ANR": {
        "scenario_order": 3,
        "scenario_type": "Alternative intervention mapping",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 897.07,
            4: 803.71,
            5: 631.17,
            6: 631.17,
        },
        "description": (
            "Tree cover mapped to Assisted natural regeneration median "
            "(803.71 US$/ha); other primary costs unchanged."
        ),
    },

    "S4_CROPLAND_AGRONOMIC": {
        "scenario_order": 4,
        "scenario_type": "Alternative intervention mapping",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 1079.29,
            4: 185.26,
            5: 631.17,
            6: 631.17,
        },
        "description": (
            "Cropland mapped to Agronomic other median (1,079.29 US$/ha); "
            "other primary costs unchanged."
        ),
    },

    "S5_COMBINED_ANR_AGRONOMIC": {
        "scenario_order": 5,
        "scenario_type": "Combined alternative mapping",
        "included_lulc": [1, 4, 5, 6],
        "cost_usd_per_ha": {
            1: 1079.29,
            4: 803.71,
            5: 631.17,
            6: 631.17,
        },
        "description": (
            "Combined alternative: Cropland = Agronomic other; "
            "Tree cover = Assisted natural regeneration; "
            "Shrubland/Grassland = grazing management."
        ),
    },

    "S6_NO_SHRUBLAND": {
        "scenario_order": 6,
        "scenario_type": "Eligibility/cost-mapping sensitivity",
        "included_lulc": [1, 4, 6],
        "cost_usd_per_ha": {
            1: 897.07,
            4: 185.26,
            6: 631.17,
        },
        "description": (
            "Shrubland excluded from the costed financial portfolio. "
            "Ecological eligibility rasters are unchanged."
        ),
    },
}


# =============================================================================
# HELPERS
# =============================================================================

def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def pct(num, den):
    if den == 0:
        return np.nan
    return 100.0 * num / den


def financial_compensation_ratio(gain_cost, loss_cost):
    gross = gain_cost + loss_cost
    if gross <= 0:
        return np.nan
    return 1.0 - abs(gain_cost - loss_cost) / gross


def validate_inputs():
    missing = []
    for pmin in PMIN_VALUES:
        for w in WINDOWS:
            path = ELIGIBLE_RASTERS[pmin][w]
            if not path.exists():
                missing.append(str(path))

    if missing:
        print("Missing Script-08 input raster(s):")
        for p in missing:
            print(f"  {p}")
        raise FileNotFoundError(
            "Q04s cannot proceed until all Script-08 Pmin rasters exist."
        )


def empty_counts():
    return defaultdict(int)


def add_counts_by_class(source_arr, mask, target):
    for code in ALL_LULC_CODES:
        target[code] += int((mask & (source_arr == code)).sum())


def count_total(counts, included_codes):
    return sum(int(counts.get(code, 0)) for code in included_codes)


def area_from_counts(counts, included_codes):
    return count_total(counts, included_codes) * PIXEL_AREA_HA


def cost_from_counts(counts, scenario):
    total = 0.0
    included = scenario["included_lulc"]
    costs = scenario["cost_usd_per_ha"]

    for code in included:
        n = int(counts.get(code, 0))
        total += n * PIXEL_AREA_HA * float(costs[code])

    return total


def scenario_sorted_items():
    return sorted(
        COST_SCENARIOS.items(),
        key=lambda kv: kv[1]["scenario_order"],
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    validate_inputs()

    print("=" * 104)
    print("Q04s — COST-ASSUMPTION SENSITIVITY")
    print("=" * 104)
    print("Spatial portfolios are FIXED from Script 08.")
    print("Only cost assumptions change.")
    print(f"Primary Pmin: {PRIMARY_PMIN} pixels = {PRIMARY_PMIN * PIXEL_AREA_HA:.2f} ha")
    print(f"Cost scenarios: {len(COST_SCENARIOS)}")
    print()

    for scenario_id, scenario in scenario_sorted_items():
        print(
            f"{scenario_id:<28} | "
            f"{scenario['scenario_type']:<32} | "
            f"included LULC={scenario['included_lulc']}"
        )

    scenario_register_rows = []

    for scenario_id, scenario in scenario_sorted_items():
        for code in ALL_LULC_CODES:
            included = code in scenario["included_lulc"]
            cost = (
                scenario["cost_usd_per_ha"].get(code, np.nan)
                if included
                else np.nan
            )

            scenario_register_rows.append([
                scenario["scenario_order"],
                scenario_id,
                scenario["scenario_type"],
                code,
                LULC_LABELS[code],
                included,
                cost,
                scenario["description"],
            ])

    # Extract spatial counts once per Pmin, then apply all cost scenarios.
    spatial_evidence = {}

    for pmin in PMIN_VALUES:

        print()
        print("-" * 104)
        print(
            f"Extracting fixed spatial evidence for Pmin={pmin} "
            f"({pmin * PIXEL_AREA_HA:.2f} ha)"
        )
        print("-" * 104)

        window_counts = {w: empty_counts() for w in WINDOWS}

        pair_counts = {
            season: {
                "R": empty_counts(),
                "L": empty_counts(),
                "G": empty_counts(),
            }
            for season in SEASONS
        }

        persistence_counts = {q: empty_counts() for q in range(5)}

        paths = ELIGIBLE_RASTERS[pmin]

        with ExitStack() as stack:

            srcs = {
                w: stack.enter_context(rasterio.open(paths[w]))
                for w in WINDOWS
            }

            ref = srcs["Annual"]

            for w in WINDOWS:
                if not same_grid(ref, srcs[w]):
                    raise ValueError(
                        f"Pmin={pmin}: grid mismatch for {w}."
                    )

            nblocks = 0

            for _, block_window in ref.block_windows(1):

                nblocks += 1

                arrs = {
                    w: srcs[w].read(1, window=block_window)
                    for w in WINDOWS
                }

                for w, arr in arrs.items():
                    bad = (
                        (arr != 0)
                        & ~np.isin(arr, ALL_LULC_CODES)
                    )

                    if bad.any():
                        vals = np.unique(arr[bad]).tolist()
                        raise ValueError(
                            f"Pmin={pmin}, {w}: unexpected values {vals}"
                        )

                annual = arrs["Annual"]
                annual_mask = annual > 0

                for w, arr in arrs.items():
                    add_counts_by_class(
                        arr,
                        arr > 0,
                        window_counts[w],
                    )

                for season in SEASONS:

                    season_arr = arrs[season]
                    season_mask = season_arr > 0

                    retained = annual_mask & season_mask
                    annual_only = annual_mask & ~season_mask
                    seasonal_only = ~annual_mask & season_mask

                    mismatch = retained & (annual != season_arr)

                    if mismatch.any():
                        raise RuntimeError(
                            f"Pmin={pmin}, {season}: retained pixels have "
                            "different LULC codes between Annual and season."
                        )

                    add_counts_by_class(
                        annual,
                        retained,
                        pair_counts[season]["R"],
                    )

                    add_counts_by_class(
                        annual,
                        annual_only,
                        pair_counts[season]["L"],
                    )

                    add_counts_by_class(
                        season_arr,
                        seasonal_only,
                        pair_counts[season]["G"],
                    )

                q = np.zeros(
                    annual.shape,
                    dtype=np.uint8,
                )

                for season in SEASONS:
                    q += (arrs[season] > 0).astype(np.uint8)

                for qval in range(5):
                    mask = annual_mask & (q == qval)
                    add_counts_by_class(
                        annual,
                        mask,
                        persistence_counts[qval],
                    )

                if nblocks % 250 == 0:
                    print(f"Processed {nblocks:,} blocks")

        spatial_evidence[pmin] = {
            "window_counts": window_counts,
            "pair_counts": pair_counts,
            "persistence_counts": persistence_counts,
        }

    budget_rows = []
    displacement_rows = []
    persistence_rows = []
    identity_rows = []
    primary_metrics = defaultdict(dict)

    for scenario_id, scenario in scenario_sorted_items():

        print()
        print("=" * 104)
        print(f"SCENARIO: {scenario_id}")
        print("=" * 104)

        for pmin in PMIN_VALUES:

            evidence = spatial_evidence[pmin]
            window_counts = evidence["window_counts"]
            pair_counts = evidence["pair_counts"]
            persistence_counts = evidence["persistence_counts"]

            budgets = {}
            areas = {}
            pixels = {}

            for w in WINDOWS:

                counts = window_counts[w]

                pixels[w] = count_total(
                    counts,
                    scenario["included_lulc"],
                )

                areas[w] = area_from_counts(
                    counts,
                    scenario["included_lulc"],
                )

                budgets[w] = cost_from_counts(
                    counts,
                    scenario,
                )

            annual_budget = budgets["Annual"]
            annual_area = areas["Annual"]

            for w in WINDOWS:

                budget_rows.append([
                    scenario["scenario_order"],
                    scenario_id,
                    scenario["scenario_type"],
                    pmin,
                    pmin * PIXEL_AREA_HA,
                    pmin == PRIMARY_PMIN,
                    w,
                    pixels[w],
                    areas[w],
                    budgets[w],
                    budgets[w] / 1e9,
                    (
                        budgets[w] / areas[w]
                        if areas[w] > 0
                        else np.nan
                    ),
                    budgets[w] - annual_budget,
                    pct(
                        budgets[w] - annual_budget,
                        annual_budget,
                    ),
                    areas[w] - annual_area,
                    pct(
                        areas[w] - annual_area,
                        annual_area,
                    ),
                ])

            for season in SEASONS:

                R_counts = pair_counts[season]["R"]
                L_counts = pair_counts[season]["L"]
                G_counts = pair_counts[season]["G"]

                R_px = count_total(
                    R_counts,
                    scenario["included_lulc"],
                )
                L_px = count_total(
                    L_counts,
                    scenario["included_lulc"],
                )
                G_px = count_total(
                    G_counts,
                    scenario["included_lulc"],
                )

                R_cost = cost_from_counts(R_counts, scenario)
                L_cost = cost_from_counts(L_counts, scenario)
                G_cost = cost_from_counts(G_counts, scenario)

                annual_B = annual_budget
                season_B = budgets[season]

                gross_D = L_cost + G_cost
                net_delta = season_B - annual_B

                annual_retention = pct(R_cost, annual_B)
                season_overlap = pct(R_cost, season_B)

                union_cost = R_cost + L_cost + G_cost

                weighted_jaccard = (
                    R_cost / union_cost
                    if union_cost > 0
                    else np.nan
                )

                compensation = financial_compensation_ratio(
                    G_cost,
                    L_cost,
                )

                displacement_rows.append([
                    scenario["scenario_order"],
                    scenario_id,
                    scenario["scenario_type"],
                    pmin,
                    pmin * PIXEL_AREA_HA,
                    pmin == PRIMARY_PMIN,
                    season,
                    annual_B,
                    season_B,
                    net_delta,
                    pct(net_delta, annual_B),
                    R_px,
                    R_px * PIXEL_AREA_HA,
                    R_cost,
                    L_px,
                    L_px * PIXEL_AREA_HA,
                    L_cost,
                    G_px,
                    G_px * PIXEL_AREA_HA,
                    G_cost,
                    gross_D,
                    pct(gross_D, annual_B),
                    annual_retention,
                    season_overlap,
                    weighted_jaccard,
                    compensation,
                ])

                annual_identity_error = (
                    annual_B - (R_cost + L_cost)
                )
                season_identity_error = (
                    season_B - (R_cost + G_cost)
                )
                delta_identity_error = (
                    net_delta - (G_cost - L_cost)
                )

                identity_rows.append([
                    scenario_id,
                    pmin,
                    season,
                    annual_identity_error,
                    season_identity_error,
                    delta_identity_error,
                    abs(annual_identity_error) < 0.01,
                    abs(season_identity_error) < 0.01,
                    abs(delta_identity_error) < 0.01,
                ])

                if pmin == PRIMARY_PMIN:
                    primary_metrics[season][scenario_id] = {
                        "scenario_type": scenario["scenario_type"],
                        "net_budget_change_pct": pct(
                            net_delta,
                            annual_B,
                        ),
                        "gross_displacement_pct": pct(
                            gross_D,
                            annual_B,
                        ),
                        "annual_retention_pct": annual_retention,
                        "season_overlap_pct": season_overlap,
                        "weighted_jaccard": weighted_jaccard,
                        "fcr": compensation,
                        "annual_budget_usd": annual_B,
                        "season_budget_usd": season_B,
                    }

            for qval in range(5):

                counts = persistence_counts[qval]

                n = count_total(
                    counts,
                    scenario["included_lulc"],
                )

                area = area_from_counts(
                    counts,
                    scenario["included_lulc"],
                )

                cost = cost_from_counts(
                    counts,
                    scenario,
                )

                persistence_rows.append([
                    scenario["scenario_order"],
                    scenario_id,
                    scenario["scenario_type"],
                    pmin,
                    pmin * PIXEL_AREA_HA,
                    pmin == PRIMARY_PMIN,
                    qval,
                    n,
                    area,
                    cost,
                    cost / 1e9,
                    pct(cost, annual_budget),
                ])

        print(
            f"Primary Pmin={PRIMARY_PMIN} Annual cost: "
            f"${primary_metrics['Jan_Mar'][scenario_id]['annual_budget_usd']/1e9:,.3f} B"
        )

        for season in SEASONS:
            m = primary_metrics[season][scenario_id]
            print(
                f"  {season:<8} "
                f"Δbudget={m['net_budget_change_pct']:>8.2f}% | "
                f"gross displacement={m['gross_displacement_pct']:>8.2f}% | "
                f"Annual retention={m['annual_retention_pct']:>8.2f}% | "
                f"FCR={m['fcr']:.3f}"
            )

    robustness_rows = []

    plausible_ids = [
        sid
        for sid, sc in scenario_sorted_items()
        if sid != "S1_EQUAL_UNIT_COST"
    ]

    all_ids = [
        sid for sid, _ in scenario_sorted_items()
    ]

    for season in SEASONS:

        for group_name, ids in [
            ("All scenarios", all_ids),
            ("Monetary scenarios excluding equal-unit diagnostic", plausible_ids),
        ]:

            metrics = [
                primary_metrics[season][sid]
                for sid in ids
            ]

            net_vals = np.array(
                [m["net_budget_change_pct"] for m in metrics],
                dtype=float,
            )
            gross_vals = np.array(
                [m["gross_displacement_pct"] for m in metrics],
                dtype=float,
            )
            ret_vals = np.array(
                [m["annual_retention_pct"] for m in metrics],
                dtype=float,
            )
            jac_vals = np.array(
                [m["weighted_jaccard"] for m in metrics],
                dtype=float,
            )
            fcr_vals = np.array(
                [m["fcr"] for m in metrics],
                dtype=float,
            )

            def min_sid(key):
                return min(
                    ids,
                    key=lambda sid: primary_metrics[season][sid][key],
                )

            def max_sid(key):
                return max(
                    ids,
                    key=lambda sid: primary_metrics[season][sid][key],
                )

            robustness_rows.append([
                PRIMARY_PMIN,
                PRIMARY_PMIN * PIXEL_AREA_HA,
                season,
                group_name,
                len(ids),
                float(np.nanmin(net_vals)),
                min_sid("net_budget_change_pct"),
                float(np.nanmax(net_vals)),
                max_sid("net_budget_change_pct"),
                float(np.nanmin(gross_vals)),
                min_sid("gross_displacement_pct"),
                float(np.nanmax(gross_vals)),
                max_sid("gross_displacement_pct"),
                float(np.nanmin(ret_vals)),
                min_sid("annual_retention_pct"),
                float(np.nanmax(ret_vals)),
                max_sid("annual_retention_pct"),
                float(np.nanmin(jac_vals)),
                min_sid("weighted_jaccard"),
                float(np.nanmax(jac_vals)),
                max_sid("weighted_jaccard"),
                float(np.nanmin(fcr_vals)),
                min_sid("fcr"),
                float(np.nanmax(fcr_vals)),
                max_sid("fcr"),
            ])

    out_register = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_scenario_register.csv"
    )

    with out_register.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_order",
            "scenario_id",
            "scenario_type",
            "lulc_code",
            "lulc_label",
            "included_in_costed_portfolio",
            "cost_2024_usd_per_ha",
            "scenario_description",
        ])
        w.writerows(scenario_register_rows)

    out_budget = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_budget_summary.csv"
    )

    with out_budget.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_order",
            "scenario_id",
            "scenario_type",
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "window",
            "costed_pixels",
            "costed_area_ha",
            "prospective_cost_2024_usd",
            "prospective_cost_2024_usd_billions",
            "weighted_cost_usd_per_ha",
            "delta_cost_from_annual_usd",
            "delta_cost_from_annual_pct",
            "delta_costed_area_from_annual_ha",
            "delta_costed_area_from_annual_pct",
        ])
        w.writerows(budget_rows)

    out_displacement = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_displacement_summary.csv"
    )

    with out_displacement.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_order",
            "scenario_id",
            "scenario_type",
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "season",
            "annual_budget_usd",
            "season_budget_usd",
            "net_budget_change_usd",
            "net_budget_change_pct_annual",
            "retained_pixels_R",
            "retained_area_ha_R",
            "retained_cost_usd_R",
            "annual_only_pixels_L",
            "annual_only_area_ha_L",
            "annual_only_cost_usd_L",
            "seasonal_only_pixels_G",
            "seasonal_only_area_ha_G",
            "seasonal_only_cost_usd_G",
            "gross_portfolio_displacement_usd_D",
            "gross_displacement_pct_annual_budget",
            "cost_weighted_annual_portfolio_retention_pct",
            "cost_weighted_season_portfolio_overlap_pct",
            "cost_weighted_jaccard",
            "financial_compensation_ratio",
        ])
        w.writerows(displacement_rows)

    out_persistence = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_persistence_summary.csv"
    )

    with out_persistence.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_order",
            "scenario_id",
            "scenario_type",
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "seasonal_reproduction_count_q",
            "annual_costed_pixels",
            "annual_costed_area_ha",
            "annual_prospective_cost_usd",
            "annual_prospective_cost_usd_billions",
            "pct_of_annual_portfolio_cost",
        ])
        w.writerows(persistence_rows)

    out_robustness = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_primary_pmin_robustness.csv"
    )

    with out_robustness.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "pmin_area_ha",
            "season",
            "scenario_group",
            "n_scenarios",
            "min_net_budget_change_pct",
            "min_net_budget_change_scenario",
            "max_net_budget_change_pct",
            "max_net_budget_change_scenario",
            "min_gross_displacement_pct_annual_budget",
            "min_gross_displacement_scenario",
            "max_gross_displacement_pct_annual_budget",
            "max_gross_displacement_scenario",
            "min_annual_portfolio_retention_pct",
            "min_retention_scenario",
            "max_annual_portfolio_retention_pct",
            "max_retention_scenario",
            "min_cost_weighted_jaccard",
            "min_jaccard_scenario",
            "max_cost_weighted_jaccard",
            "max_jaccard_scenario",
            "min_financial_compensation_ratio",
            "min_fcr_scenario",
            "max_financial_compensation_ratio",
            "max_fcr_scenario",
        ])
        w.writerows(robustness_rows)

    out_audit = (
        ECONOMIC_OUTPUT_DIR
        / "10_cost_sensitivity_identity_audit.csv"
    )

    with out_audit.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_id",
            "pmin_pixels",
            "season",
            "annual_identity_error_usd",
            "season_identity_error_usd",
            "delta_identity_error_usd",
            "annual_identity_pass_under_1cent",
            "season_identity_pass_under_1cent",
            "delta_identity_pass_under_1cent",
        ])
        w.writerows(identity_rows)

    failed = [
        row for row in identity_rows
        if not (row[6] and row[7] and row[8])
    ]

    print()
    print("=" * 104)
    print("SCRIPT 10 COMPLETE — COST-ASSUMPTION SENSITIVITY")
    print("=" * 104)
    print(f"Scenario register: {out_register}")
    print(f"Budget summary:    {out_budget}")
    print(f"Displacement:      {out_displacement}")
    print(f"Persistence:       {out_persistence}")
    print(f"Robustness:        {out_robustness}")
    print(f"Identity audit:    {out_audit}")
    print()

    if failed:
        print(f"STATUS: REVIEW REQUIRED — {len(failed)} accounting identity failures.")
        raise RuntimeError(
            "One or more economic accounting identities failed."
        )
    else:
        print("STATUS: PASS")
        print(
            "All monetary accounting identities reproduce exactly to < US$0.01."
        )

    print()
    print(
        "Primary interpretation target: determine whether low Annual spatial "
        "retention and large gross portfolio displacement persist across "
        "alternative cost assumptions, especially the equal-unit diagnostic "
        "and no-Shrubland sensitivity."
    )


if __name__ == "__main__":
    main()

# %%
