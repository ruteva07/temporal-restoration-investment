#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_economic_portfolio_evidence.py

Q04 ECONOMIC EXTENSION — COST-WEIGHTED RESTORATION-INVESTMENT EXPOSURE
======================================================================

QUESTION-LED ROLE
-----------------
Scripts 07-08 have already fixed and tested the spatial decision chain:

    Q03 convergent degradation
      -> selected land systems
      -> stable 10-year land-system history
      -> deterministic country jurisdiction
      -> connected-patch feasibility Pmin={1,10,25}.

Q04b-Q04e now ask how observation-window sensitivity propagates into
PROSPECTIVE DIRECT RESTORATION PROJECT COST and its geographic allocation.

PRIMARY COST SCENARIO
---------------------
Costs are fixed by current land-system class and DO NOT change between Annual
and seasonal observation windows.

2024 US$/ha, using Verhoeven et al. (2024) restoration-type medians:

    LULC 1 Cropland   -> Conservation agriculture -> 897.07 US$/ha
    LULC 4 Tree cover -> Forest management        -> 185.26 US$/ha
    LULC 5 Shrubland  -> Grazing management proxy -> 631.17 US$/ha
    LULC 6 Grassland  -> Grazing management       -> 631.17 US$/ha

Each 250-m analysis pixel = 6.25 ha.

IMPORTANT INTERPRETATION BOUNDARY
---------------------------------
These are SCENARIO-BASED prospective direct project-cost requirements.

Do NOT interpret them as:
  • realised expenditure,
  • realised financial loss,
  • wasted investment,
  • full social/economic cost,
  • benefit-cost ratio,
  • return on investment,
  • restoration success.

Opportunity costs and restoration benefits are not included.

PRIMARY SPATIAL FEASIBILITY
---------------------------
Pmin = 1 pixel = 6.25 ha.

Pmin = 10 and Pmin = 25 are spatial-feasibility sensitivity scenarios.

ECONOMIC QUESTIONS
------------------
Q04b — Budget sensitivity
    How much does total prospective direct project cost differ between Annual
    and each seasonal observation window?

Q04c — Cost-weighted portfolio displacement
    For Annual versus each season:
      R = retained in both
      L = Annual-only
      G = seasonal-only
      D = L + G (gross cost-weighted portfolio displacement)

    Identities:
      B_Annual = R + L
      B_Season = R + G
      Delta B  = G - L

    Cost-weighted Annual portfolio retention:
      PR = 100 * R / B_Annual

    Cost-weighted compensation ratio:
      FCR = 1 - abs(G-L)/(G+L), where G+L > 0

    FCR near 1 means Annual-only and seasonal-only costs are similar in
    magnitude, so a small net budget change may conceal large geographic
    displacement.

Q04d — Persistence-stratified Annual exposure
    For each Annual portfolio pixel:
      q_i = number of seasonal portfolios (0..4) in which that pixel survives
            under the SAME Pmin.

    Costs are aggregated by q=0,1,2,3,4.
    q is empirical reproduction frequency, NOT probability of error.

Q04e — Distributional exposure
    For the PRIMARY Pmin=1 scenario, report prospective cost by country and
    cost-weighted Annual-only / seasonal-only displacement by country.

OUTPUTS
-------
09_cost_scenario_register.csv
09_portfolio_budget_summary.csv
09_portfolio_budget_by_lulc.csv
09_portfolio_displacement_summary.csv
09_portfolio_displacement_by_lulc.csv
09_annual_persistence_exposure.csv
09_annual_persistence_exposure_by_lulc.csv
09_primary_country_portfolio.csv
09_primary_country_displacement.csv
09_economic_identity_audit.csv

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

COUNTRY_ID_RASTER = ECONOMIC_OUTPUT_DIR / "08_country_id_EA250m.tif"
COUNTRY_LOOKUP_CSV = ECONOMIC_OUTPUT_DIR / "08_country_id_lookup.csv"

ELIGIBLE_RASTERS = {
    pmin: {
        w: ECONOMIC_OUTPUT_DIR / f"08_eligible_STP_{w}_Pmin{pmin}.tif"
        for w in WINDOWS
    }
    for pmin in PMIN_VALUES
}

# Primary Verhoeven-based cost scenario.
# Cost is fixed by current land-system class across all observation windows.
COST_SCENARIO = {
    1: {
        "lulc_label": "Cropland",
        "restoration_category": "Conservation agriculture",
        "cost_usd_per_ha": 897.07,
        "mapping_note": "Primary within-cropland sustainable land management scenario",
    },
    4: {
        "lulc_label": "Tree cover",
        "restoration_category": "Forest management",
        "cost_usd_per_ha": 185.26,
        "mapping_note": "Primary within-existing-tree-cover management scenario",
    },
    5: {
        "lulc_label": "Shrubland",
        "restoration_category": "Grazing management",
        "cost_usd_per_ha": 631.17,
        "mapping_note": "Rangeland-management proxy; test removal/alternative later",
    },
    6: {
        "lulc_label": "Grassland",
        "restoration_category": "Grazing management",
        "cost_usd_per_ha": 631.17,
        "mapping_note": "Primary grassland/rangeland management scenario",
    },
}

VALID_LULC_CODES = sorted(COST_SCENARIO)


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


def fcr(gain_cost, loss_cost):
    gross = gain_cost + loss_cost
    if gross <= 0:
        return np.nan
    return 1.0 - abs(gain_cost - loss_cost) / gross


def load_country_lookup():
    if not COUNTRY_LOOKUP_CSV.exists():
        raise FileNotFoundError(
            f"Country lookup not found:\n{COUNTRY_LOOKUP_CSV}"
        )

    lookup = {}
    with COUNTRY_LOOKUP_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            lookup[int(row["country_id"])] = str(row["country"])

    if not lookup:
        raise ValueError("Country lookup is empty.")

    return lookup


def validate_inputs():
    missing = []

    if not COUNTRY_ID_RASTER.exists():
        missing.append(str(COUNTRY_ID_RASTER))

    if not COUNTRY_LOOKUP_CSV.exists():
        missing.append(str(COUNTRY_LOOKUP_CSV))

    for pmin in PMIN_VALUES:
        for w in WINDOWS:
            p = ELIGIBLE_RASTERS[pmin][w]
            if not p.exists():
                missing.append(str(p))

    if missing:
        print("Missing required input(s):")
        for p in missing:
            print(f"  {p}")
        raise FileNotFoundError(
            "Script 09 cannot proceed until all Script-08 outputs exist."
        )


def cost_per_pixel(code):
    return COST_SCENARIO[code]["cost_usd_per_ha"] * PIXEL_AREA_HA


def aggregate_mask_by_lulc(arr, mask, counts_dict):
    """
    Update a dict keyed by LULC code with pixel counts.
    """
    for code in VALID_LULC_CODES:
        counts_dict[code] += int((mask & (arr == code)).sum())


def monetary_from_counts(counts):
    total = 0.0
    for code, n in counts.items():
        total += n * cost_per_pixel(code)
    return total


# =============================================================================
# MAIN
# =============================================================================

def main():

    validate_inputs()
    country_lookup = load_country_lookup()

    print("=" * 102)
    print("Q04b-Q04e — COST-WEIGHTED RESTORATION-INVESTMENT EXPOSURE")
    print("=" * 102)
    print("Cost basis: 2024 US$/ha; fixed across observation windows")
    print(f"Pixel area: {PIXEL_AREA_HA} ha")
    print(f"Primary Pmin: {PRIMARY_PMIN} pixels = {PRIMARY_PMIN * PIXEL_AREA_HA:.2f} ha")
    print()
    for code in VALID_LULC_CODES:
        s = COST_SCENARIO[code]
        print(
            f"  LULC {code} {s['lulc_label']}: "
            f"{s['restoration_category']} | "
            f"${s['cost_usd_per_ha']:,.2f}/ha"
        )

    # -------------------------------------------------------------------------
    # Write the cost-scenario register first.
    # -------------------------------------------------------------------------
    out_cost_register = (
        ECONOMIC_OUTPUT_DIR
        / "09_cost_scenario_register.csv"
    )

    with out_cost_register.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "lulc_code",
            "lulc_label",
            "restoration_category",
            "cost_2024_usd_per_ha",
            "pixel_area_ha",
            "cost_2024_usd_per_pixel",
            "mapping_note",
        ])

        for code in VALID_LULC_CODES:
            s = COST_SCENARIO[code]
            w.writerow([
                code,
                s["lulc_label"],
                s["restoration_category"],
                s["cost_usd_per_ha"],
                PIXEL_AREA_HA,
                cost_per_pixel(code),
                s["mapping_note"],
            ])

    # Output accumulators.
    budget_rows = []
    budget_lulc_rows = []
    displacement_rows = []
    displacement_lulc_rows = []
    persistence_rows = []
    persistence_lulc_rows = []
    country_portfolio_rows = []
    country_displacement_rows = []
    audit_rows = []

    # =========================================================================
    # PMIN LOOP
    # =========================================================================
    for pmin in PMIN_VALUES:

        print()
        print("=" * 102)
        print(
            f"PMIN = {pmin} pixels "
            f"({pmin * PIXEL_AREA_HA:.2f} ha)"
            + ("  [PRIMARY]" if pmin == PRIMARY_PMIN else "")
        )
        print("=" * 102)

        paths = ELIGIBLE_RASTERS[pmin]

        with ExitStack() as stack:

            srcs = {
                w: stack.enter_context(rasterio.open(paths[w]))
                for w in WINDOWS
            }

            country_ds = stack.enter_context(
                rasterio.open(COUNTRY_ID_RASTER)
            )

            ref = srcs["Annual"]

            for w in WINDOWS:
                if not same_grid(ref, srcs[w]):
                    raise ValueError(
                        f"Pmin={pmin}: raster grid mismatch for {w}."
                    )

            if not same_grid(ref, country_ds):
                raise ValueError(
                    f"Pmin={pmin}: country-ID raster grid mismatch."
                )

            # ---------------------------------------------
            # Aggregators
            # ---------------------------------------------
            window_counts = {
                w: defaultdict(int)
                for w in WINDOWS
            }

            # Pairwise Annual vs season counts by class.
            pair_counts = {
                s: {
                    "R": defaultdict(int),
                    "L": defaultdict(int),
                    "G": defaultdict(int),
                }
                for s in SEASONS
            }

            # Persistence q=0..4 among Annual pixels.
            persistence_counts = {
                q: defaultdict(int)
                for q in range(5)
            }

            # Primary Pmin country distributions.
            country_window_counts = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
            # key: window -> country_id -> lulc -> count

            country_pair_counts = defaultdict(
                lambda: defaultdict(
                    lambda: {
                        "R": defaultdict(int),
                        "L": defaultdict(int),
                        "G": defaultdict(int),
                    }
                )
            )
            # key: season -> country_id -> R/L/G -> lulc -> count

            nblocks = 0

            for _, window in ref.block_windows(1):

                nblocks += 1

                arrs = {
                    w: srcs[w].read(1, window=window)
                    for w in WINDOWS
                }

                cid = country_ds.read(1, window=window)

                # Validate categorical values.
                for w in WINDOWS:
                    a = arrs[w]
                    bad = (
                        (a != 0)
                        & ~np.isin(a, VALID_LULC_CODES)
                    )
                    if bad.any():
                        vals = np.unique(a[bad]).tolist()
                        raise ValueError(
                            f"Pmin={pmin}, {w}: unexpected raster values {vals}"
                        )

                annual_arr = arrs["Annual"]
                annual_mask = annual_arr > 0

                # -------------------------------------------------------------
                # Q04b: budget by window and LULC
                # -------------------------------------------------------------
                for w in WINDOWS:
                    a = arrs[w]
                    m = a > 0
                    aggregate_mask_by_lulc(
                        a,
                        m,
                        window_counts[w],
                    )

                # -------------------------------------------------------------
                # Q04c: Annual vs season displacement
                # -------------------------------------------------------------
                for season in SEASONS:

                    season_arr = arrs[season]
                    season_mask = season_arr > 0

                    retained = annual_mask & season_mask
                    annual_only = annual_mask & ~season_mask
                    seasonal_only = ~annual_mask & season_mask

                    # LULC is static across windows; annual_arr supplies class
                    # for R/L and seasonal_arr supplies class for G.
                    aggregate_mask_by_lulc(
                        annual_arr,
                        retained,
                        pair_counts[season]["R"],
                    )
                    aggregate_mask_by_lulc(
                        annual_arr,
                        annual_only,
                        pair_counts[season]["L"],
                    )
                    aggregate_mask_by_lulc(
                        season_arr,
                        seasonal_only,
                        pair_counts[season]["G"],
                    )

                # -------------------------------------------------------------
                # Q04d: Annual persistence q=0..4
                # -------------------------------------------------------------
                q = np.zeros(
                    annual_arr.shape,
                    dtype=np.uint8,
                )

                for season in SEASONS:
                    q += (arrs[season] > 0).astype(np.uint8)

                for qval in range(5):
                    qm = annual_mask & (q == qval)
                    aggregate_mask_by_lulc(
                        annual_arr,
                        qm,
                        persistence_counts[qval],
                    )

                # -------------------------------------------------------------
                # Q04e: PRIMARY Pmin country analysis
                # -------------------------------------------------------------
                if pmin == PRIMARY_PMIN:

                    valid_country = cid > 0

                    # Every Pmin raster should already be jurisdiction-bounded.
                    for w in WINDOWS:
                        a = arrs[w]
                        eligible_without_country = (a > 0) & ~valid_country
                        if eligible_without_country.any():
                            raise RuntimeError(
                                f"{w}: Pmin={pmin} contains eligible pixels "
                                "without a country ID."
                            )

                    ids = np.unique(cid[annual_mask | np.logical_or.reduce(
                        [(arrs[s] > 0) for s in SEASONS]
                    )])

                    ids = ids[ids > 0]

                    # Window-country-LULC counts.
                    for w in WINDOWS:
                        a = arrs[w]
                        m = a > 0

                        if not m.any():
                            continue

                        # Encode country and LULC to aggregate in one unique().
                        encoded = (
                            cid[m].astype(np.int64) * 16
                            + a[m].astype(np.int64)
                        )

                        keys, freqs = np.unique(
                            encoded,
                            return_counts=True,
                        )

                        for key, freq in zip(
                            keys.tolist(),
                            freqs.tolist(),
                        ):
                            country_id = int(key // 16)
                            code = int(key % 16)
                            country_window_counts[w][country_id][code] += int(freq)

                    # Pairwise country displacement.
                    for season in SEASONS:

                        season_arr = arrs[season]
                        season_mask = season_arr > 0

                        masks_and_sources = {
                            "R": (
                                annual_mask & season_mask,
                                annual_arr,
                            ),
                            "L": (
                                annual_mask & ~season_mask,
                                annual_arr,
                            ),
                            "G": (
                                ~annual_mask & season_mask,
                                season_arr,
                            ),
                        }

                        for component, (m, source_arr) in masks_and_sources.items():

                            if not m.any():
                                continue

                            encoded = (
                                cid[m].astype(np.int64) * 16
                                + source_arr[m].astype(np.int64)
                            )

                            keys, freqs = np.unique(
                                encoded,
                                return_counts=True,
                            )

                            for key, freq in zip(
                                keys.tolist(),
                                freqs.tolist(),
                            ):
                                country_id = int(key // 16)
                                code = int(key % 16)

                                country_pair_counts[
                                    season
                                ][country_id][component][code] += int(freq)

                if nblocks % 250 == 0:
                    print(f"Processed {nblocks:,} blocks")

        # =====================================================================
        # Q04b: Budget summary
        # =====================================================================

        window_budget = {}
        window_area = {}
        window_pixels = {}

        for w in WINDOWS:

            counts = window_counts[w]

            total_pixels = sum(counts.values())
            area_ha = total_pixels * PIXEL_AREA_HA
            total_cost = monetary_from_counts(counts)

            window_pixels[w] = total_pixels
            window_area[w] = area_ha
            window_budget[w] = total_cost

        annual_cost = window_budget["Annual"]
        annual_area = window_area["Annual"]

        for w in WINDOWS:

            total_cost = window_budget[w]
            area_ha = window_area[w]

            budget_rows.append([
                pmin,
                pmin * PIXEL_AREA_HA,
                pmin == PRIMARY_PMIN,
                w,
                window_pixels[w],
                area_ha,
                total_cost,
                total_cost / 1e9,
                (
                    total_cost / area_ha
                    if area_ha > 0
                    else np.nan
                ),
                total_cost - annual_cost,
                pct(
                    total_cost - annual_cost,
                    annual_cost,
                ),
                area_ha - annual_area,
                pct(
                    area_ha - annual_area,
                    annual_area,
                ),
            ])

            for code in VALID_LULC_CODES:
                n = window_counts[w][code]
                area = n * PIXEL_AREA_HA
                cost = n * cost_per_pixel(code)

                budget_lulc_rows.append([
                    pmin,
                    w,
                    code,
                    COST_SCENARIO[code]["lulc_label"],
                    COST_SCENARIO[code]["restoration_category"],
                    COST_SCENARIO[code]["cost_usd_per_ha"],
                    n,
                    area,
                    cost,
                    cost / 1e9,
                    pct(cost, total_cost),
                    pct(area, area_ha),
                ])

        # =====================================================================
        # Q04c: Cost-weighted displacement
        # =====================================================================

        for season in SEASONS:

            R_counts = pair_counts[season]["R"]
            L_counts = pair_counts[season]["L"]
            G_counts = pair_counts[season]["G"]

            R_px = sum(R_counts.values())
            L_px = sum(L_counts.values())
            G_px = sum(G_counts.values())

            R_cost = monetary_from_counts(R_counts)
            L_cost = monetary_from_counts(L_counts)
            G_cost = monetary_from_counts(G_counts)

            annual_B = window_budget["Annual"]
            season_B = window_budget[season]

            D_cost = L_cost + G_cost
            delta_cost = season_B - annual_B
            identity_delta = G_cost - L_cost

            annual_identity_error = annual_B - (R_cost + L_cost)
            season_identity_error = season_B - (R_cost + G_cost)
            delta_identity_error = delta_cost - identity_delta

            displacement_rows.append([
                pmin,
                pmin * PIXEL_AREA_HA,
                pmin == PRIMARY_PMIN,
                season,
                annual_B,
                season_B,
                delta_cost,
                pct(delta_cost, annual_B),
                R_px,
                R_px * PIXEL_AREA_HA,
                R_cost,
                L_px,
                L_px * PIXEL_AREA_HA,
                L_cost,
                G_px,
                G_px * PIXEL_AREA_HA,
                G_cost,
                D_cost,
                pct(D_cost, annual_B),
                pct(R_cost, annual_B),
                pct(R_cost, season_B),
                (
                    R_cost / (
                        R_cost + L_cost + G_cost
                    )
                    if (R_cost + L_cost + G_cost) > 0
                    else np.nan
                ),
                fcr(G_cost, L_cost),
            ])

            audit_rows.append([
                pmin,
                season,
                annual_identity_error,
                season_identity_error,
                delta_identity_error,
                abs(annual_identity_error) < 0.01,
                abs(season_identity_error) < 0.01,
                abs(delta_identity_error) < 0.01,
            ])

            for code in VALID_LULC_CODES:

                rn = R_counts[code]
                ln = L_counts[code]
                gn = G_counts[code]

                displacement_lulc_rows.append([
                    pmin,
                    season,
                    code,
                    COST_SCENARIO[code]["lulc_label"],
                    COST_SCENARIO[code]["cost_usd_per_ha"],
                    rn,
                    rn * PIXEL_AREA_HA,
                    rn * cost_per_pixel(code),
                    ln,
                    ln * PIXEL_AREA_HA,
                    ln * cost_per_pixel(code),
                    gn,
                    gn * PIXEL_AREA_HA,
                    gn * cost_per_pixel(code),
                ])

        # =====================================================================
        # Q04d: Annual persistence exposure
        # =====================================================================

        annual_total_cost = window_budget["Annual"]
        annual_total_pixels = window_pixels["Annual"]

        for qval in range(5):

            counts = persistence_counts[qval]
            n = sum(counts.values())
            cost = monetary_from_counts(counts)

            persistence_rows.append([
                pmin,
                pmin * PIXEL_AREA_HA,
                pmin == PRIMARY_PMIN,
                qval,
                n,
                n * PIXEL_AREA_HA,
                cost,
                cost / 1e9,
                pct(n, annual_total_pixels),
                pct(cost, annual_total_cost),
            ])

            for code in VALID_LULC_CODES:

                cn = counts[code]
                ccost = cn * cost_per_pixel(code)

                persistence_lulc_rows.append([
                    pmin,
                    qval,
                    code,
                    COST_SCENARIO[code]["lulc_label"],
                    cn,
                    cn * PIXEL_AREA_HA,
                    ccost,
                    ccost / 1e9,
                    pct(ccost, annual_total_cost),
                ])

        # =====================================================================
        # Q04e: Primary Pmin country portfolio and displacement
        # =====================================================================

        if pmin == PRIMARY_PMIN:

            for w in WINDOWS:

                for country_id in sorted(country_lookup):

                    counts = country_window_counts[w][country_id]

                    for code in VALID_LULC_CODES:

                        n = counts[code]

                        if n == 0:
                            continue

                        country_portfolio_rows.append([
                            w,
                            country_id,
                            country_lookup[country_id],
                            code,
                            COST_SCENARIO[code]["lulc_label"],
                            n,
                            n * PIXEL_AREA_HA,
                            COST_SCENARIO[code]["cost_usd_per_ha"],
                            n * cost_per_pixel(code),
                        ])

            for season in SEASONS:

                for country_id in sorted(country_lookup):

                    components = country_pair_counts[season][country_id]

                    R_cost = monetary_from_counts(components["R"])
                    L_cost = monetary_from_counts(components["L"])
                    G_cost = monetary_from_counts(components["G"])

                    R_px = sum(components["R"].values())
                    L_px = sum(components["L"].values())
                    G_px = sum(components["G"].values())

                    if (R_px + L_px + G_px) == 0:
                        continue

                    country_displacement_rows.append([
                        season,
                        country_id,
                        country_lookup[country_id],
                        R_px,
                        R_px * PIXEL_AREA_HA,
                        R_cost,
                        L_px,
                        L_px * PIXEL_AREA_HA,
                        L_cost,
                        G_px,
                        G_px * PIXEL_AREA_HA,
                        G_cost,
                        L_cost + G_cost,
                        G_cost - L_cost,
                        fcr(G_cost, L_cost),
                    ])

        print()
        print(f"Pmin={pmin} budget summary:")
        for w in WINDOWS:
            print(
                f"  {w:<8} "
                f"{window_area[w] / 1e6:>8.3f} Mha | "
                f"${window_budget[w] / 1e9:>8.3f} B"
            )

    # =========================================================================
    # WRITE OUTPUTS
    # =========================================================================

    out_budget = ECONOMIC_OUTPUT_DIR / "09_portfolio_budget_summary.csv"
    with out_budget.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "window",
            "eligible_pixels",
            "eligible_area_ha",
            "prospective_project_cost_2024_usd",
            "prospective_project_cost_2024_usd_billions",
            "portfolio_weighted_cost_usd_per_ha",
            "delta_cost_from_annual_usd",
            "delta_cost_from_annual_pct",
            "delta_area_from_annual_ha",
            "delta_area_from_annual_pct",
        ])
        w.writerows(budget_rows)

    out_budget_lulc = ECONOMIC_OUTPUT_DIR / "09_portfolio_budget_by_lulc.csv"
    with out_budget_lulc.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "window",
            "lulc_code",
            "lulc_label",
            "restoration_category",
            "cost_2024_usd_per_ha",
            "pixels",
            "area_ha",
            "prospective_project_cost_2024_usd",
            "prospective_project_cost_2024_usd_billions",
            "pct_of_window_portfolio_cost",
            "pct_of_window_portfolio_area",
        ])
        w.writerows(budget_lulc_rows)

    out_disp = ECONOMIC_OUTPUT_DIR / "09_portfolio_displacement_summary.csv"
    with out_disp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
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

    out_disp_lulc = ECONOMIC_OUTPUT_DIR / "09_portfolio_displacement_by_lulc.csv"
    with out_disp_lulc.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "season",
            "lulc_code",
            "lulc_label",
            "cost_2024_usd_per_ha",
            "retained_pixels_R",
            "retained_area_ha_R",
            "retained_cost_usd_R",
            "annual_only_pixels_L",
            "annual_only_area_ha_L",
            "annual_only_cost_usd_L",
            "seasonal_only_pixels_G",
            "seasonal_only_area_ha_G",
            "seasonal_only_cost_usd_G",
        ])
        w.writerows(displacement_lulc_rows)

    out_persist = ECONOMIC_OUTPUT_DIR / "09_annual_persistence_exposure.csv"
    with out_persist.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "seasonal_reproduction_count_q",
            "annual_pixels",
            "annual_area_ha",
            "annual_prospective_cost_usd",
            "annual_prospective_cost_usd_billions",
            "pct_of_annual_portfolio_pixels",
            "pct_of_annual_portfolio_cost",
        ])
        w.writerows(persistence_rows)

    out_persist_lulc = (
        ECONOMIC_OUTPUT_DIR
        / "09_annual_persistence_exposure_by_lulc.csv"
    )
    with out_persist_lulc.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "seasonal_reproduction_count_q",
            "lulc_code",
            "lulc_label",
            "annual_pixels",
            "annual_area_ha",
            "annual_prospective_cost_usd",
            "annual_prospective_cost_usd_billions",
            "pct_of_total_annual_portfolio_cost",
        ])
        w.writerows(persistence_lulc_rows)

    out_country_portfolio = (
        ECONOMIC_OUTPUT_DIR
        / "09_primary_country_portfolio.csv"
    )
    with out_country_portfolio.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "window",
            "country_id",
            "country",
            "lulc_code",
            "lulc_label",
            "pixels",
            "area_ha",
            "cost_2024_usd_per_ha",
            "prospective_project_cost_2024_usd",
        ])
        w.writerows(country_portfolio_rows)

    out_country_disp = (
        ECONOMIC_OUTPUT_DIR
        / "09_primary_country_displacement.csv"
    )
    with out_country_disp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "season",
            "country_id",
            "country",
            "retained_pixels_R",
            "retained_area_ha_R",
            "retained_cost_usd_R",
            "annual_only_pixels_L",
            "annual_only_area_ha_L",
            "annual_only_cost_usd_L",
            "seasonal_only_pixels_G",
            "seasonal_only_area_ha_G",
            "seasonal_only_cost_usd_G",
            "gross_portfolio_displacement_usd",
            "net_budget_change_usd_G_minus_L",
            "financial_compensation_ratio",
        ])
        w.writerows(country_displacement_rows)

    out_audit = ECONOMIC_OUTPUT_DIR / "09_economic_identity_audit.csv"
    with out_audit.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pmin_pixels",
            "season",
            "annual_identity_error_usd",
            "season_identity_error_usd",
            "delta_identity_error_usd",
            "annual_identity_pass_under_1cent",
            "season_identity_pass_under_1cent",
            "delta_identity_pass_under_1cent",
        ])
        w.writerows(audit_rows)

    print()
    print("=" * 102)
    print("SCRIPT 09 COMPLETE — ECONOMIC PORTFOLIO EVIDENCE")
    print("=" * 102)
    print(f"Cost register:        {out_cost_register}")
    print(f"Budget summary:       {out_budget}")
    print(f"Budget by LULC:       {out_budget_lulc}")
    print(f"Displacement:         {out_disp}")
    print(f"Displacement by LULC: {out_disp_lulc}")
    print(f"Persistence exposure: {out_persist}")
    print(f"Persistence by LULC:  {out_persist_lulc}")
    print(f"Country portfolio:    {out_country_portfolio}")
    print(f"Country displacement: {out_country_disp}")
    print(f"Identity audit:       {out_audit}")
    print()
    # Explicit primary-scenario manifest protects downstream steps against
    # accidentally mixing earlier Pmin10 country reports with Pmin1 results.
    from datetime import datetime as _datetime
    import json as _json
    manifest = ECONOMIC_OUTPUT_DIR / "09_primary_portfolio_manifest.json"
    manifest.write_text(_json.dumps({
        "primary_pmin_pixels": PRIMARY_PMIN,
        "primary_pmin_area_ha": PRIMARY_PMIN_AREA_HA,
        "source_script": str(Path(__file__).resolve()),
        "timestamp": _datetime.now().isoformat(),
        "primary_country_portfolio": str(out_country_portfolio),
        "primary_country_displacement": str(out_country_disp),
    }, indent=2), encoding="utf-8")
    print(f"Primary scenario manifest: {manifest}")
    print("STATUS: PASS")
    print()
    print(
        "Next: interpret Q04b-Q04e, then run targeted sensitivities "
        "(Trend-only trigger; Shrubland exclusion/alternative; "
        "country-cost model) without changing the primary scenario."
    )


if __name__ == "__main__":
    main()

# %%
