#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_country_priority_robustness.py

Q04g — NATIONAL INVESTMENT-PRIORITY ROBUSTNESS
===============================================

CORE QUESTION
-------------
Would the countries judged to have the greatest restoration-investment
pressure under the Annual STP assessment remain the same once only locations
that are retained by ALL four seasonal representations are kept?

This analysis is intentionally placed BEFORE the resource-redistribution
analysis. It asks whether seasonal sensitivity changes WHO would be prioritised
after controlling for simple country-size effects.

PRIMARY PORTFOLIO
-----------------
Uses the primary Script-08 economic portfolio:

    Pmin = 1 pixel = 6.25 ha
    Annual + Jan_Mar + Apr_Jun + Jul_Sep + Oct_Dec
    participating investment LULCs = 1, 4, 5, 6

The "persistent core" is the INTERSECTION:

    Annual
      ∩ Jan_Mar
      ∩ Apr_Jun
      ∩ Jul_Sep
      ∩ Oct_Dec

i.e. Annual-eligible pixels reproduced by all four seasonal windows (q = 4).

IMPORTANT:
This is an intersection, not a union. A union would mean "Annual OR any
season", which answers a different question.

NATIONAL SIZE NORMALISATION
---------------------------
For each country c, define a fixed vegetated-domain denominator V_c using the
Annual LULC raster within the JOINT STP common domain and assigned country:

    Vegetated LULC codes:
      1  Cropland
      2  Cropland mosaic
      3  Natural/cropland mosaic
      4  Tree cover
      5  Shrubland
      6  Grassland
      8  Wetland/flooded vegetation
      11 Natural vegetation mosaic

Excluded from denominator:
      7  Sparse/bare
      9  Urban
      10 Water/snow/ice

The same V_c is used for Annual and persistent-core rankings.

For Annual:
    E_A,c = eligible investment area
    B_A,c = prospective direct project cost

For persistent q=4:
    E_P,c = Annual eligible area retained in all four seasons
    B_P,c = prospective direct project cost on that persistent core

PRIMARY PRIORITY METRIC
-----------------------
Investment pressure per national vegetated hectare:

    IP_A,c = B_A,c / V_c
    IP_P,c = B_P,c / V_c

This avoids ranking countries simply because they are geographically large.

It can also be decomposed as:

    B / V = (E / V) * (B / E)

so the metric reflects BOTH:
    • the share of national vegetated domain implicated; and
    • the cost composition of participating LULCs.

We therefore also report:

    eligible_share_pct = 100 * E / V
    weighted_cost_per_eligible_ha = B / E

RANK SHIFT
----------
Countries are ranked descending by B / V.

    rank_shift = Annual_rank - Persistent_rank

Interpretation:
    positive rank_shift  -> country moves UP after seasonal robustness screen
    negative rank_shift  -> country moves DOWN
    zero                 -> unchanged

Absolute total-budget ranks are retained as SECONDARY context only.

RESTORATION COSTS
-----------------
Primary Verhoeven-median mapping already used in Script 09:

    LULC 1 Cropland   -> Conservation agriculture -> 897.07 US$/ha
    LULC 4 Tree cover -> Forest management        -> 185.26 US$/ha
    LULC 5 Shrubland  -> Grazing-management proxy -> 631.17 US$/ha
    LULC 6 Grassland  -> Grazing management       -> 631.17 US$/ha

INTERPRETATION BOUNDARY
-----------------------
This is a scenario-based prioritisation diagnostic.

A higher rank means greater prospective direct project-cost pressure relative
to the national vegetated domain UNDER THE DEFINED STP + LULC + patch + cost
scenario. It does NOT establish:
    • restoration need in a normative sense;
    • ecological benefit;
    • social welfare;
    • realised expenditure;
    • benefit-cost ratio;
    • optimal allocation.

OUTPUTS
-------
12_country_priority_ranking.csv
12_country_priority_by_lulc.csv
12_country_priority_shift_summary.csv
12_country_priority_topk_overlap.csv
12_country_priority_identity_audit.csv

Designed for direct execution in Spyder / normal Python.
No argparse is used.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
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

PROJECT_ROOT = Path(
    workspace_path('')
)

ANALYSIS_ROOT = PROJECT_ROOT / "analysis"
OUTPUTS_ROOT = ANALYSIS_ROOT / "outputs"
ECONOMIC_OUTPUT_DIR = OUTPUTS_ROOT / "economic"


PIXEL_AREA_HA = 6.25

WINDOWS = [
    "Annual",
    "Jan_Mar",
    "Apr_Jun",
    "Jul_Sep",
    "Oct_Dec",
]

SEASONS = [
    "Jan_Mar",
    "Apr_Jun",
    "Jul_Sep",
    "Oct_Dec",
]

ELIGIBLE_RASTERS = {
    w: ECONOMIC_OUTPUT_DIR
    / f"08_eligible_STP_{w}_Pmin{PRIMARY_PMIN}.tif"
    for w in WINDOWS
}

# Exact joint common-domain raster established earlier.
JOINT_COMMON_DOMAIN = (
    OUTPUTS_ROOT
    / "common_domains"
    / "01_common_domain_joint_EA250m.tif"
)

# -------------------------------------------------------------------------
# COUNTRY RASTER
# -------------------------------------------------------------------------
# If you know the exact Script-08 country-ID raster path, put it here.
# Otherwise leave as None and the script will try a STRICT auto-discovery
# inside the economic output directory.
COUNTRY_RASTER = None

COUNTRY_RASTER_GLOBS = [
    "*country*id*.tif",
    "*Country*ID*.tif",
    "*country*raster*.tif",
    "*jurisdiction*.tif",
]

# Country ID -> ISO/name lookup comes from Script 09.
COUNTRY_LOOKUP_SOURCE = (
    ECONOMIC_OUTPUT_DIR
    / "09_primary_country_displacement.csv"
)

# -------------------------------------------------------------------------
# ANNUAL LULC RASTER
# -------------------------------------------------------------------------
# If you know the exact Annual 2022 LULC raster path, put it here.
# Otherwise the script tries a strict search under MajorLULC.
ANNUAL_LULC_RASTER = None

ANNUAL_LULC_DIR = (
    PROJECT_ROOT
    / "Produc_metrics"
    / "MajorLULC"
)

ANNUAL_LULC_GLOBS = [
    "*2022*.tif",
    "*Annual*.tif",
    "*.tif",
]

# Fixed national vegetated-domain denominator.
VEGETATED_LULC_CODES = [1, 2, 3, 4, 5, 6, 8, 11]

VEGETATED_LULC_LABELS = {
    1: "Cropland",
    2: "Cropland mosaic",
    3: "Natural/cropland mosaic",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
    8: "Wetland/flooded vegetation",
    11: "Natural vegetation mosaic",
}

# Participating economic LULCs.
PARTICIPATING_LULC_CODES = [1, 4, 5, 6]

PARTICIPATING_LULC_LABELS = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}

COST_USD_PER_HA = {
    1: 897.07,
    4: 185.26,
    5: 631.17,
    6: 631.17,
}

TOP_K_VALUES = [5, 10, 15]

USD_TOL = 0.01


# =============================================================================
# PATH RESOLUTION
# =============================================================================

def _unique_existing(paths):
    """Unique existing Paths preserving deterministic sort."""
    found = sorted({p.resolve() for p in paths if p.exists()})
    return found


def resolve_country_raster():
    if COUNTRY_RASTER is not None:
        p = Path(COUNTRY_RASTER)
        if not p.exists():
            raise FileNotFoundError(
                f"Configured COUNTRY_RASTER does not exist:\n{p}"
            )
        return p

    candidates = []
    for pattern in COUNTRY_RASTER_GLOBS:
        candidates.extend(
            ECONOMIC_OUTPUT_DIR.glob(pattern)
        )

    # Never accidentally pick an eligible STP raster.
    candidates = [
        p for p in _unique_existing(candidates)
        if "eligible_stp" not in p.name.lower()
    ]

    if len(candidates) == 1:
        return candidates[0]

    msg = [
        "Could not uniquely resolve the Script-08 country-ID raster.",
        f"Searched in: {ECONOMIC_OUTPUT_DIR}",
        "",
    ]

    if candidates:
        msg.append("Candidates found:")
        msg.extend(f"  - {p}" for p in candidates)
    else:
        msg.append("No candidates found.")

    msg.extend([
        "",
        "Set COUNTRY_RASTER explicitly in the CONFIG block and rerun."
    ])

    raise RuntimeError("\n".join(msg))


def resolve_annual_lulc_raster():
    if ANNUAL_LULC_RASTER is not None:
        p = Path(ANNUAL_LULC_RASTER)
        if not p.exists():
            raise FileNotFoundError(
                f"Configured ANNUAL_LULC_RASTER does not exist:\n{p}"
            )
        return p

    if not ANNUAL_LULC_DIR.exists():
        raise FileNotFoundError(
            f"Annual LULC directory does not exist:\n{ANNUAL_LULC_DIR}"
        )

    # Strict staged search. First pattern that produces exactly one result wins.
    all_seen = []

    for pattern in ANNUAL_LULC_GLOBS:
        hits = _unique_existing(
            ANNUAL_LULC_DIR.rglob(pattern)
        )
        all_seen.extend(hits)

        if len(hits) == 1:
            return hits[0]

        # If a more specific pattern finds multiple files, do not silently
        # choose one.
        if len(hits) > 1 and pattern != "*.tif":
            msg = [
                f"Multiple Annual LULC candidates matched {pattern}:",
                *[f"  - {p}" for p in hits],
                "",
                "Set ANNUAL_LULC_RASTER explicitly in the CONFIG block."
            ]
            raise RuntimeError("\n".join(msg))

    all_seen = _unique_existing(all_seen)

    msg = [
        "Could not uniquely resolve the Annual LULC raster.",
        f"Searched under: {ANNUAL_LULC_DIR}",
    ]

    if all_seen:
        msg.append("TIFF candidates:")
        msg.extend(f"  - {p}" for p in all_seen[:50])

    msg.extend([
        "",
        "Set ANNUAL_LULC_RASTER explicitly in the CONFIG block and rerun."
    ])

    raise RuntimeError("\n".join(msg))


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


def load_country_lookup():
    if not COUNTRY_LOOKUP_SOURCE.exists():
        raise FileNotFoundError(
            "Country lookup source not found:\n"
            f"{COUNTRY_LOOKUP_SOURCE}"
        )

    df = pd.read_csv(COUNTRY_LOOKUP_SOURCE)

    required = {"country_id", "country"}

    if not required.issubset(df.columns):
        raise ValueError(
            "09_primary_country_displacement.csv must contain "
            "'country_id' and 'country'."
        )

    lookup = (
        df[["country_id", "country"]]
        .drop_duplicates()
        .sort_values("country_id")
    )

    duplicated_ids = lookup["country_id"].duplicated(keep=False)
    if duplicated_ids.any():
        raise ValueError(
            "Country lookup has multiple names for the same country_id."
        )

    return lookup


def cost_from_count(code, n_pixels):
    return (
        float(n_pixels)
        * PIXEL_AREA_HA
        * COST_USD_PER_HA[code]
    )


def deterministic_priority_order(df, metric):
    """
    Deterministic ordinal ordering for Top-K membership:
      1) primary metric descending
      2) eligible_share descending
      3) absolute portfolio cost descending
      4) country code ascending
    """
    if metric == "annual_investment_pressure_usd_per_veg_ha":
        share_col = "annual_eligible_share_of_vegetated_pct"
        cost_col = "annual_prospective_cost_usd"
    else:
        share_col = "persistent_eligible_share_of_vegetated_pct"
        cost_col = "persistent_prospective_cost_usd"

    return (
        df.sort_values(
            [metric, share_col, cost_col, "country"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    country_raster_path = resolve_country_raster()
    lulc_raster_path = resolve_annual_lulc_raster()
    country_lookup = load_country_lookup()

    print("=" * 112)
    print("Q04g — NATIONAL INVESTMENT-PRIORITY ROBUSTNESS")
    print("=" * 112)
    print(f"Country raster:       {country_raster_path}")
    print(f"Annual LULC raster:   {lulc_raster_path}")
    print(f"Joint common domain:  {JOINT_COMMON_DOMAIN}")
    print(f"Primary Pmin:         {PRIMARY_PMIN} px = {PRIMARY_PMIN * PIXEL_AREA_HA:.2f} ha")
    print()
    print(
        "Primary ranking metric: prospective direct project cost / "
        "national vegetated-domain hectare"
    )
    print(
        "Persistent core: Annual eligible pixels retained by ALL four seasons (q=4)"
    )
    print()

    required_paths = [
        country_raster_path,
        lulc_raster_path,
        JOINT_COMMON_DOMAIN,
        *ELIGIBLE_RASTERS.values(),
    ]

    missing = [p for p in required_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required input(s):\n"
            + "\n".join(f"  - {p}" for p in missing)
        )

    # -------------------------------------------------------------------------
    # Accumulators
    # -------------------------------------------------------------------------
    veg_pixels = defaultdict(int)

    annual_pixels = defaultdict(int)
    persistent_pixels = defaultdict(int)

    annual_lulc_pixels = defaultdict(lambda: defaultdict(int))
    persistent_lulc_pixels = defaultdict(lambda: defaultdict(int))

    # Audits.
    q4_code_mismatch_pixels = 0
    unexpected_annual_codes = set()
    unexpected_season_codes = set()
    nblocks = 0

    with ExitStack() as stack:

        country_src = stack.enter_context(
            rasterio.open(country_raster_path)
        )
        lulc_src = stack.enter_context(
            rasterio.open(lulc_raster_path)
        )
        common_src = stack.enter_context(
            rasterio.open(JOINT_COMMON_DOMAIN)
        )

        eligible_srcs = {
            w: stack.enter_context(
                rasterio.open(ELIGIBLE_RASTERS[w])
            )
            for w in WINDOWS
        }

        ref = eligible_srcs["Annual"]

        # Grid consistency.
        for name, src in [
            ("country", country_src),
            ("Annual LULC", lulc_src),
            ("joint common domain", common_src),
            *[(f"eligible {w}", eligible_srcs[w]) for w in WINDOWS],
        ]:
            if not same_grid(ref, src):
                raise ValueError(
                    f"Grid mismatch: {name} does not match Annual eligible raster."
                )

        # ---------------------------------------------------------------------
        # Blockwise pass over the full common grid.
        # ---------------------------------------------------------------------
        for _, win in ref.block_windows(1):

            nblocks += 1

            country = country_src.read(1, window=win)
            lulc = lulc_src.read(1, window=win)
            common = common_src.read(1, window=win)

            elig = {
                w: eligible_srcs[w].read(1, window=win)
                for w in WINDOWS
            }

            assigned = country > 0
            in_common = common > 0

            # -------------------------------------------------------------
            # 1) Fixed national vegetated denominator.
            # -------------------------------------------------------------
            veg_mask = (
                assigned
                & in_common
                & np.isin(lulc, VEGETATED_LULC_CODES)
            )

            ids = country[veg_mask]
            if ids.size:
                u, c = np.unique(ids, return_counts=True)
                for cid, n in zip(u, c):
                    veg_pixels[int(cid)] += int(n)

            # -------------------------------------------------------------
            # 2) Annual portfolio.
            # -------------------------------------------------------------
            annual = elig["Annual"]

            bad_annual = (
                (annual != 0)
                & ~np.isin(annual, PARTICIPATING_LULC_CODES)
            )

            if bad_annual.any():
                unexpected_annual_codes.update(
                    map(int, np.unique(annual[bad_annual]))
                )

            annual_mask = (
                assigned
                & in_common
                & np.isin(annual, PARTICIPATING_LULC_CODES)
            )

            # -------------------------------------------------------------
            # 3) Persistent q=4 portfolio:
            # Annual AND all four seasonal eligibility rasters.
            # -------------------------------------------------------------
            all_seasons_present = np.ones(
                annual.shape,
                dtype=bool,
            )

            for season in SEASONS:
                sarr = elig[season]

                bad_s = (
                    (sarr != 0)
                    & ~np.isin(sarr, PARTICIPATING_LULC_CODES)
                )

                if bad_s.any():
                    unexpected_season_codes.update(
                        map(int, np.unique(sarr[bad_s]))
                    )

                all_seasons_present &= (
                    np.isin(
                        sarr,
                        PARTICIPATING_LULC_CODES,
                    )
                )

            persistent_mask = (
                annual_mask
                & all_seasons_present
            )

            # Static current LULC should mean the participating code agrees
            # across all windows wherever a pixel is retained by all.
            if persistent_mask.any():
                for season in SEASONS:
                    mismatch = (
                        persistent_mask
                        & (elig[season] != annual)
                    )
                    q4_code_mismatch_pixels += int(
                        mismatch.sum()
                    )

            # -------------------------------------------------------------
            # Accumulate Annual and persistent by country and LULC.
            # -------------------------------------------------------------
            for mask, total_acc, lulc_acc in [
                (
                    annual_mask,
                    annual_pixels,
                    annual_lulc_pixels,
                ),
                (
                    persistent_mask,
                    persistent_pixels,
                    persistent_lulc_pixels,
                ),
            ]:

                for code in PARTICIPATING_LULC_CODES:
                    cmask = mask & (annual == code)
                    cids = country[cmask]

                    if cids.size == 0:
                        continue

                    u, c = np.unique(
                        cids,
                        return_counts=True,
                    )

                    for cid, n in zip(u, c):
                        cid = int(cid)
                        n = int(n)

                        total_acc[cid] += n
                        lulc_acc[cid][code] += n

            if nblocks % 250 == 0:
                print(f"Processed {nblocks:,} blocks")

    if unexpected_annual_codes:
        raise ValueError(
            "Unexpected non-zero Annual eligible codes found: "
            f"{sorted(unexpected_annual_codes)}"
        )

    if unexpected_season_codes:
        raise ValueError(
            "Unexpected non-zero seasonal eligible codes found: "
            f"{sorted(unexpected_season_codes)}"
        )

    if q4_code_mismatch_pixels != 0:
        raise RuntimeError(
            "Persistent q=4 pixels did not retain identical LULC codes "
            f"across windows. Mismatch count = {q4_code_mismatch_pixels:,}"
        )

    # =========================================================================
    # COUNTRY TABLE
    # =========================================================================

    rows = []
    lulc_rows = []

    lookup_dict = dict(
        zip(
            country_lookup["country_id"].astype(int),
            country_lookup["country"],
        )
    )

    all_country_ids = sorted(
        set(lookup_dict)
        | set(veg_pixels)
        | set(annual_pixels)
        | set(persistent_pixels)
    )

    for cid in all_country_ids:

        country_name = lookup_dict.get(
            cid,
            f"COUNTRY_ID_{cid}",
        )

        V_px = int(veg_pixels.get(cid, 0))
        A_px = int(annual_pixels.get(cid, 0))
        P_px = int(persistent_pixels.get(cid, 0))

        V_ha = V_px * PIXEL_AREA_HA
        A_ha = A_px * PIXEL_AREA_HA
        P_ha = P_px * PIXEL_AREA_HA

        annual_cost = 0.0
        persistent_cost = 0.0

        for code in PARTICIPATING_LULC_CODES:

            a_n = int(
                annual_lulc_pixels[cid].get(
                    code,
                    0,
                )
            )

            p_n = int(
                persistent_lulc_pixels[cid].get(
                    code,
                    0,
                )
            )

            a_ha = a_n * PIXEL_AREA_HA
            p_ha = p_n * PIXEL_AREA_HA

            a_cost = cost_from_count(
                code,
                a_n,
            )

            p_cost = cost_from_count(
                code,
                p_n,
            )

            annual_cost += a_cost
            persistent_cost += p_cost

            lulc_rows.append({
                "country_id": cid,
                "country": country_name,
                "lulc_code": code,
                "lulc_label": PARTICIPATING_LULC_LABELS[code],
                "cost_usd_per_ha": COST_USD_PER_HA[code],
                "national_vegetated_domain_ha": V_ha,
                "annual_eligible_pixels": a_n,
                "annual_eligible_area_ha": a_ha,
                "annual_eligible_share_of_vegetated_pct": (
                    100.0 * a_ha / V_ha
                    if V_ha > 0
                    else np.nan
                ),
                "annual_prospective_cost_usd": a_cost,
                "annual_cost_pressure_usd_per_veg_ha": (
                    a_cost / V_ha
                    if V_ha > 0
                    else np.nan
                ),
                "persistent_q4_pixels": p_n,
                "persistent_q4_area_ha": p_ha,
                "persistent_q4_share_of_vegetated_pct": (
                    100.0 * p_ha / V_ha
                    if V_ha > 0
                    else np.nan
                ),
                "persistent_q4_prospective_cost_usd": p_cost,
                "persistent_q4_cost_pressure_usd_per_veg_ha": (
                    p_cost / V_ha
                    if V_ha > 0
                    else np.nan
                ),
                "area_retention_pct_of_annual_within_lulc": (
                    100.0 * p_ha / a_ha
                    if a_ha > 0
                    else np.nan
                ),
                "cost_retention_pct_of_annual_within_lulc": (
                    100.0 * p_cost / a_cost
                    if a_cost > 0
                    else np.nan
                ),
            })

        rows.append({
            "country_id": cid,
            "country": country_name,
            "national_vegetated_pixels": V_px,
            "national_vegetated_domain_ha": V_ha,

            "annual_eligible_pixels": A_px,
            "annual_eligible_area_ha": A_ha,
            "annual_eligible_share_of_vegetated_pct": (
                100.0 * A_ha / V_ha
                if V_ha > 0
                else np.nan
            ),
            "annual_prospective_cost_usd": annual_cost,
            "annual_weighted_cost_per_eligible_ha": (
                annual_cost / A_ha
                if A_ha > 0
                else np.nan
            ),
            "annual_investment_pressure_usd_per_veg_ha": (
                annual_cost / V_ha
                if V_ha > 0
                else np.nan
            ),

            "persistent_q4_pixels": P_px,
            "persistent_q4_area_ha": P_ha,
            "persistent_eligible_share_of_vegetated_pct": (
                100.0 * P_ha / V_ha
                if V_ha > 0
                else np.nan
            ),
            "persistent_prospective_cost_usd": persistent_cost,
            "persistent_weighted_cost_per_eligible_ha": (
                persistent_cost / P_ha
                if P_ha > 0
                else np.nan
            ),
            "persistent_investment_pressure_usd_per_veg_ha": (
                persistent_cost / V_ha
                if V_ha > 0
                else np.nan
            ),

            "persistent_area_retention_pct_of_annual": (
                100.0 * P_ha / A_ha
                if A_ha > 0
                else np.nan
            ),
            "persistent_finance_retention_pct_of_annual": (
                100.0 * persistent_cost / annual_cost
                if annual_cost > 0
                else np.nan
            ),
            "annual_minus_persistent_area_ha": (
                A_ha - P_ha
            ),
            "annual_minus_persistent_cost_usd": (
                annual_cost - persistent_cost
            ),
        })

    country_df = pd.DataFrame(rows)
    lulc_df = pd.DataFrame(lulc_rows)

    # Only countries with a valid vegetated denominator can be ranked.
    rankable = country_df[
        country_df["national_vegetated_domain_ha"] > 0
    ].copy()

    # -------------------------------------------------------------------------
    # Primary pressure ranks.
    # -------------------------------------------------------------------------
    rankable["annual_priority_rank"] = (
        rankable[
            "annual_investment_pressure_usd_per_veg_ha"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype("Int64")
    )

    rankable["persistent_priority_rank"] = (
        rankable[
            "persistent_investment_pressure_usd_per_veg_ha"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype("Int64")
    )

    rankable["priority_rank_shift"] = (
        rankable["annual_priority_rank"]
        - rankable["persistent_priority_rank"]
    ).astype("Int64")

    rankable["absolute_priority_rank_shift"] = (
        rankable["priority_rank_shift"].abs()
    ).astype("Int64")

    rankable["priority_shift_direction"] = np.select(
        [
            rankable["priority_rank_shift"] > 0,
            rankable["priority_rank_shift"] < 0,
        ],
        [
            "Moves up after seasonal robustness screen",
            "Moves down after seasonal robustness screen",
        ],
        default="Unchanged",
    )

    # -------------------------------------------------------------------------
    # Secondary absolute-budget ranks.
    # -------------------------------------------------------------------------
    rankable["annual_absolute_budget_rank"] = (
        rankable["annual_prospective_cost_usd"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype("Int64")
    )

    rankable["persistent_absolute_budget_rank"] = (
        rankable["persistent_prospective_cost_usd"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype("Int64")
    )

    rankable["absolute_budget_rank_shift"] = (
        rankable["annual_absolute_budget_rank"]
        - rankable["persistent_absolute_budget_rank"]
    ).astype("Int64")

    # -------------------------------------------------------------------------
    # Size-normalisation effect itself:
    # compare Annual absolute-budget rank vs Annual pressure rank.
    # -------------------------------------------------------------------------
    rankable["size_normalisation_rank_shift"] = (
        rankable["annual_absolute_budget_rank"]
        - rankable["annual_priority_rank"]
    ).astype("Int64")

    # positive = rises when country size is controlled.
    rankable["size_normalisation_direction"] = np.select(
        [
            rankable["size_normalisation_rank_shift"] > 0,
            rankable["size_normalisation_rank_shift"] < 0,
        ],
        [
            "Rises after vegetated-domain normalisation",
            "Falls after vegetated-domain normalisation",
        ],
        default="Unchanged",
    )

    # Deterministic ordinal position used only for Top-K membership.
    annual_order = deterministic_priority_order(
        rankable,
        "annual_investment_pressure_usd_per_veg_ha",
    )

    annual_order["annual_priority_order"] = (
        np.arange(1, len(annual_order) + 1)
    )

    persistent_order = deterministic_priority_order(
        rankable,
        "persistent_investment_pressure_usd_per_veg_ha",
    )

    persistent_order["persistent_priority_order"] = (
        np.arange(1, len(persistent_order) + 1)
    )

    rankable = rankable.merge(
        annual_order[
            ["country_id", "annual_priority_order"]
        ],
        on="country_id",
        how="left",
    ).merge(
        persistent_order[
            ["country_id", "persistent_priority_order"]
        ],
        on="country_id",
        how="left",
    )

    # -------------------------------------------------------------------------
    # Ranking similarity.
    # Spearman = Pearson correlation of the rank vectors.
    # -------------------------------------------------------------------------
    spearman_priority = (
        rankable["annual_priority_rank"]
        .astype(float)
        .corr(
            rankable[
                "persistent_priority_rank"
            ].astype(float)
        )
    )

    median_abs_shift = (
        rankable["absolute_priority_rank_shift"]
        .astype(float)
        .median()
    )

    mean_abs_shift = (
        rankable["absolute_priority_rank_shift"]
        .astype(float)
        .mean()
    )

    max_up_row = rankable.loc[
        rankable["priority_rank_shift"].idxmax()
    ]

    max_down_row = rankable.loc[
        rankable["priority_rank_shift"].idxmin()
    ]

    # =========================================================================
    # TOP-K OVERLAP
    # =========================================================================

    topk_rows = []

    for k in TOP_K_VALUES:

        k_eff = min(
            k,
            len(rankable),
        )

        annual_top = set(
            annual_order.head(k_eff)["country"]
        )

        persistent_top = set(
            persistent_order.head(k_eff)["country"]
        )

        overlap = annual_top & persistent_top
        annual_only = annual_top - persistent_top
        persistent_only = persistent_top - annual_top

        topk_rows.append({
            "top_k": k_eff,
            "n_overlap": len(overlap),
            "overlap_pct_of_top_k": (
                100.0 * len(overlap) / k_eff
                if k_eff > 0
                else np.nan
            ),
            "jaccard_top_k": (
                len(overlap)
                / len(annual_top | persistent_top)
                if len(annual_top | persistent_top) > 0
                else np.nan
            ),
            "annual_top_k_countries": "; ".join(
                sorted(annual_top)
            ),
            "persistent_top_k_countries": "; ".join(
                sorted(persistent_top)
            ),
            "dropped_from_top_k_after_robustness": "; ".join(
                sorted(annual_only)
            ),
            "entered_top_k_after_robustness": "; ".join(
                sorted(persistent_only)
            ),
        })

    topk_df = pd.DataFrame(topk_rows)

    # =========================================================================
    # SUMMARY
    # =========================================================================

    africa_veg_ha = (
        rankable["national_vegetated_domain_ha"].sum()
    )

    africa_annual_area = (
        rankable["annual_eligible_area_ha"].sum()
    )

    africa_persistent_area = (
        rankable["persistent_q4_area_ha"].sum()
    )

    africa_annual_cost = (
        rankable["annual_prospective_cost_usd"].sum()
    )

    africa_persistent_cost = (
        rankable["persistent_prospective_cost_usd"].sum()
    )

    summary_rows = [
        {
            "metric": "n_ranked_countries",
            "value": len(rankable),
            "unit": "countries",
        },
        {
            "metric": "africa_national_vegetated_domain",
            "value": africa_veg_ha,
            "unit": "ha",
        },
        {
            "metric": "africa_annual_eligible_area",
            "value": africa_annual_area,
            "unit": "ha",
        },
        {
            "metric": "africa_persistent_q4_area",
            "value": africa_persistent_area,
            "unit": "ha",
        },
        {
            "metric": "africa_persistent_area_retention_of_annual",
            "value": (
                100.0 * africa_persistent_area / africa_annual_area
                if africa_annual_area > 0
                else np.nan
            ),
            "unit": "percent",
        },
        {
            "metric": "africa_annual_prospective_cost",
            "value": africa_annual_cost,
            "unit": "2024_USD",
        },
        {
            "metric": "africa_persistent_q4_prospective_cost",
            "value": africa_persistent_cost,
            "unit": "2024_USD",
        },
        {
            "metric": "africa_persistent_finance_retention_of_annual",
            "value": (
                100.0 * africa_persistent_cost / africa_annual_cost
                if africa_annual_cost > 0
                else np.nan
            ),
            "unit": "percent",
        },
        {
            "metric": "spearman_annual_vs_persistent_priority_rank",
            "value": spearman_priority,
            "unit": "correlation",
        },
        {
            "metric": "median_absolute_priority_rank_shift",
            "value": median_abs_shift,
            "unit": "rank_positions",
        },
        {
            "metric": "mean_absolute_priority_rank_shift",
            "value": mean_abs_shift,
            "unit": "rank_positions",
        },
        {
            "metric": "largest_upward_priority_shift_country",
            "value": max_up_row["country"],
            "unit": "country",
        },
        {
            "metric": "largest_upward_priority_shift",
            "value": int(max_up_row["priority_rank_shift"]),
            "unit": "rank_positions",
        },
        {
            "metric": "largest_downward_priority_shift_country",
            "value": max_down_row["country"],
            "unit": "country",
        },
        {
            "metric": "largest_downward_priority_shift",
            "value": int(max_down_row["priority_rank_shift"]),
            "unit": "rank_positions",
        },
    ]

    summary_df = pd.DataFrame(summary_rows)

    # =========================================================================
    # AUDITS
    # =========================================================================

    audit_rows = []

    # 1. Persistent must be subset of Annual.
    bad_subset = rankable.loc[
        rankable["persistent_q4_pixels"]
        > rankable["annual_eligible_pixels"]
    ]

    audit_rows.append({
        "audit": "Persistent_q4_is_subset_of_Annual_countrywise",
        "error_value": len(bad_subset),
        "tolerance": 0,
        "pass": len(bad_subset) == 0,
        "notes": "Count of countries violating P_q4 <= Annual.",
    })

    # 2. Cost pressure algebra identity: B/V = (E/V)*(B/E).
    annual_identity = (
        rankable["annual_investment_pressure_usd_per_veg_ha"]
        - (
            (
                rankable["annual_eligible_area_ha"]
                / rankable["national_vegetated_domain_ha"]
            )
            * rankable["annual_weighted_cost_per_eligible_ha"]
        )
    )

    annual_identity = annual_identity.fillna(0.0)

    audit_rows.append({
        "audit": "Annual_pressure_decomposition_identity",
        "error_value": float(
            annual_identity.abs().max()
        ),
        "tolerance": 1e-10,
        "pass": bool(
            annual_identity.abs().max() < 1e-10
        ),
        "notes": "Checks B/V = (E/V)*(B/E).",
    })

    persistent_identity = (
        rankable["persistent_investment_pressure_usd_per_veg_ha"]
        - (
            (
                rankable["persistent_q4_area_ha"]
                / rankable["national_vegetated_domain_ha"]
            )
            * rankable["persistent_weighted_cost_per_eligible_ha"]
        )
    )

    persistent_identity = persistent_identity.fillna(0.0)

    audit_rows.append({
        "audit": "Persistent_pressure_decomposition_identity",
        "error_value": float(
            persistent_identity.abs().max()
        ),
        "tolerance": 1e-10,
        "pass": bool(
            persistent_identity.abs().max() < 1e-10
        ),
        "notes": "Checks B/V = (E/V)*(B/E).",
    })

    # 3. LULC component sum must reproduce country totals.
    lulc_annual_cost = (
        lulc_df.groupby("country_id")[
            "annual_prospective_cost_usd"
        ]
        .sum()
    )

    lulc_persistent_cost = (
        lulc_df.groupby("country_id")[
            "persistent_q4_prospective_cost_usd"
        ]
        .sum()
    )

    tmp = rankable.set_index("country_id")

    annual_cost_err = (
        tmp["annual_prospective_cost_usd"]
        - lulc_annual_cost.reindex(
            tmp.index,
            fill_value=0.0,
        )
    )

    persistent_cost_err = (
        tmp["persistent_prospective_cost_usd"]
        - lulc_persistent_cost.reindex(
            tmp.index,
            fill_value=0.0,
        )
    )

    audit_rows.append({
        "audit": "Annual_country_cost_equals_sum_LULC_cost",
        "error_value": float(
            annual_cost_err.abs().max()
        ),
        "tolerance": USD_TOL,
        "pass": bool(
            annual_cost_err.abs().max() < USD_TOL
        ),
        "notes": "Max absolute country-level error in US$.",
    })

    audit_rows.append({
        "audit": "Persistent_country_cost_equals_sum_LULC_cost",
        "error_value": float(
            persistent_cost_err.abs().max()
        ),
        "tolerance": USD_TOL,
        "pass": bool(
            persistent_cost_err.abs().max() < USD_TOL
        ),
        "notes": "Max absolute country-level error in US$.",
    })

    # 4. Optional Script-09 Annual total budget cross-check.
    budget_summary_path = (
        ECONOMIC_OUTPUT_DIR
        / "09_portfolio_budget_summary.csv"
    )

    if budget_summary_path.exists():

        b = pd.read_csv(
            budget_summary_path
        )

        required = {
            "pmin_pixels",
            "window",
            "prospective_project_cost_2024_usd",
        }

        if required.issubset(b.columns):

            hit = b.loc[
                (b["pmin_pixels"] == PRIMARY_PMIN)
                & (b["window"] == "Annual")
            ]

            if len(hit) == 1:
                expected = float(
                    hit.iloc[0][
                        "prospective_project_cost_2024_usd"
                    ]
                )

                err = (
                    africa_annual_cost
                    - expected
                )

                audit_rows.append({
                    "audit": "Annual_Africa_cost_matches_Script09",
                    "error_value": err,
                    "tolerance": USD_TOL,
                    "pass": abs(err) < USD_TOL,
                    "notes": f"Expected Script09 Annual = {expected:.6f}",
                })

    audit_df = pd.DataFrame(
        audit_rows
    )

    # =========================================================================
    # OUTPUT COLUMN ORDER
    # =========================================================================

    preferred_cols = [
        "country_id",
        "country",

        "national_vegetated_pixels",
        "national_vegetated_domain_ha",

        "annual_eligible_pixels",
        "annual_eligible_area_ha",
        "annual_eligible_share_of_vegetated_pct",
        "annual_prospective_cost_usd",
        "annual_weighted_cost_per_eligible_ha",
        "annual_investment_pressure_usd_per_veg_ha",
        "annual_priority_rank",
        "annual_priority_order",
        "annual_absolute_budget_rank",

        "persistent_q4_pixels",
        "persistent_q4_area_ha",
        "persistent_eligible_share_of_vegetated_pct",
        "persistent_prospective_cost_usd",
        "persistent_weighted_cost_per_eligible_ha",
        "persistent_investment_pressure_usd_per_veg_ha",
        "persistent_priority_rank",
        "persistent_priority_order",
        "persistent_absolute_budget_rank",

        "persistent_area_retention_pct_of_annual",
        "persistent_finance_retention_pct_of_annual",

        "priority_rank_shift",
        "absolute_priority_rank_shift",
        "priority_shift_direction",

        "absolute_budget_rank_shift",

        "size_normalisation_rank_shift",
        "size_normalisation_direction",

        "annual_minus_persistent_area_ha",
        "annual_minus_persistent_cost_usd",
    ]

    rankable = rankable[
        preferred_cols
    ].sort_values(
        "annual_priority_order"
    )

    # =========================================================================
    # WRITE
    # =========================================================================

    out_ranking = (
        ECONOMIC_OUTPUT_DIR
        / "12_country_priority_ranking.csv"
    )

    out_lulc = (
        ECONOMIC_OUTPUT_DIR
        / "12_country_priority_by_lulc.csv"
    )

    out_summary = (
        ECONOMIC_OUTPUT_DIR
        / "12_country_priority_shift_summary.csv"
    )

    out_topk = (
        ECONOMIC_OUTPUT_DIR
        / "12_country_priority_topk_overlap.csv"
    )

    out_audit = (
        ECONOMIC_OUTPUT_DIR
        / "12_country_priority_identity_audit.csv"
    )

    rankable.to_csv(
        out_ranking,
        index=False,
    )

    lulc_df.to_csv(
        out_lulc,
        index=False,
    )

    summary_df.to_csv(
        out_summary,
        index=False,
    )

    topk_df.to_csv(
        out_topk,
        index=False,
    )

    audit_df.to_csv(
        out_audit,
        index=False,
    )

    # =========================================================================
    # FINAL QA
    # =========================================================================

    failed = audit_df.loc[
        ~audit_df["pass"]
    ]

    if not failed.empty:
        print()
        print("FAILED AUDITS:")
        print(
            failed.to_string(
                index=False
            )
        )
        raise RuntimeError(
            f"{len(failed)} audit(s) failed."
        )

    # =========================================================================
    # CONSOLE RESULTS
    # =========================================================================

    print()
    print("=" * 112)
    print("Q04g PRIMARY RESULTS")
    print("=" * 112)

    print(
        f"Africa Annual eligible area:       "
        f"{africa_annual_area/1e6:,.3f} million ha"
    )

    print(
        f"Africa persistent q=4 area:        "
        f"{africa_persistent_area/1e6:,.3f} million ha"
    )

    print(
        f"Persistent area retention:         "
        f"{100.0 * africa_persistent_area / africa_annual_area:.2f}%"
        if africa_annual_area > 0
        else "Persistent area retention: NA"
    )

    print(
        f"Africa Annual prospective cost:    "
        f"${africa_annual_cost/1e9:,.3f} B"
    )

    print(
        f"Africa persistent q=4 cost:         "
        f"${africa_persistent_cost/1e9:,.3f} B"
    )

    print(
        f"Persistent finance retention:       "
        f"{100.0 * africa_persistent_cost / africa_annual_cost:.2f}%"
        if africa_annual_cost > 0
        else "Persistent finance retention: NA"
    )

    print()
    print(
        f"Annual vs persistent priority-rank Spearman: "
        f"{spearman_priority:.3f}"
    )
    print(
        f"Median absolute rank shift: "
        f"{median_abs_shift:.1f} positions"
    )
    print(
        f"Mean absolute rank shift:   "
        f"{mean_abs_shift:.2f} positions"
    )

    print()
    print(
        "Largest upward shift: "
        f"{max_up_row['country']} "
        f"{int(max_up_row['annual_priority_rank'])} -> "
        f"{int(max_up_row['persistent_priority_rank'])} "
        f"(+{int(max_up_row['priority_rank_shift'])})"
    )

    print(
        "Largest downward shift: "
        f"{max_down_row['country']} "
        f"{int(max_down_row['annual_priority_rank'])} -> "
        f"{int(max_down_row['persistent_priority_rank'])} "
        f"({int(max_down_row['priority_rank_shift'])})"
    )

    print()
    print("TOP-10 ANNUAL PRIORITY:")
    print(
        annual_order.head(10)[
            [
                "country",
                "annual_investment_pressure_usd_per_veg_ha",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("TOP-10 PERSISTENT-CORE PRIORITY:")
    print(
        persistent_order.head(10)[
            [
                "country",
                "persistent_investment_pressure_usd_per_veg_ha",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("TOP-K OVERLAP:")
    print(
        topk_df[
            [
                "top_k",
                "n_overlap",
                "overlap_pct_of_top_k",
                "jaccard_top_k",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 112)
    print("SCRIPT 12 COMPLETE — NATIONAL INVESTMENT-PRIORITY ROBUSTNESS")
    print("=" * 112)
    print(f"Country ranking:     {out_ranking}")
    print(f"Country x LULC:      {out_lulc}")
    print(f"Shift summary:       {out_summary}")
    print(f"Top-K overlap:       {out_topk}")
    print(f"Identity audit:      {out_audit}")
    print()
    print("STATUS: PASS")
    print()
    print(
        "Interpretation target: determine whether size-normalised national "
        "investment priorities inferred from Annual STP remain similar after "
        "restricting the portfolio to the q=4 multi-season persistent core."
    )


if __name__ == "__main__":
    main()

# %%
