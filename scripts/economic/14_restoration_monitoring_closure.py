#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_restoration_monitoring_closure.py

FINAL ECOLOGICAL CLOSURE — RESTORATION-MONITORING ROBUSTNESS
=============================================================

Purpose
-------
Provide one small policy-facing closure analysis before visual exploration.

This does NOT measure KMGBF Target 2 "area under restoration". It tests the
temporal robustness of ecological improvement signals that could accompany
restoration monitoring/reporting.

Primary signal
--------------
Trend == 3  (strict improvement / positive Trend)

Conservative sensitivity
------------------------
Historical State == 1 AND Trend == 3 AND Performance in {4, 5}

Outputs
-------
14_restoration_monitoring_extent.csv
14_restoration_monitoring_pairwise.csv
14_restoration_monitoring_persistence.csv
14_restoration_monitoring_transition_mechanism.csv
14_restoration_monitoring_country.csv  [if country raster is found]
14_restoration_monitoring_summary.csv
14_restoration_monitoring_identity_audit.csv
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import re

import numpy as np
import pandas as pd
import rasterio


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(workspace_path(''))
INPUT_ROOT = PROJECT_ROOT / "Produc_metrics"
ANALYSIS_ROOT = PROJECT_ROOT / "analysis"
OUTPUTS_ROOT = ANALYSIS_ROOT / "outputs"
OUT_DIR = OUTPUTS_ROOT / "restoration_monitoring"

JOINT_COMMON_DOMAIN = (
    OUTPUTS_ROOT
    / "common_domains"
    / "01_common_domain_joint_EA250m.tif"
)

METRIC_DIRS = {
    "State": Path(workspace_path('Codes/Africa/STATE_3year_Consensus')),
    "Trend": INPUT_ROOT / "TREND",
    "Performance": INPUT_ROOT / "PEFORM",
}

# Set exact paths here only if auto-discovery is ambiguous.
EXPLICIT_RASTERS = {
    "State": {
        "Annual": None, "Jan_Mar": None, "Apr_Jun": None,
        "Jul_Sep": None, "Oct_Dec": None,
    },
    "Trend": {
        "Annual": None, "Jan_Mar": None, "Apr_Jun": None,
        "Jul_Sep": None, "Oct_Dec": None,
    },
    "Performance": {
        "Annual": None, "Jan_Mar": None, "Apr_Jun": None,
        "Jul_Sep": None, "Oct_Dec": None,
    },
}

WINDOWS = ["Annual", "Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]
SEASONS = ["Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]

WINDOW_TOKENS = {
    "Annual": ["annual"],
    "Jan_Mar": ["janmar", "januarymarch"],
    "Apr_Jun": ["aprjun", "apriljune"],
    "Jul_Sep": ["julsep", "julyseptember"],
    "Oct_Dec": ["octdec", "octoberdecember"],
}

# Canonical production choices already established in the analysis:
#   State       = 2001–2003 historical 3-year Persistent Poor classification
#   Trend       = 2001–2022 strict directional classification
#   Performance = 2022 five-class performance classification
#
# These selectors prevent the resolver from accidentally picking alternative
# State years, policy variants, quantile variants, Trend diagnostic rasters,
# or non-classification Performance products.
CANONICAL_REQUIRED_TOKENS = {
    "State": ["state3yr", "baseline", "ecological", "parametric"],
    "Trend": ["trend", "2001", "2022"],
    "Performance": ["performance", "2022"],
}

CANONICAL_EXCLUDE_TOKENS = {
    "State": ["quantile", "policy", "recent"],
    "Trend": [
        "slope", "pvalue", "p_value", "stderr", "tau", "mk",
        "mannkendall", "newey", "nw", "ols", "diagnostic",
        "significance", "validn", "count"
    ],
    "Performance": [
        "continuous", "raw", "score", "distance", "diagnostic",
        "percentile", "summary"
    ],
}

PIXEL_AREA_HA = 6.25

STATE_BASELINE_PERSISTENT_POOR = 1  # 2001–2003 classification, 3/3 Poor
TREND_DEGRADATION = 1
TREND_NEUTRAL = 2
TREND_IMPROVEMENT = 3
PERFORMANCE_GAIN_CODES = (4, 5)

# Optional country summary. Core analysis still runs if the country raster
# cannot be uniquely auto-discovered.
RUN_COUNTRY_ANALYSIS = True
COUNTRY_RASTER = OUTPUTS_ROOT / "economic" / "08_country_id_EA250m.tif"
COUNTRY_SEARCH_DIR = OUTPUTS_ROOT / "economic"
COUNTRY_RASTER_GLOBS = [
    "*country*id*.tif",
    "*Country*ID*.tif",
    "*country*raster*.tif",
    "*jurisdiction*.tif",
]
COUNTRY_LOOKUP_SOURCE = (
    OUTPUTS_ROOT / "economic" / "08_country_id_lookup.csv"
)


# =============================================================================
# PATH HELPERS
# =============================================================================

def resolve_metric_raster(metric, window):
    """Use exact, previously validated 3yr State / Trend / Performance inputs.

    NEVER use fuzzy discovery: canonical Trend filenames contain PMKNW,
    so excluding the tokens MK/NW would wrongly reject all valid products.
    """
    if metric == "State":
        p = (METRIC_DIRS["State"] / window /
             f"State3yr_Baseline_2001_2003_ecological_parametric_{window}_EA250m.tif")
    elif metric == "Trend":
        p = (INPUT_ROOT / "TREND" / window /
             f"TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{window}_EA250m.tif")
    elif metric == "Performance":
        p = (INPUT_ROOT / "PEFORM" / window /
             f"PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{window}_EA250m.tif")
    else:
        raise KeyError(metric)

    explicit = EXPLICIT_RASTERS[metric][window]
    if explicit is not None:
        p = Path(explicit)
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing canonical {metric} {window} raster: {p}")
    return p


def resolve_country_raster():
    if not RUN_COUNTRY_ANALYSIS:
        return None

    if COUNTRY_RASTER is not None:
        p = Path(COUNTRY_RASTER)
        if not p.exists():
            raise FileNotFoundError(f"Configured COUNTRY_RASTER missing:\n{p}")
        return p

    candidates = []
    if COUNTRY_SEARCH_DIR.exists():
        for pattern in COUNTRY_RASTER_GLOBS:
            candidates.extend(COUNTRY_SEARCH_DIR.glob(pattern))

    candidates = sorted({
        p.resolve()
        for p in candidates
        if p.exists() and "eligible_stp" not in p.name.lower()
    })

    if len(candidates) == 1:
        return candidates[0]

    print("\nCOUNTRY ANALYSIS WARNING")
    print("------------------------")
    if not candidates:
        print("No unique country-ID raster was found.")
    else:
        print("Multiple country-ID raster candidates were found:")
        for p in candidates:
            print(f"  - {p}")
    print(
        "Core continental analysis will continue. "
        "Set COUNTRY_RASTER explicitly if country summaries are wanted.\n"
    )
    return None


def load_country_lookup():
    if not COUNTRY_LOOKUP_SOURCE.exists():
        return {}

    df = pd.read_csv(COUNTRY_LOOKUP_SOURCE)
    if not {"country_id", "country"}.issubset(df.columns):
        return {}

    lookup = df[["country_id", "country"]].drop_duplicates()
    if lookup["country_id"].duplicated().any():
        return {}

    return dict(zip(lookup["country_id"].astype(int), lookup["country"]))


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


def broad_improvement(state_arr, trend_arr, perf_arr):
    return trend_arr == TREND_IMPROVEMENT


def conservative_improvement(state_arr, trend_arr, perf_arr):
    return (
        (state_arr == STATE_BASELINE_PERSISTENT_POOR)
        & (trend_arr == TREND_IMPROVEMENT)
        & np.isin(perf_arr, PERFORMANCE_GAIN_CODES)
    )


def safe_pct(num, den):
    return np.nan if den == 0 else 100.0 * num / den


def safe_frac(num, den):
    return np.nan if den == 0 else num / den


# =============================================================================
# MAIN
# =============================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not JOINT_COMMON_DOMAIN.exists():
        raise FileNotFoundError(
            f"Joint common domain not found:\n{JOINT_COMMON_DOMAIN}"
        )

    metric_paths = {
        metric: {
            window: resolve_metric_raster(metric, window)
            for window in WINDOWS
        }
        for metric in ("State", "Trend", "Performance")
    }

    country_path = resolve_country_raster()
    country_lookup = load_country_lookup()

    print("=" * 108)
    print("FINAL ECOLOGICAL CLOSURE — RESTORATION-MONITORING ROBUSTNESS")
    print("=" * 108)
    print("Primary signal:      Trend == strict improvement")
    print(
        "Conservative check: historical Persistent Poor + Trend improvement + "
        "Performance classes 4–5"
    )
    print(f"Common domain:       {JOINT_COMMON_DOMAIN}")
    print()

    domain_pixels = 0

    broad_pixels = defaultdict(int)
    conservative_pixels = defaultdict(int)

    broad_overlap = defaultdict(int)
    conservative_overlap = defaultdict(int)

    broad_q_counts = defaultdict(int)
    conservative_q_counts = defaultdict(int)

    broad_outside_annual_q3plus = 0
    broad_outside_annual_q4 = 0
    conservative_outside_annual_q3plus = 0
    conservative_outside_annual_q4 = 0

    transition_counts = {
        s: {
            "retained_improvement": 0,
            "weakened_to_neutral": 0,
            "reversed_to_degradation": 0,
            "other_or_excluded": 0,
        }
        for s in SEASONS
    }

    # Exact full-resolution categorical QA by metric, window and code.
    class_qa = defaultdict(int)

    country_domain = defaultdict(int)
    country_annual_broad = defaultdict(int)
    country_q4_broad = defaultdict(int)
    country_annual_conservative = defaultdict(int)
    country_q4_conservative = defaultdict(int)

    nblocks = 0

    with ExitStack() as stack:
        common_src = stack.enter_context(rasterio.open(JOINT_COMMON_DOMAIN))

        srcs = {
            metric: {
                w: stack.enter_context(rasterio.open(metric_paths[metric][w]))
                for w in WINDOWS
            }
            for metric in metric_paths
        }

        country_src = (
            stack.enter_context(rasterio.open(country_path))
            if country_path is not None
            else None
        )

        ref = srcs["Trend"]["Annual"]

        if not same_grid(ref, common_src):
            raise ValueError("Joint common-domain raster grid mismatch.")

        for metric in srcs:
            for w in WINDOWS:
                if not same_grid(ref, srcs[metric][w]):
                    raise ValueError(f"Grid mismatch: {metric} {w}")

        if country_src is not None and not same_grid(ref, country_src):
            raise ValueError("Country raster grid mismatch.")

        for _, win in ref.block_windows(1):
            nblocks += 1

            common = common_src.read(1, window=win) > 0
            domain_pixels += int(common.sum())

            if not common.any():
                continue

            state = {w: srcs["State"][w].read(1, window=win) for w in WINDOWS}
            trend = {w: srcs["Trend"][w].read(1, window=win) for w in WINDOWS}
            perf = {
                w: srcs["Performance"][w].read(1, window=win)
                for w in WINDOWS
            }

            broad = {}
            conservative = {}

            for w in WINDOWS:
                for metric, data in (("State", state[w]), ("Trend", trend[w]),
                                     ("Performance", perf[w])):
                    unique, counts = np.unique(data[common], return_counts=True)
                    for code, count in zip(unique, counts):
                        class_qa[(metric, w, int(code))] += int(count)
                broad[w] = (
                    broad_improvement(state[w], trend[w], perf[w]) & common
                )
                conservative[w] = (
                    conservative_improvement(state[w], trend[w], perf[w]) & common
                )

                broad_pixels[w] += int(broad[w].sum())
                conservative_pixels[w] += int(conservative[w].sum())

            for season in SEASONS:
                broad_overlap[season] += int(
                    (broad["Annual"] & broad[season]).sum()
                )
                conservative_overlap[season] += int(
                    (conservative["Annual"] & conservative[season]).sum()
                )

                annual_pos = broad["Annual"]

                retained = (
                    annual_pos
                    & (trend[season] == TREND_IMPROVEMENT)
                    & common
                )
                neutral = (
                    annual_pos
                    & (trend[season] == TREND_NEUTRAL)
                    & common
                )
                degradation = (
                    annual_pos
                    & (trend[season] == TREND_DEGRADATION)
                    & common
                )
                classified = retained | neutral | degradation
                other = annual_pos & common & ~classified

                transition_counts[season]["retained_improvement"] += int(
                    retained.sum()
                )
                transition_counts[season]["weakened_to_neutral"] += int(
                    neutral.sum()
                )
                transition_counts[season]["reversed_to_degradation"] += int(
                    degradation.sum()
                )
                transition_counts[season]["other_or_excluded"] += int(
                    other.sum()
                )

            q_broad = np.zeros(common.shape, dtype=np.uint8)
            q_conservative = np.zeros(common.shape, dtype=np.uint8)

            for season in SEASONS:
                q_broad += broad[season].astype(np.uint8)
                q_conservative += conservative[season].astype(np.uint8)

            annual_b = broad["Annual"]
            annual_c = conservative["Annual"]

            for q in range(5):
                broad_q_counts[q] += int((annual_b & (q_broad == q)).sum())
                conservative_q_counts[q] += int(
                    (annual_c & (q_conservative == q)).sum()
                )

            broad_outside_annual_q3plus += int(
                (common & ~annual_b & (q_broad >= 3)).sum()
            )
            broad_outside_annual_q4 += int(
                (common & ~annual_b & (q_broad == 4)).sum()
            )

            conservative_outside_annual_q3plus += int(
                (common & ~annual_c & (q_conservative >= 3)).sum()
            )
            conservative_outside_annual_q4 += int(
                (common & ~annual_c & (q_conservative == 4)).sum()
            )

            if country_src is not None:
                country = country_src.read(1, window=win)
                assigned = common & (country > 0)

                if assigned.any():
                    ids = country[assigned]
                    u, c = np.unique(ids, return_counts=True)
                    for cid, n in zip(u, c):
                        country_domain[int(cid)] += int(n)

                    masks = [
                        (annual_b, country_annual_broad),
                        (annual_b & (q_broad == 4), country_q4_broad),
                        (annual_c, country_annual_conservative),
                        (
                            annual_c & (q_conservative == 4),
                            country_q4_conservative,
                        ),
                    ]
                    for mask, acc in masks:
                        ids = country[assigned & mask]
                        if ids.size:
                            u, c = np.unique(ids, return_counts=True)
                            for cid, n in zip(u, c):
                                acc[int(cid)] += int(n)

            if nblocks % 250 == 0:
                print(f"Processed {nblocks:,} blocks")

    # -------------------------------------------------------------------------
    # Extent
    # -------------------------------------------------------------------------
    extent_rows = []
    for signal_name, counts in [
        ("Trend_positive", broad_pixels),
        ("Conservative_STP_improvement", conservative_pixels),
    ]:
        annual_px = counts["Annual"]
        for w in WINDOWS:
            px = counts[w]
            extent_rows.append({
                "signal": signal_name,
                "window": w,
                "pixels": px,
                "area_ha": px * PIXEL_AREA_HA,
                "pct_joint_common_domain": safe_pct(px, domain_pixels),
                "change_vs_Annual_area_ha": (px - annual_px) * PIXEL_AREA_HA,
                "change_vs_Annual_pp_joint_domain": (
                    safe_pct(px, domain_pixels)
                    - safe_pct(annual_px, domain_pixels)
                ),
                "relative_change_vs_Annual_pct": safe_pct(
                    px - annual_px, annual_px
                ),
            })

    extent_df = pd.DataFrame(extent_rows)

    # -------------------------------------------------------------------------
    # Pairwise robustness
    # -------------------------------------------------------------------------
    pairwise_rows = []
    for signal_name, counts, overlaps in [
        ("Trend_positive", broad_pixels, broad_overlap),
        (
            "Conservative_STP_improvement",
            conservative_pixels,
            conservative_overlap,
        ),
    ]:
        annual_px = counts["Annual"]
        for season in SEASONS:
            season_px = counts[season]
            overlap = overlaps[season]
            union = annual_px + season_px - overlap
            pairwise_rows.append({
                "signal": signal_name,
                "season": season,
                "annual_pixels": annual_px,
                "season_pixels": season_px,
                "overlap_pixels": overlap,
                "annual_retention_pct": safe_pct(overlap, annual_px),
                "season_overlap_pct": safe_pct(overlap, season_px),
                "jaccard": safe_frac(overlap, union),
                "dice": safe_frac(2 * overlap, annual_px + season_px),
                "whole_domain_disagreement_pct": safe_pct(
                    annual_px + season_px - 2 * overlap,
                    domain_pixels,
                ),
            })

    pairwise_df = pd.DataFrame(pairwise_rows)

    # -------------------------------------------------------------------------
    # q0–q4 persistence
    # -------------------------------------------------------------------------
    persistence_rows = []

    cases = [
        (
            "Trend_positive",
            broad_q_counts,
            broad_pixels["Annual"],
            broad_outside_annual_q3plus,
            broad_outside_annual_q4,
        ),
        (
            "Conservative_STP_improvement",
            conservative_q_counts,
            conservative_pixels["Annual"],
            conservative_outside_annual_q3plus,
            conservative_outside_annual_q4,
        ),
    ]

    for signal_name, q_counts, annual_px, outside_q3, outside_q4 in cases:
        for q in range(5):
            px = q_counts[q]
            persistence_rows.append({
                "signal": signal_name,
                "persistence_type": "Annual_focal_q_distribution",
                "q_seasons_reproduced": str(q),
                "pixels": px,
                "area_ha": px * PIXEL_AREA_HA,
                "pct_of_Annual_signal": safe_pct(px, annual_px),
                "pct_joint_common_domain": safe_pct(px, domain_pixels),
            })

        q3plus_px = q_counts[3] + q_counts[4]

        persistence_rows += [
            {
                "signal": signal_name,
                "persistence_type": "Annual_focal_q3plus",
                "q_seasons_reproduced": "3_or_4",
                "pixels": q3plus_px,
                "area_ha": q3plus_px * PIXEL_AREA_HA,
                "pct_of_Annual_signal": safe_pct(q3plus_px, annual_px),
                "pct_joint_common_domain": safe_pct(q3plus_px, domain_pixels),
            },
            {
                "signal": signal_name,
                "persistence_type": "Outside_Annual_q3plus",
                "q_seasons_reproduced": "3_or_4",
                "pixels": outside_q3,
                "area_ha": outside_q3 * PIXEL_AREA_HA,
                "pct_of_Annual_signal": safe_pct(outside_q3, annual_px),
                "pct_joint_common_domain": safe_pct(outside_q3, domain_pixels),
            },
            {
                "signal": signal_name,
                "persistence_type": "Outside_Annual_q4",
                "q_seasons_reproduced": "4",
                "pixels": outside_q4,
                "area_ha": outside_q4 * PIXEL_AREA_HA,
                "pct_of_Annual_signal": safe_pct(outside_q4, annual_px),
                "pct_joint_common_domain": safe_pct(outside_q4, domain_pixels),
            },
        ]

    persistence_df = pd.DataFrame(persistence_rows)

    # -------------------------------------------------------------------------
    # Trend loss mechanism
    # -------------------------------------------------------------------------
    transition_rows = []
    annual_broad_px = broad_pixels["Annual"]

    for season in SEASONS:
        d = transition_counts[season]
        lost_px = (
            d["weakened_to_neutral"]
            + d["reversed_to_degradation"]
            + d["other_or_excluded"]
        )
        transition_rows.append({
            "season": season,
            "annual_Trend_positive_pixels": annual_broad_px,
            "retained_improvement_pixels": d["retained_improvement"],
            "lost_Annual_improvement_pixels": lost_px,
            "weakened_to_neutral_pixels": d["weakened_to_neutral"],
            "reversed_to_degradation_pixels": d["reversed_to_degradation"],
            "other_or_excluded_pixels": d["other_or_excluded"],
            "retained_pct_of_Annual": safe_pct(
                d["retained_improvement"], annual_broad_px
            ),
            "weakened_to_neutral_pct_of_lost": safe_pct(
                d["weakened_to_neutral"], lost_px
            ),
            "reversed_to_degradation_pct_of_lost": safe_pct(
                d["reversed_to_degradation"], lost_px
            ),
            "other_or_excluded_pct_of_lost": safe_pct(
                d["other_or_excluded"], lost_px
            ),
        })

    transition_df = pd.DataFrame(transition_rows)

    # -------------------------------------------------------------------------
    # Optional country summary
    # -------------------------------------------------------------------------
    country_df = pd.DataFrame()

    if country_path is not None:
        country_rows = []
        all_ids = sorted(
            set(country_domain)
            | set(country_annual_broad)
            | set(country_annual_conservative)
        )

        for cid in all_ids:
            domain_px = int(country_domain.get(cid, 0))
            annual_b_px = int(country_annual_broad.get(cid, 0))
            q4_b_px = int(country_q4_broad.get(cid, 0))
            annual_c_px = int(country_annual_conservative.get(cid, 0))
            q4_c_px = int(country_q4_conservative.get(cid, 0))

            country_rows.append({
                "country_id": cid,
                "country": country_lookup.get(cid, f"COUNTRY_ID_{cid}"),
                "joint_common_domain_area_ha": domain_px * PIXEL_AREA_HA,
                "annual_Trend_positive_area_ha": annual_b_px * PIXEL_AREA_HA,
                "annual_Trend_positive_pct_country_domain": safe_pct(
                    annual_b_px, domain_px
                ),
                "q4_Trend_positive_area_ha": q4_b_px * PIXEL_AREA_HA,
                "q4_Trend_positive_retention_pct_of_Annual": safe_pct(
                    q4_b_px, annual_b_px
                ),
                "annual_conservative_STP_improvement_area_ha": (
                    annual_c_px * PIXEL_AREA_HA
                ),
                "annual_conservative_STP_improvement_pct_country_domain": (
                    safe_pct(annual_c_px, domain_px)
                ),
                "q4_conservative_STP_improvement_area_ha": (
                    q4_c_px * PIXEL_AREA_HA
                ),
                "q4_conservative_STP_retention_pct_of_Annual": safe_pct(
                    q4_c_px, annual_c_px
                ),
            })

        country_df = pd.DataFrame(country_rows)
        country_df["Trend_q4_retention_rank"] = (
            country_df["q4_Trend_positive_retention_pct_of_Annual"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )
        country_df["Conservative_STP_q4_retention_rank"] = (
            country_df["q4_conservative_STP_retention_pct_of_Annual"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )

    # -------------------------------------------------------------------------
    # Compact summary
    # -------------------------------------------------------------------------
    def q_pct(q_counts, qs, annual_px):
        return safe_pct(sum(q_counts[q] for q in qs), annual_px)

    broad_pair = pairwise_df[pairwise_df["signal"] == "Trend_positive"]
    cons_pair = pairwise_df[
        pairwise_df["signal"] == "Conservative_STP_improvement"
    ]

    summary_df = pd.DataFrame([
        {
            "metric": "joint_common_domain_area_ha",
            "value": domain_pixels * PIXEL_AREA_HA,
            "unit": "ha",
        },
        {
            "metric": "Annual_Trend_positive_pct_domain",
            "value": safe_pct(broad_pixels["Annual"], domain_pixels),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_min_season_pct_domain",
            "value": min(
                safe_pct(broad_pixels[s], domain_pixels) for s in SEASONS
            ),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_max_season_pct_domain",
            "value": max(
                safe_pct(broad_pixels[s], domain_pixels) for s in SEASONS
            ),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_min_pairwise_Annual_retention_pct",
            "value": broad_pair["annual_retention_pct"].min(),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_max_pairwise_Annual_retention_pct",
            "value": broad_pair["annual_retention_pct"].max(),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_q4_retention_pct_of_Annual",
            "value": q_pct(
                broad_q_counts, [4], broad_pixels["Annual"]
            ),
            "unit": "percent",
        },
        {
            "metric": "Trend_positive_q3plus_retention_pct_of_Annual",
            "value": q_pct(
                broad_q_counts, [3, 4], broad_pixels["Annual"]
            ),
            "unit": "percent",
        },
        {
            "metric": "Annual_conservative_STP_improvement_pct_domain",
            "value": safe_pct(
                conservative_pixels["Annual"], domain_pixels
            ),
            "unit": "percent",
        },
        {
            "metric": "Conservative_STP_min_pairwise_Annual_retention_pct",
            "value": cons_pair["annual_retention_pct"].min(),
            "unit": "percent",
        },
        {
            "metric": "Conservative_STP_max_pairwise_Annual_retention_pct",
            "value": cons_pair["annual_retention_pct"].max(),
            "unit": "percent",
        },
        {
            "metric": "Conservative_STP_q4_retention_pct_of_Annual",
            "value": q_pct(
                conservative_q_counts, [4], conservative_pixels["Annual"]
            ),
            "unit": "percent",
        },
        {
            "metric": "Conservative_STP_q3plus_retention_pct_of_Annual",
            "value": q_pct(
                conservative_q_counts, [3, 4], conservative_pixels["Annual"]
            ),
            "unit": "percent",
        },
    ])

    # -------------------------------------------------------------------------
    # Audits
    # -------------------------------------------------------------------------
    audit_rows = []

    for signal_name, counts, overlaps in [
        ("Trend_positive", broad_pixels, broad_overlap),
        (
            "Conservative_STP_improvement",
            conservative_pixels,
            conservative_overlap,
        ),
    ]:
        for season in SEASONS:
            overlap = overlaps[season]
            ok = overlap <= counts["Annual"] and overlap <= counts[season]
            audit_rows.append({
                "audit": (
                    f"{signal_name}_{season}_"
                    "overlap_not_greater_than_marginals"
                ),
                "error_value": 0 if ok else 1,
                "tolerance": 0,
                "pass": ok,
            })

    broad_q_sum = sum(broad_q_counts[q] for q in range(5))
    cons_q_sum = sum(conservative_q_counts[q] for q in range(5))

    audit_rows += [
        {
            "audit": "Trend_positive_q_distribution_sums_to_Annual",
            "error_value": broad_q_sum - broad_pixels["Annual"],
            "tolerance": 0,
            "pass": broad_q_sum == broad_pixels["Annual"],
        },
        {
            "audit": "Conservative_STP_q_distribution_sums_to_Annual",
            "error_value": cons_q_sum - conservative_pixels["Annual"],
            "tolerance": 0,
            "pass": cons_q_sum == conservative_pixels["Annual"],
        },
        {
            "audit": "Conservative_STP_extent_subset_of_Trend_positive_all_windows",
            "error_value": 0 if all(
                conservative_pixels[w] <= broad_pixels[w] for w in WINDOWS
            ) else 1,
            "tolerance": 0,
            "pass": all(
                conservative_pixels[w] <= broad_pixels[w] for w in WINDOWS
            ),
        },
    ]

    audit_df = pd.DataFrame(audit_rows)

    # Classification QA ensures all 7 State classes remain observable and
    # downstream plotting can verify the diagnostic products used.
    qa_df = pd.DataFrame([
        {"metric": metric, "window": window, "class_code": code,
         "pixels": count, "area_ha": count * PIXEL_AREA_HA}
        for (metric, window, code), count in sorted(class_qa.items())
    ])
    for metric, valid_codes in (("State", set(range(1, 8))),
                                ("Trend", {1, 2, 3}),
                                ("Performance", {1, 2, 3, 4, 5})):
        invalid = qa_df[(qa_df.metric == metric) &
                        (~qa_df.class_code.isin(valid_codes))]
        if not invalid.empty:
            raise RuntimeError(f"Unexpected {metric} classes within common domain:\n{invalid}")

    # -------------------------------------------------------------------------
    # Write outputs
    # -------------------------------------------------------------------------
    outputs = {
        "extent": OUT_DIR / "14_restoration_monitoring_extent.csv",
        "pairwise": OUT_DIR / "14_restoration_monitoring_pairwise.csv",
        "persistence": OUT_DIR / "14_restoration_monitoring_persistence.csv",
        "transition": OUT_DIR / "14_restoration_monitoring_transition_mechanism.csv",
        "country": OUT_DIR / "14_restoration_monitoring_country.csv",
        "summary": OUT_DIR / "14_restoration_monitoring_summary.csv",
        "audit": OUT_DIR / "14_restoration_monitoring_identity_audit.csv",
        "input_qa": OUT_DIR / "14_restoration_monitoring_input_class_qa.csv",
    }

    extent_df.to_csv(outputs["extent"], index=False)
    pairwise_df.to_csv(outputs["pairwise"], index=False)
    persistence_df.to_csv(outputs["persistence"], index=False)
    transition_df.to_csv(outputs["transition"], index=False)
    if not country_df.empty:
        country_df.to_csv(outputs["country"], index=False)
    summary_df.to_csv(outputs["summary"], index=False)
    audit_df.to_csv(outputs["audit"], index=False)
    qa_df.to_csv(outputs["input_qa"], index=False)

    failed = audit_df.loc[~audit_df["pass"]]
    if not failed.empty:
        print("\nFAILED AUDITS:")
        print(failed.to_string(index=False))
        raise RuntimeError(f"{len(failed)} audit(s) failed.")

    print("\n" + "=" * 108)
    print("RESTORATION-MONITORING CLOSURE RESULTS")
    print("=" * 108)

    print("\nPRIMARY — TREND-POSITIVE")
    print(
        f"  Annual extent: "
        f"{safe_pct(broad_pixels['Annual'], domain_pixels):.3f}%"
    )
    season_ext = [
        safe_pct(broad_pixels[s], domain_pixels)
        for s in SEASONS
    ]
    print(
        f"  Seasonal extent range: "
        f"{min(season_ext):.3f}%–{max(season_ext):.3f}%"
    )
    print(
        f"  Pairwise Annual retention: "
        f"{broad_pair['annual_retention_pct'].min():.2f}%–"
        f"{broad_pair['annual_retention_pct'].max():.2f}%"
    )
    print(
        f"  q4 retention of Annual: "
        f"{q_pct(broad_q_counts, [4], broad_pixels['Annual']):.2f}%"
    )
    print(
        f"  q3–4 retention of Annual: "
        f"{q_pct(broad_q_counts, [3,4], broad_pixels['Annual']):.2f}%"
    )

    print("\nCONSERVATIVE — CONVERGENT STP IMPROVEMENT")
    print(
        f"  Annual extent: "
        f"{safe_pct(conservative_pixels['Annual'], domain_pixels):.3f}%"
    )
    print(
        f"  Pairwise Annual retention: "
        f"{cons_pair['annual_retention_pct'].min():.2f}%–"
        f"{cons_pair['annual_retention_pct'].max():.2f}%"
    )
    print(
        f"  q4 retention of Annual: "
        f"{q_pct(conservative_q_counts, [4], conservative_pixels['Annual']):.2f}%"
    )
    print(
        f"  q3–4 retention of Annual: "
        f"{q_pct(conservative_q_counts, [3,4], conservative_pixels['Annual']):.2f}%"
    )

    print("\nTREND LOSS MECHANISM")
    print(
        transition_df[
            [
                "season",
                "weakened_to_neutral_pct_of_lost",
                "reversed_to_degradation_pct_of_lost",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 108)
    print("SCRIPT 14 COMPLETE — RESTORATION-MONITORING CLOSURE")
    print("=" * 108)
    for key, path in outputs.items():
        if key != "country" or not country_df.empty:
            print(f"{key:12s}: {path}")
    print("\nSTATUS: PASS")
    print(
        "\nInterpretation boundary: these are ecological improvement signals, "
        "not direct measures of area under restoration."
    )


if __name__ == "__main__":
    main()
# %%
