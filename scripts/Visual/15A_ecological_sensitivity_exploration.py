#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15A_ecological_sensitivity_exploration.py

EXPLORATORY VISUAL ATLAS — CHAPTER A
=====================================

Question:
    What does temporal representation do to ecological classification?

This is an EXPLORATORY plotting script, not a final journal-figure script.
It generates quantitative summaries from the exact 250-m production rasters
and a set of lower-resolution visual map overviews.

REQUIRES
--------
visual_config.py in the same script folder (or otherwise importable).

OUTPUT FAMILIES
---------------
A01  State / Trend / Performance class composition across windows
A02  State Annual-vs-quarter disagreement maps
A03  Trend Annual-vs-quarter disagreement maps
A04  Performance Annual-vs-quarter disagreement maps
A05  Disagreement-frequency maps (0–4 quarters), one per metric
A06  Compositional shift versus spatial disagreement
A07  Country × quarter disagreement heatmaps, one per metric
A08  Trend Annual-to-quarter transition matrices

EXACT QUANTITATIVE OUTPUTS
--------------------------
A00_class_composition.csv
A00_pairwise_disagreement.csv
A00_country_disagreement.csv
A00_trend_transition.csv
A00_identity_audit.csv

IMPORTANT
---------
1. Quantitative statistics are calculated at full 250-m resolution on the
   established JOINT common domain.
2. Maps are intentionally downsampled with nearest-neighbour resampling for
   visual exploration only. They are NOT used to calculate percentages.
3. "Compositional shift" is total-variation distance between Annual and
   seasonal class shares:

       0.5 * sum_k |p_Annual,k - p_Season,k|

   expressed in percentage points.
4. "Spatial disagreement" is the percentage of the common domain whose class
   differs between Annual and a seasonal representation.
5. No ecological causal interpretation is imposed by this script.

Designed for direct execution in standard Python / Spyder.
No argparse.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling

try:
    from visual_config import (
        FIG_DIR_A,
        VISUAL_INTERMEDIATE_DIR,
        JOINT_COMMON_DOMAIN,
        COUNTRY_ID_RASTER,
        WINDOWS,
        SEASONS,
        WINDOW_LABELS,
        WINDOW_SHORT_LABELS,
        STATE_LABELS,
        TREND_LABELS,
        PERFORMANCE_LABELS,
        FORCE_REBUILD,
        configure_matplotlib,
        ensure_visual_directories,
        validate_core_visual_inputs,
        state_raster,
        trend_raster,
        performance_raster,
        load_country_boundaries,
        draw_country_boundaries,
        apply_africa_extent,
        clean_map_axis,
        despine_chart,
        save_figure,
    )
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Could not import visual_config.py. "
        "Save visual_config.py in the same folder as this script "
        "or add its folder to PYTHONPATH."
    ) from exc


# =============================================================================
# 1. CONFIG
# =============================================================================

METRICS = [
    "State",
    "Trend",
    "Performance",
]

CLASS_LABELS = {
    "State": STATE_LABELS,
    "Trend": TREND_LABELS,
    "Performance": PERFORMANCE_LABELS,
}

CLASS_CODES = {
    "State": [1, 2, 3, 4, 5, 6, 7],
    "Trend": [1, 2, 3],
    "Performance": [1, 2, 3, 4, 5],
}

# Maximum pixel dimension for map OVERVIEWS only.
# Quantitative statistics still use full 250-m resolution.
MAP_MAX_DIM = 1600

# Save PDF only for figures that later become serious candidates.
# The shared config currently defaults to PNG only.
SHOW_FIGURES = False

PROGRESS_EVERY_BLOCKS = 250

INTERMEDIATE_DIR = (
    VISUAL_INTERMEDIATE_DIR
    / "A_ecological_sensitivity"
)

CSV_PATHS = {
    "composition": (
        INTERMEDIATE_DIR
        / "A00_class_composition.csv"
    ),
    "pairwise": (
        INTERMEDIATE_DIR
        / "A00_pairwise_disagreement.csv"
    ),
    "country": (
        INTERMEDIATE_DIR
        / "A00_country_disagreement.csv"
    ),
    "transition": (
        INTERMEDIATE_DIR
        / "A00_trend_transition.csv"
    ),
    "audit": (
        INTERMEDIATE_DIR
        / "A00_identity_audit.csv"
    ),
}

COUNTRY_LOOKUP_CANDIDATES = [
    (
        Path(
            workspace_path('')
        )
        / "analysis"
        / "outputs"
        / "restoration_monitoring"
        / "14_restoration_monitoring_country.csv"
    ),
    (
        Path(
            workspace_path('')
        )
        / "analysis"
        / "outputs"
        / "economic"
        / "09_primary_country_displacement.csv"
    ),
]


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def now_seconds():
    return time.perf_counter()


def fmt_elapsed(start):
    sec = time.perf_counter() - start
    if sec < 60:
        return f"{sec:.1f}s"
    return f"{sec / 60:.1f} min"


def safe_pct(num, den):
    if den == 0:
        return np.nan
    return 100.0 * num / den


def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def metric_path(metric, window):
    if metric == "State":
        return state_raster(window)
    if metric == "Trend":
        return trend_raster(window)
    if metric == "Performance":
        return performance_raster(window)
    raise KeyError(metric)


def load_country_lookup():
    """
    Prefer an existing validated country ID ↔ country-code table.

    If unavailable, numeric raster IDs are retained as labels.
    """
    for path in COUNTRY_LOOKUP_CANDIDATES:
        if not path.exists():
            continue

        df = pd.read_csv(path)

        # Script 14 format.
        if {"country_id", "country"}.issubset(df.columns):
            tmp = (
                df[["country_id", "country"]]
                .drop_duplicates()
                .dropna()
            )

            if not tmp["country_id"].duplicated().any():
                return dict(
                    zip(
                        tmp["country_id"].astype(int),
                        tmp["country"].astype(str),
                    )
                )

    return {}


def figure_done(fig):
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# 3. FULL-RESOLUTION EXACT SUMMARIES
# =============================================================================

def build_exact_summaries():
    """
    One blockwise full-resolution pass.

    Calculates:
        - class composition
        - Annual-vs-season spatial disagreement
        - country disagreement
        - Trend Annual-to-season transition matrices

    The output is cached as CSVs and reused unless FORCE_REBUILD=True.
    """
    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_exists = all(
        path.exists()
        for path in CSV_PATHS.values()
    )

    if cache_exists and not FORCE_REBUILD:
        print(
            "[A00] Using cached full-resolution summaries."
        )

        return (
            pd.read_csv(
                CSV_PATHS["composition"]
            ),
            pd.read_csv(
                CSV_PATHS["pairwise"]
            ),
            pd.read_csv(
                CSV_PATHS["country"]
            ),
            pd.read_csv(
                CSV_PATHS["transition"]
            ),
            pd.read_csv(
                CSV_PATHS["audit"]
            ),
        )

    print(
        "[A00] Building exact full-resolution ecological summaries..."
    )
    t0 = now_seconds()

    class_counts = {
        metric: {
            w: np.zeros(
                max(CLASS_CODES[metric]) + 1,
                dtype=np.int64,
            )
            for w in WINDOWS
        }
        for metric in METRICS
    }

    disagreement_counts = {
        metric: {
            s: 0
            for s in SEASONS
        }
        for metric in METRICS
    }

    trend_transitions = {
        s: np.zeros(
            (3, 3),
            dtype=np.int64,
        )
        for s in SEASONS
    }

    country_total = {}

    country_disagreement = {
        metric: {
            s: {}
            for s in SEASONS
        }
        for metric in METRICS
    }

    domain_pixels = 0

    with ExitStack() as stack:

        common_src = stack.enter_context(
            rasterio.open(
                JOINT_COMMON_DOMAIN
            )
        )

        country_src = stack.enter_context(
            rasterio.open(
                COUNTRY_ID_RASTER
            )
        )

        srcs = {
            metric: {
                w: stack.enter_context(
                    rasterio.open(
                        metric_path(
                            metric,
                            w,
                        )
                    )
                )
                for w in WINDOWS
            }
            for metric in METRICS
        }

        ref = srcs["Trend"]["Annual"]

        if not same_grid(
            ref,
            common_src,
        ):
            raise ValueError(
                "Joint common-domain raster does not match reference grid."
            )

        if not same_grid(
            ref,
            country_src,
        ):
            raise ValueError(
                "Country-ID raster does not match reference grid."
            )

        for metric in METRICS:
            for w in WINDOWS:
                if not same_grid(
                    ref,
                    srcs[metric][w],
                ):
                    raise ValueError(
                        f"Grid mismatch: {metric} {w}"
                    )

        blocks = list(
            ref.block_windows(1)
        )
        n_blocks = len(blocks)

        for i, (_, win) in enumerate(
            blocks,
            start=1,
        ):

            common = (
                common_src.read(
                    1,
                    window=win,
                )
                > 0
            )

            n_common = int(
                common.sum()
            )

            if n_common == 0:
                continue

            domain_pixels += n_common

            country = country_src.read(
                1,
                window=win,
            )

            country_values = (
                country[common]
                .astype(np.int64)
            )

            if country_values.size:

                bc = np.bincount(
                    country_values
                )

                for cid in np.flatnonzero(
                    bc
                ):
                    if cid <= 0:
                        continue

                    country_total[cid] = (
                        country_total.get(
                            cid,
                            0,
                        )
                        + int(bc[cid])
                    )

            arrays = {
                metric: {
                    w: srcs[metric][w].read(
                        1,
                        window=win,
                    )
                    for w in WINDOWS
                }
                for metric in METRICS
            }

            # -------------------------------------------------------------
            # Class composition.
            # -------------------------------------------------------------
            for metric in METRICS:

                max_code = max(
                    CLASS_CODES[metric]
                )

                for w in WINDOWS:

                    vals = (
                        arrays[metric][w][common]
                        .astype(np.int64)
                    )

                    bc = np.bincount(
                        vals,
                        minlength=max_code + 1,
                    )

                    class_counts[metric][w][
                        : len(bc)
                    ] += bc

            # -------------------------------------------------------------
            # Annual-vs-season disagreement and country disagreement.
            # -------------------------------------------------------------
            for metric in METRICS:

                annual = arrays[metric][
                    "Annual"
                ]

                for season in SEASONS:

                    seasonal = arrays[metric][
                        season
                    ]

                    mismatch = (
                        common
                        & (
                            annual
                            != seasonal
                        )
                    )

                    n_mismatch = int(
                        mismatch.sum()
                    )

                    disagreement_counts[
                        metric
                    ][season] += n_mismatch

                    if n_mismatch > 0:

                        ids = (
                            country[mismatch]
                            .astype(np.int64)
                        )

                        bc = np.bincount(
                            ids
                        )

                        store = (
                            country_disagreement[
                                metric
                            ][season]
                        )

                        for cid in np.flatnonzero(
                            bc
                        ):
                            if cid <= 0:
                                continue

                            store[cid] = (
                                store.get(
                                    cid,
                                    0,
                                )
                                + int(bc[cid])
                            )

            # -------------------------------------------------------------
            # Trend transition matrices.
            # -------------------------------------------------------------
            annual_trend = (
                arrays["Trend"][
                    "Annual"
                ][common]
                .astype(np.int64)
            )

            for season in SEASONS:

                seasonal_trend = (
                    arrays["Trend"][
                        season
                    ][common]
                    .astype(np.int64)
                )

                valid = (
                    (annual_trend >= 1)
                    & (annual_trend <= 3)
                    & (seasonal_trend >= 1)
                    & (seasonal_trend <= 3)
                )

                key = (
                    (
                        annual_trend[valid]
                        - 1
                    )
                    * 3
                    + (
                        seasonal_trend[valid]
                        - 1
                    )
                )

                bc = np.bincount(
                    key,
                    minlength=9,
                ).reshape(
                    3,
                    3,
                )

                trend_transitions[
                    season
                ] += bc

            if (
                i % PROGRESS_EVERY_BLOCKS
                == 0
                or i == n_blocks
            ):
                print(
                    f"  blocks {i:,}/{n_blocks:,} | "
                    f"domain={domain_pixels:,} px | "
                    f"elapsed={fmt_elapsed(t0)}"
                )

    # =========================================================================
    # Composition table.
    # =========================================================================

    composition_rows = []

    for metric in METRICS:

        for w in WINDOWS:

            counts = class_counts[
                metric
            ][w]

            total = sum(
                int(
                    counts[c]
                )
                for c in CLASS_CODES[
                    metric
                ]
            )

            for code in CLASS_CODES[
                metric
            ]:

                n = int(
                    counts[code]
                )

                composition_rows.append({
                    "metric": metric,
                    "window": w,
                    "class_code": code,
                    "class_label": (
                        CLASS_LABELS[
                            metric
                        ][code]
                    ),
                    "pixels": n,
                    "pct_domain": safe_pct(
                        n,
                        total,
                    ),
                })

    composition_df = pd.DataFrame(
        composition_rows
    )

    # =========================================================================
    # Pairwise disagreement + composition shift.
    # =========================================================================

    pairwise_rows = []

    for metric in METRICS:

        annual_sub = (
            composition_df.loc[
                (
                    composition_df[
                        "metric"
                    ]
                    == metric
                )
                & (
                    composition_df[
                        "window"
                    ]
                    == "Annual"
                )
            ]
            .set_index(
                "class_code"
            )
        )

        p_annual = np.array([
            annual_sub.loc[
                c,
                "pct_domain",
            ]
            for c in CLASS_CODES[
                metric
            ]
        ])

        for season in SEASONS:

            season_sub = (
                composition_df.loc[
                    (
                        composition_df[
                            "metric"
                        ]
                        == metric
                    )
                    & (
                        composition_df[
                            "window"
                        ]
                        == season
                    )
                ]
                .set_index(
                    "class_code"
                )
            )

            p_season = np.array([
                season_sub.loc[
                    c,
                    "pct_domain",
                ]
                for c in CLASS_CODES[
                    metric
                ]
            ])

            compositional_shift = (
                0.5
                * np.abs(
                    p_annual
                    - p_season
                ).sum()
            )

            spatial_disagreement = safe_pct(
                disagreement_counts[
                    metric
                ][season],
                domain_pixels,
            )

            hidden_fraction = (
                np.nan
                if spatial_disagreement == 0
                else (
                    100.0
                    * (
                        spatial_disagreement
                        - compositional_shift
                    )
                    / spatial_disagreement
                )
            )

            pairwise_rows.append({
                "metric": metric,
                "season": season,
                "season_label": (
                    WINDOW_LABELS[
                        season
                    ]
                ),
                "domain_pixels": (
                    domain_pixels
                ),
                "disagreement_pixels": (
                    disagreement_counts[
                        metric
                    ][season]
                ),
                "spatial_disagreement_pct": (
                    spatial_disagreement
                ),
                "compositional_shift_pp": (
                    compositional_shift
                ),
                "hidden_instability_fraction_pct": (
                    hidden_fraction
                ),
            })

    pairwise_df = pd.DataFrame(
        pairwise_rows
    )

    # =========================================================================
    # Country disagreement.
    # =========================================================================

    lookup = load_country_lookup()

    country_rows = []

    for metric in METRICS:

        for season in SEASONS:

            store = (
                country_disagreement[
                    metric
                ][season]
            )

            for cid, total in sorted(
                country_total.items()
            ):

                disagree = int(
                    store.get(
                        cid,
                        0,
                    )
                )

                country_rows.append({
                    "country_id": cid,
                    "country": lookup.get(
                        cid,
                        str(cid),
                    ),
                    "metric": metric,
                    "season": season,
                    "season_label": (
                        WINDOW_LABELS[
                            season
                        ]
                    ),
                    "country_domain_pixels": (
                        total
                    ),
                    "disagreement_pixels": (
                        disagree
                    ),
                    "disagreement_pct": (
                        safe_pct(
                            disagree,
                            total,
                        )
                    ),
                })

    country_df = pd.DataFrame(
        country_rows
    )

    # =========================================================================
    # Trend transition table.
    # =========================================================================

    transition_rows = []

    for season in SEASONS:

        mat = trend_transitions[
            season
        ]

        row_totals = mat.sum(
            axis=1
        )

        total = mat.sum()

        for annual_code in [
            1,
            2,
            3,
        ]:

            for season_code in [
                1,
                2,
                3,
            ]:

                n = int(
                    mat[
                        annual_code - 1,
                        season_code - 1,
                    ]
                )

                transition_rows.append({
                    "season": season,
                    "season_label": (
                        WINDOW_LABELS[
                            season
                        ]
                    ),
                    "annual_class_code": (
                        annual_code
                    ),
                    "annual_class_label": (
                        TREND_LABELS[
                            annual_code
                        ]
                    ),
                    "season_class_code": (
                        season_code
                    ),
                    "season_class_label": (
                        TREND_LABELS[
                            season_code
                        ]
                    ),
                    "pixels": n,
                    "pct_joint_domain": (
                        safe_pct(
                            n,
                            total,
                        )
                    ),
                    "row_conditional_pct": (
                        safe_pct(
                            n,
                            row_totals[
                                annual_code
                                - 1
                            ],
                        )
                    ),
                })

    transition_df = pd.DataFrame(
        transition_rows
    )

    # =========================================================================
    # Audits.
    # =========================================================================

    audit_rows = []

    for metric in METRICS:
        for w in WINDOWS:

            total = int(
                composition_df.loc[
                    (
                        composition_df[
                            "metric"
                        ]
                        == metric
                    )
                    & (
                        composition_df[
                            "window"
                        ]
                        == w
                    ),
                    "pixels",
                ].sum()
            )

            audit_rows.append({
                "audit": (
                    f"{metric}_{w}_"
                    f"class_counts_equal_domain"
                ),
                "error_value": (
                    total
                    - domain_pixels
                ),
                "tolerance": 0,
                "pass": (
                    total
                    == domain_pixels
                ),
            })

    for season in SEASONS:

        total = int(
            transition_df.loc[
                transition_df[
                    "season"
                ]
                == season,
                "pixels",
            ].sum()
        )

        audit_rows.append({
            "audit": (
                f"Trend_{season}_"
                f"transition_counts_equal_domain"
            ),
            "error_value": (
                total
                - domain_pixels
            ),
            "tolerance": 0,
            "pass": (
                total
                == domain_pixels
            ),
        })

    audit_df = pd.DataFrame(
        audit_rows
    )

    failed = audit_df.loc[
        ~audit_df[
            "pass"
        ]
    ]

    # Save before raising so debugging evidence remains available.
    composition_df.to_csv(
        CSV_PATHS["composition"],
        index=False,
    )

    pairwise_df.to_csv(
        CSV_PATHS["pairwise"],
        index=False,
    )

    country_df.to_csv(
        CSV_PATHS["country"],
        index=False,
    )

    transition_df.to_csv(
        CSV_PATHS["transition"],
        index=False,
    )

    audit_df.to_csv(
        CSV_PATHS["audit"],
        index=False,
    )

    if not failed.empty:
        raise RuntimeError(
            "A00 exact-summary audit failure:\n"
            + failed.to_string(
                index=False
            )
        )

    print(
        f"[A00] Exact summaries complete | "
        f"elapsed={fmt_elapsed(t0)}"
    )

    return (
        composition_df,
        pairwise_df,
        country_df,
        transition_df,
        audit_df,
    )


# =============================================================================
# 4. OVERVIEW MAP HELPERS
# =============================================================================

def overview_shape(src):
    """
    Preserve raster aspect ratio while limiting maximum dimension.
    """
    scale = max(
        src.width,
        src.height,
    ) / MAP_MAX_DIM

    if scale <= 1:
        return (
            src.height,
            src.width,
        )

    return (
        max(
            1,
            int(
                round(
                    src.height
                    / scale
                )
            ),
        ),
        max(
            1,
            int(
                round(
                    src.width
                    / scale
                )
            ),
        ),
    )


def read_overview(path, shape=None):
    """
    Nearest-neighbour visual overview.

    Returns:
        array, bounds, crs
    """
    with rasterio.open(
        path
    ) as src:

        if shape is None:
            shape = overview_shape(
                src
            )

        arr = src.read(
            1,
            out_shape=shape,
            resampling=Resampling.nearest,
        )

        return (
            arr,
            src.bounds,
            src.crs,
        )


def read_common_overview(shape):
    arr, bounds, crs = read_overview(
        JOINT_COMMON_DOMAIN,
        shape=shape,
    )
    return (
        arr > 0,
        bounds,
        crs,
    )


def common_overview_shape():
    with rasterio.open(
        JOINT_COMMON_DOMAIN
    ) as src:
        return overview_shape(
            src
        )


def imshow_extent(bounds):
    return (
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
    )


def plot_disagreement_map(
    metric,
    season,
    countries,
):
    """
    Visual-only Annual-vs-season classification disagreement map.
    """
    shape = common_overview_shape()

    annual, bounds, _ = read_overview(
        metric_path(
            metric,
            "Annual",
        ),
        shape=shape,
    )

    seasonal, _, _ = read_overview(
        metric_path(
            metric,
            season,
        ),
        shape=shape,
    )

    common, _, _ = read_common_overview(
        shape
    )

    data = np.full(
        common.shape,
        np.nan,
        dtype=np.float32,
    )

    data[common] = (
        annual[common]
        != seasonal[common]
    ).astype(
        np.float32
    )

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    image = ax.imshow(
        data,
        extent=imshow_extent(
            bounds
        ),
        origin="upper",
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )

    draw_country_boundaries(
        ax,
        countries,
    )

    apply_africa_extent(
        ax,
        countries,
    )

    clean_map_axis(
        ax
    )

    ax.set_title(
        f"{metric}: Annual vs {WINDOW_LABELS[season]} "
        f"classification disagreement"
    )

    cb = fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        ticks=[
            0,
            1,
        ],
    )

    cb.ax.set_yticklabels([
        "Agreement",
        "Disagreement",
    ])

    family = {
        "State": "A02",
        "Trend": "A03",
        "Performance": "A04",
    }[metric]

    stem = (
        f"{family}_{metric}_"
        f"Annual_vs_{season}_"
        f"disagreement_map"
    )

    save_figure(
        fig,
        stem,
        FIG_DIR_A,
    )

    figure_done(
        fig
    )


def plot_disagreement_frequency_map(
    metric,
    countries,
):
    """
    Number of quarterly windows (0–4) that disagree with Annual.
    """
    shape = common_overview_shape()

    annual, bounds, _ = read_overview(
        metric_path(
            metric,
            "Annual",
        ),
        shape=shape,
    )

    common, _, _ = read_common_overview(
        shape
    )

    q = np.zeros(
        common.shape,
        dtype=np.uint8,
    )

    for season in SEASONS:

        seasonal, _, _ = read_overview(
            metric_path(
                metric,
                season,
            ),
            shape=shape,
        )

        q += (
            common
            & (
                annual
                != seasonal
            )
        ).astype(
            np.uint8
        )

    data = q.astype(
        np.float32
    )

    data[
        ~common
    ] = np.nan

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    image = ax.imshow(
        data,
        extent=imshow_extent(
            bounds
        ),
        origin="upper",
        interpolation="nearest",
        vmin=0,
        vmax=4,
    )

    draw_country_boundaries(
        ax,
        countries,
    )

    apply_africa_extent(
        ax,
        countries,
    )

    clean_map_axis(
        ax
    )

    ax.set_title(
        f"{metric}: number of quarterly windows "
        f"disagreeing with Annual"
    )

    cb = fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        ticks=[
            0,
            1,
            2,
            3,
            4,
        ],
    )

    cb.set_label(
        "Quarterly windows disagreeing with Annual"
    )

    stem = (
        f"A05_{metric}_"
        f"disagreement_frequency_q0_q4"
    )

    save_figure(
        fig,
        stem,
        FIG_DIR_A,
    )

    figure_done(
        fig
    )


# =============================================================================
# 5. A01 — CLASS COMPOSITION
# =============================================================================

def plot_A01_class_composition(
    composition_df,
):
    """
    One stacked bar figure per metric.
    """
    print(
        "[A01] Class composition..."
    )

    for metric in METRICS:

        sub = composition_df.loc[
            composition_df[
                "metric"
            ]
            == metric
        ].copy()

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        x = np.arange(
            len(
                WINDOWS
            )
        )

        bottom = np.zeros(
            len(
                WINDOWS
            ),
            dtype=float,
        )

        for code in CLASS_CODES[
            metric
        ]:

            vals = []

            for w in WINDOWS:

                row = sub.loc[
                    (
                        sub[
                            "window"
                        ]
                        == w
                    )
                    & (
                        sub[
                            "class_code"
                        ]
                        == code
                    ),
                    "pct_domain",
                ]

                vals.append(
                    float(
                        row.iloc[
                            0
                        ]
                    )
                )

            vals = np.asarray(
                vals
            )

            ax.bar(
                x,
                vals,
                bottom=bottom,
                label=(
                    CLASS_LABELS[
                        metric
                    ][code]
                ),
            )

            bottom += vals

        ax.set_xticks(
            x
        )

        ax.set_xticklabels([
            WINDOW_LABELS[
                w
            ]
            for w in WINDOWS
        ])

        ax.set_ylabel(
            "Share of joint common domain (%)"
        )

        ax.set_ylim(
            0,
            100,
        )

        ax.set_title(
            f"{metric} class composition across temporal representations"
        )

        ax.legend(
            frameon=False,
        )

        despine_chart(
            ax
        )

        save_figure(
            fig,
            f"A01_{metric}_class_composition",
            FIG_DIR_A,
        )

        figure_done(
            fig
        )


# =============================================================================
# 6. A02–A05 — MAPS
# =============================================================================

def plot_A02_A05_maps():
    print(
        "[A02–A05] Ecological disagreement maps..."
    )

    countries = load_country_boundaries()

    for metric in METRICS:

        for season in SEASONS:
            plot_disagreement_map(
                metric,
                season,
                countries,
            )

        plot_disagreement_frequency_map(
            metric,
            countries,
        )


# =============================================================================
# 7. A06 — COMPOSITION VS SPATIAL DISAGREEMENT
# =============================================================================

def plot_A06_composition_vs_spatial(
    pairwise_df,
):
    print(
        "[A06] Composition vs spatial disagreement..."
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 7)
    )

    for metric in METRICS:

        sub = pairwise_df.loc[
            pairwise_df[
                "metric"
            ]
            == metric
        ]

        ax.scatter(
            sub[
                "compositional_shift_pp"
            ],
            sub[
                "spatial_disagreement_pct"
            ],
            label=metric,
            s=70,
        )

        for _, row in sub.iterrows():

            ax.annotate(
                WINDOW_SHORT_LABELS[
                    row[
                        "season"
                    ]
                ],
                (
                    row[
                        "compositional_shift_pp"
                    ],
                    row[
                        "spatial_disagreement_pct"
                    ],
                ),
                xytext=(
                    4,
                    4,
                ),
                textcoords="offset points",
                fontsize=9,
            )

    max_val = max(
        pairwise_df[
            "compositional_shift_pp"
        ].max(),
        pairwise_df[
            "spatial_disagreement_pct"
        ].max(),
    )

    # Identity reference: composition shift = spatial disagreement.
    ax.plot(
        [
            0,
            max_val,
        ],
        [
            0,
            max_val,
        ],
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Compositional shift from Annual (percentage points)"
    )

    ax.set_ylabel(
        "Pixel-level spatial disagreement with Annual (%)"
    )

    ax.set_title(
        "Similar class proportions can conceal much larger spatial turnover"
    )

    ax.legend(
        frameon=False,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "A06_composition_vs_spatial_disagreement",
        FIG_DIR_A,
    )

    figure_done(
        fig
    )


# =============================================================================
# 8. A07 — COUNTRY × QUARTER DISAGREEMENT HEATMAPS
# =============================================================================

def plot_A07_country_heatmaps(
    country_df,
):
    print(
        "[A07] Country × quarter disagreement heatmaps..."
    )

    for metric in METRICS:

        sub = country_df.loc[
            country_df[
                "metric"
            ]
            == metric
        ].copy()

        ordering = (
            sub.groupby(
                [
                    "country_id",
                    "country",
                ],
                as_index=False,
            )[
                "disagreement_pct"
            ]
            .mean()
            .sort_values(
                "disagreement_pct",
                ascending=False,
            )
        )

        country_order = ordering[
            "country_id"
        ].tolist()

        country_names = (
            ordering.set_index(
                "country_id"
            )[
                "country"
            ]
            .to_dict()
        )

        matrix = np.full(
            (
                len(
                    country_order
                ),
                len(
                    SEASONS
                ),
            ),
            np.nan,
            dtype=float,
        )

        for i, cid in enumerate(
            country_order
        ):

            for j, season in enumerate(
                SEASONS
            ):

                row = sub.loc[
                    (
                        sub[
                            "country_id"
                        ]
                        == cid
                    )
                    & (
                        sub[
                            "season"
                        ]
                        == season
                    ),
                    "disagreement_pct",
                ]

                if not row.empty:
                    matrix[
                        i,
                        j,
                    ] = float(
                        row.iloc[
                            0
                        ]
                    )

        fig, ax = plt.subplots(
            figsize=(8, 13)
        )

        image = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
        )

        ax.set_xticks(
            np.arange(
                len(
                    SEASONS
                )
            )
        )

        ax.set_xticklabels([
            WINDOW_LABELS[
                s
            ]
            for s in SEASONS
        ])

        ax.set_yticks(
            np.arange(
                len(
                    country_order
                )
            )
        )

        ax.set_yticklabels([
            country_names[
                cid
            ]
            for cid in country_order
        ])

        ax.set_xlabel(
            "Quarterly temporal representation"
        )

        ax.set_ylabel(
            "Country"
        )

        ax.set_title(
            f"{metric}: country-level spatial disagreement with Annual"
        )

        cb = fig.colorbar(
            image,
            ax=ax,
            fraction=0.03,
            pad=0.02,
        )

        cb.set_label(
            "Country common-domain disagreement (%)"
        )

        save_figure(
            fig,
            f"A07_{metric}_country_quarter_disagreement_heatmap",
            FIG_DIR_A,
        )

        figure_done(
            fig
        )


# =============================================================================
# 9. A08 — TREND TRANSITION MATRICES
# =============================================================================

def plot_A08_trend_transition(
    transition_df,
):
    print(
        "[A08] Trend transition matrices..."
    )

    for season in SEASONS:

        sub = transition_df.loc[
            transition_df[
                "season"
            ]
            == season
        ].copy()

        matrix = np.zeros(
            (
                3,
                3,
            ),
            dtype=float,
        )

        for annual_code in [
            1,
            2,
            3,
        ]:

            for season_code in [
                1,
                2,
                3,
            ]:

                row = sub.loc[
                    (
                        sub[
                            "annual_class_code"
                        ]
                        == annual_code
                    )
                    & (
                        sub[
                            "season_class_code"
                        ]
                        == season_code
                    ),
                    "row_conditional_pct",
                ]

                matrix[
                    annual_code - 1,
                    season_code - 1,
                ] = float(
                    row.iloc[
                        0
                    ]
                )

        fig, ax = plt.subplots(
            figsize=(7, 6.5)
        )

        image = ax.imshow(
            matrix,
            vmin=0,
            vmax=100,
        )

        ax.set_xticks([
            0,
            1,
            2,
        ])

        ax.set_yticks([
            0,
            1,
            2,
        ])

        ax.set_xticklabels([
            TREND_LABELS[
                c
            ]
            for c in [
                1,
                2,
                3,
            ]
        ])

        ax.set_yticklabels([
            TREND_LABELS[
                c
            ]
            for c in [
                1,
                2,
                3,
            ]
        ])

        ax.set_xlabel(
            f"{WINDOW_LABELS[season]} Trend class"
        )

        ax.set_ylabel(
            "Annual Trend class"
        )

        ax.set_title(
            f"Trend transition from Annual to {WINDOW_LABELS[season]}"
        )

        for r in range(
            3
        ):
            for c in range(
                3
            ):
                ax.text(
                    c,
                    r,
                    f"{matrix[r, c]:.1f}%",
                    ha="center",
                    va="center",
                )

        cb = fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

        cb.set_label(
            "Share of Annual class (%)"
        )

        save_figure(
            fig,
            f"A08_Trend_transition_Annual_to_{season}",
            FIG_DIR_A,
        )

        figure_done(
            fig
        )


# =============================================================================
# 10. CONSOLE SUMMARY
# =============================================================================

def print_key_results(
    pairwise_df,
    transition_df,
    audit_df,
):
    print()
    print("=" * 108)
    print("CHAPTER A — KEY EXPLORATORY RESULTS")
    print("=" * 108)

    print()
    print(
        pairwise_df[
            [
                "metric",
                "season_label",
                "compositional_shift_pp",
                "spatial_disagreement_pct",
                "hidden_instability_fraction_pct",
            ]
        ]
        .round(
            3
        )
        .to_string(
            index=False
        )
    )

    print()
    print(
        "Trend Annual-improvement transition mechanism "
        "(conditional on Annual improvement):"
    )

    annual_improve = transition_df.loc[
        transition_df[
            "annual_class_code"
        ]
        == 3
    ]

    pivot = (
        annual_improve.pivot(
            index="season_label",
            columns="season_class_code",
            values="row_conditional_pct",
        )
        .reindex(
            columns=[1, 2, 3]
        ).rename(columns={1: "Supported decline", 2: "No supported trend", 3: "Supported improvement"})
    )

    print(
        pivot.round(
            3
        ).to_string()
    )

    failed = audit_df.loc[
        ~audit_df[
            "pass"
        ]
    ]

    print()
    print(
        f"Identity audits: "
        f"{len(audit_df) - len(failed)}/{len(audit_df)} PASS"
    )

    print("=" * 108)


# =============================================================================
# 11. MAIN
# =============================================================================

def main():

    configure_matplotlib()
    ensure_visual_directories()
    validate_core_visual_inputs()

    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 108)
    print("15A — ECOLOGICAL SENSITIVITY EXPLORATORY VISUAL ATLAS")
    print("=" * 108)
    print(
        "Quantitative summaries: full 250-m joint common domain"
    )
    print(
        f"Map overviews          : maximum dimension {MAP_MAX_DIM:,} pixels"
    )
    print(
        f"Force rebuild          : {FORCE_REBUILD}"
    )
    print(
        f"Figure output          : {FIG_DIR_A}"
    )
    print("=" * 108)

    (
        composition_df,
        pairwise_df,
        country_df,
        transition_df,
        audit_df,
    ) = build_exact_summaries()

    failed = audit_df.loc[
        ~audit_df[
            "pass"
        ]
    ]

    if not failed.empty:
        raise RuntimeError(
            "Identity audit failure. "
            "Figures were not generated."
        )

    plot_A01_class_composition(
        composition_df
    )

    plot_A02_A05_maps()

    plot_A06_composition_vs_spatial(
        pairwise_df
    )

    plot_A07_country_heatmaps(
        country_df
    )

    plot_A08_trend_transition(
        transition_df
    )

    print_key_results(
        pairwise_df,
        transition_df,
        audit_df,
    )

    print()
    print("=" * 108)
    print("15A COMPLETE")
    print("=" * 108)
    print(
        f"Figures       : {FIG_DIR_A}"
    )
    print(
        f"Summary CSVs  : {INTERMEDIATE_DIR}"
    )
    print(
        "STATUS        : PASS"
    )
    print()
    print(
        "Next visual chapter after review: "
        "15B restoration-monitoring exploration."
    )


if __name__ == "__main__":
    main()

# %%
