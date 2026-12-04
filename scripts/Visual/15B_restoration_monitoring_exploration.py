#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15B_restoration_monitoring_exploration.py

EXPLORATORY VISUAL ATLAS — CHAPTER B
=====================================

Question:
    How temporally robust is apparent ecological improvement relevant to
    restoration monitoring?

POLICY / INTERPRETATION BOUNDARY
--------------------------------
This script does NOT map "area restored" or "area under restoration".

Primary signal:
    Trend == 3
    interpreted as a statistically supported improvement signal.

Conservative sensitivity:
    Historical State == Persistent Poor (2001–2003)
    AND Trend == supported improvement
    AND Performance in {moderate gain, strong gain}

The conservative criterion is used only as corroborating ecological evidence.
It is NOT an official KMGBF Target 2 indicator.

REQUIRES
--------
1. visual_config.py in the same folder (or otherwise importable).
2. Script 14 restoration-monitoring outputs under:
       analysis/outputs/restoration_monitoring/

OUTPUT FAMILIES
---------------
B01  Annual vs quarterly extent of supported improvement
B02  Annual + quarterly supported-improvement footprint maps
B03  Annual supported-improvement persistence map, labelled None–All four
B04  Exact persistence distribution, labelled None–All four
B05  Higher-persistence core vs conditional/weakly reproduced envelope
B06  Mechanism when Annual supported improvement is not reproduced
B07  Pairwise Annual retention across quarters
B08  Broad Trend-positive vs conservative STP persistence (None–All four)
B09  Broad vs conservative higher-persistence spatial footprints
B10  Country q4 retention choropleth
B11  Country Annual improvement extent vs q4 retention
B12  Country broad-vs-conservative q4 retention comparison

MAP NOTE
--------
Maps are visual overviews downsampled using nearest-neighbour resampling.
All percentages shown in charts come from the exact full-resolution Script 14
outputs, not from the overview arrays.

Designed for standard Python / Spyder execution.
No argparse.
"""
#%%
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling

try:
    from visual_config import (
        PROJECT_ROOT,
        FIG_DIR_B,
        VISUAL_INTERMEDIATE_DIR,
        OUTPUTS_ROOT,
        JOINT_COMMON_DOMAIN,
        WINDOWS,
        SEASONS,
        WINDOW_LABELS,
        WINDOW_SHORT_LABELS,
        STATE_LABELS,
        TREND_LABELS,
        PERFORMANCE_LABELS,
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
        "Could not import visual_config.py. Save visual_config.py in the same "
        "folder as this script or add its folder to PYTHONPATH."
    ) from exc


# =============================================================================
# 1. CONFIG
# =============================================================================

RESTORATION_DIR = (
    OUTPUTS_ROOT
    / "restoration_monitoring"
)

SCRIPT14 = {
    "extent": (
        RESTORATION_DIR
        / "14_restoration_monitoring_extent.csv"
    ),
    "pairwise": (
        RESTORATION_DIR
        / "14_restoration_monitoring_pairwise.csv"
    ),
    "persistence": (
        RESTORATION_DIR
        / "14_restoration_monitoring_persistence.csv"
    ),
    "transition": (
        RESTORATION_DIR
        / "14_restoration_monitoring_transition_mechanism.csv"
    ),
    "country": (
        RESTORATION_DIR
        / "14_restoration_monitoring_country.csv"
    ),
    "summary": (
        RESTORATION_DIR
        / "14_restoration_monitoring_summary.csv"
    ),
    "audit": (
        RESTORATION_DIR
        / "14_restoration_monitoring_identity_audit.csv"
    ),
    "input_qa": (
        RESTORATION_DIR
        / "14_restoration_monitoring_input_class_qa.csv"
    ),
}

INTERMEDIATE_DIR = (
    VISUAL_INTERMEDIATE_DIR
    / "B_restoration_monitoring"
)

MAP_MAX_DIM = 1600
SHOW_FIGURES = False

TREND_IMPROVEMENT = 3
STATE_HISTORICAL_POOR = 1  # Historical Persistent Poor 2001–2003
PERFORMANCE_GAIN_CODES = (4, 5)

PRIMARY_SIGNAL_NAME = "Trend_positive"
CONSERVATIVE_SIGNAL_NAME = "Conservative_STP_improvement" # Output field for historical recovery

PRIMARY_SIGNAL_LABEL = "Supported improvement"
CONSERVATIVE_SIGNAL_LABEL = "Historical poor-State recovery signal"

# q grouping for the simplified map:
# 0–1 = weakly reproduced
# 2   = conditional
# 3–4 = higher persistence
CORE_MIN_Q = 3

# Human-readable persistence labels used throughout the figures.
# These replace bare q codes (0,1,2,3,4), which are not intuitive to readers.
PERSISTENCE_TICK_LABELS = [
    "None",
    "One",
    "Two",
    "Three",
    "All four",
]

PERSISTENCE_LONG_LABELS = {
    0: "None of the quarters",
    1: "One quarter",
    2: "Two quarters",
    3: "Three quarters",
    4: "All four quarters",
}


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def figure_done(fig):
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def validate_script14_outputs():
    missing = [
        p
        for p in SCRIPT14.values()
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing Script 14 output(s):\n"
            + "\n".join(
                f"  - {p}"
                for p in missing
            )
        )


def load_script14_tables():
    validate_script14_outputs()

    tables = {
        key: pd.read_csv(path)
        for key, path in SCRIPT14.items()
    }

    failed = tables["audit"].loc[
        ~tables["audit"]["pass"].astype(bool)
    ]

    if not failed.empty:
        raise RuntimeError(
            "Script 14 audit failure. Visualisation stopped:\n"
            + failed.to_string(index=False)
        )

    return tables


def overview_shape(src):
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


def common_overview_shape():
    with rasterio.open(
        JOINT_COMMON_DOMAIN
    ) as src:
        return overview_shape(
            src
        )


def read_overview(path, shape):
    with rasterio.open(
        path
    ) as src:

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
        shape,
    )

    return (
        arr > 0,
        bounds,
        crs,
    )


def imshow_extent(bounds):
    return (
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
    )


def draw_signal_map(
    ax,
    data,
    bounds,
    countries,
    title,
    vmin=None,
    vmax=None,
    colorbar=False,
    colorbar_label=None,
    ticks=None,
    ticklabels=None,
):
    image = ax.imshow(
        data,
        extent=imshow_extent(
            bounds
        ),
        origin="upper",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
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
        title
    )

    if colorbar:
        cb = ax.figure.colorbar(
            image,
            ax=ax,
            fraction=0.035,
            pad=0.02,
            ticks=ticks,
        )

        if colorbar_label:
            cb.set_label(
                colorbar_label
            )

        if ticklabels is not None:
            cb.ax.set_yticklabels(
                ticklabels
            )

    return image


def load_monitoring_overviews():
    """
    Read all exact production rasters once at visual-overview resolution.
    """
    shape = common_overview_shape()

    common, bounds, crs = read_common_overview(
        shape
    )

    state = {}
    trend = {}
    performance = {}

    for w in WINDOWS:
        state[w], _, _ = read_overview(
            (PROJECT_ROOT / "Codes" / "Africa" / "STATE_3year_Consensus" / w /
             f"State3yr_Baseline_2001_2003_ecological_parametric_{w}_EA250m.tif"),
            shape,
        )

        trend[w], _, _ = read_overview(
            trend_raster(w),
            shape,
        )

        performance[w], _, _ = read_overview(
            performance_raster(w),
            shape,
        )

    primary = {
        w: (
            common
            & (
                trend[w]
                == TREND_IMPROVEMENT
            )
        )
        for w in WINDOWS
    }

    conservative = {
        w: (
            common
            & (
                state[w]
                == STATE_HISTORICAL_POOR
            )
            & (
                trend[w]
                == TREND_IMPROVEMENT
            )
            & np.isin(
                performance[w],
                PERFORMANCE_GAIN_CODES,
            )
        )
        for w in WINDOWS
    }

    q_primary = np.zeros(
        shape,
        dtype=np.uint8,
    )

    q_conservative = np.zeros(
        shape,
        dtype=np.uint8,
    )

    for season in SEASONS:
        q_primary += primary[
            season
        ].astype(
            np.uint8
        )

        q_conservative += conservative[
            season
        ].astype(
            np.uint8
        )

    return {
        "shape": shape,
        "common": common,
        "bounds": bounds,
        "crs": crs,
        "state": state,
        "trend": trend,
        "performance": performance,
        "primary": primary,
        "conservative": conservative,
        "q_primary": q_primary,
        "q_conservative": q_conservative,
    }


def exact_q_rows(
    persistence_df,
    signal_name,
):
    sub = persistence_df.loc[
        (
            persistence_df[
                "signal"
            ]
            == signal_name
        )
        & (
            persistence_df[
                "persistence_type"
            ]
            == "Annual_focal_q_distribution"
        )
    ].copy()

    sub[
        "q_seasons_reproduced"
    ] = pd.to_numeric(
        sub[
            "q_seasons_reproduced"
        ]
    ).astype(int)

    return sub.sort_values(
        "q_seasons_reproduced"
    )


# =============================================================================
# 3. B01 — ANNUAL VS QUARTERLY IMPROVEMENT EXTENT
# =============================================================================

def plot_B01_extent(
    extent_df,
):
    print(
        "[B01] Supported-improvement extent..."
    )

    sub = extent_df.loc[
        extent_df[
            "signal"
        ]
        == PRIMARY_SIGNAL_NAME
    ].copy()

    order = {
        w: i
        for i, w in enumerate(
            WINDOWS
        )
    }

    sub["order"] = sub[
        "window"
    ].map(
        order
    )

    sub = sub.sort_values(
        "order"
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 6)
    )

    x = np.arange(
        len(sub)
    )

    ax.bar(
        x,
        sub[
            "pct_joint_common_domain"
        ],
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[w]
        for w in sub[
            "window"
        ]
    ])

    ax.set_ylabel(
        "Share of joint common domain (%)"
    )

    ax.set_title(
        "Extent of statistically supported improvement "
        "depends on temporal representation"
    )

    for i, value in enumerate(
        sub[
            "pct_joint_common_domain"
        ]
    ):
        ax.text(
            i,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B01_supported_improvement_extent",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 4. B02 — ANNUAL + QUARTERLY SUPPORTED-IMPROVEMENT MAPS
# =============================================================================

def plot_B02_improvement_maps(
    visual,
):
    print(
        "[B02] Supported-improvement footprint maps..."
    )

    countries = load_country_boundaries()

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(20, 7),
    )

    for ax, w in zip(
        axes,
        WINDOWS,
    ):

        signal = visual[
            "primary"
        ][w]

        data = np.full(
            visual[
                "shape"
            ],
            np.nan,
            dtype=np.float32,
        )

        data[
            signal
        ] = 1.0

        draw_signal_map(
            ax=ax,
            data=data,
            bounds=visual[
                "bounds"
            ],
            countries=countries,
            title=WINDOW_LABELS[
                w
            ],
            vmin=0,
            vmax=1,
        )

    fig.suptitle(
        "Spatial footprint of statistically supported improvement",
        fontsize=14,
    )

    save_figure(
        fig,
        "B02_supported_improvement_Annual_and_quarters_maps",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 5. B03 — q0–q4 PERSISTENCE MAP
# =============================================================================

def plot_B03_q_map(
    visual,
):
    print(
        "[B03] Annual supported-improvement q0–q4 persistence map..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "primary"
    ][
        "Annual"
    ]

    data = visual[
        "q_primary"
    ].astype(
        np.float32
    )

    data[
        ~annual
    ] = np.nan

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_signal_map(
        ax=ax,
        data=data,
        bounds=visual[
            "bounds"
        ],
        countries=countries,
        title=(
            "Annual supported improvement reproduced "
            "across quarterly representations"
        ),
        vmin=0,
        vmax=4,
        colorbar=True,
        colorbar_label=(
            "Quarterly windows reproducing Annual improvement"
        ),
        ticks=[
            0,
            1,
            2,
            3,
            4,
        ],
        ticklabels=PERSISTENCE_TICK_LABELS,
    )

    save_figure(
        fig,
        "B03_supported_improvement_q0_q4_persistence_map",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 6. B04 — EXACT q DISTRIBUTION
# =============================================================================

def plot_B04_q_distribution(
    persistence_df,
):
    print(
        "[B04] Exact q0–q4 persistence distribution..."
    )

    sub = exact_q_rows(
        persistence_df,
        PRIMARY_SIGNAL_NAME,
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    q = sub[
        "q_seasons_reproduced"
    ].to_numpy()

    pct = sub[
        "pct_of_Annual_signal"
    ].to_numpy()

    ax.bar(
        q,
        pct,
    )

    ax.set_xticks([
        0,
        1,
        2,
        3,
        4,
    ])

    ax.set_xticklabels(
        PERSISTENCE_TICK_LABELS
    )

    ax.set_xlabel(
        "Quarterly windows reproducing the Annual supported-improvement signal"
    )

    ax.set_ylabel(
        "Share of Annual supported-improvement footprint (%)"
    )

    ax.set_title(
        "Annual supported improvement shows graded reproduction "
        "across quarterly windows"
    )

    for x, value in zip(
        q,
        pct,
    ):
        ax.text(
            x,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B04_supported_improvement_q0_q4_distribution",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 7. B05 — CORE / CONDITIONAL / WEAK ENVELOPE
# =============================================================================

def plot_B05_core_envelope(
    visual,
):
    print(
        "[B05] Higher-persistence core vs conditional envelope..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "primary"
    ][
        "Annual"
    ]

    q = visual[
        "q_primary"
    ]

    # 1 = weakly reproduced (q0–1)
    # 2 = conditional (q2)
    # 3 = higher persistence (q3–4)
    grouped = np.full(
        visual[
            "shape"
        ],
        np.nan,
        dtype=np.float32,
    )

    grouped[
        annual
        & (
            q <= 1
        )
    ] = 1

    grouped[
        annual
        & (
            q == 2
        )
    ] = 2

    grouped[
        annual
        & (
            q >= CORE_MIN_Q
        )
    ] = 3

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_signal_map(
        ax=ax,
        data=grouped,
        bounds=visual[
            "bounds"
        ],
        countries=countries,
        title=(
            "Annual supported-improvement footprint: "
            "higher-persistence core and conditional envelope"
        ),
        vmin=1,
        vmax=3,
        colorbar=True,
        ticks=[
            1,
            2,
            3,
        ],
        ticklabels=[
            "Weakly reproduced\n(q0–1)",
            "Conditional\n(q2)",
            "Higher persistence\n(q3–4)",
        ],
    )

    save_figure(
        fig,
        "B05_supported_improvement_core_conditional_envelope_map",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 8. B06 — LOSS MECHANISM
# =============================================================================

def plot_B06_loss_mechanism(
    transition_df,
):
    print(
        "[B06] Mechanism when Annual improvement is not reproduced..."
    )

    sub = transition_df.copy()

    x = np.arange(
        len(
            SEASONS
        )
    )

    neutral = np.array([
        float(
            sub.loc[
                sub[
                    "season"
                ]
                == season,
                "weakened_to_neutral_pct_of_lost",
            ].iloc[
                0
            ]
        )
        for season in SEASONS
    ])

    decline = np.array([
        float(
            sub.loc[
                sub[
                    "season"
                ]
                == season,
                "reversed_to_degradation_pct_of_lost",
            ].iloc[
                0
            ]
        )
        for season in SEASONS
    ])

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        x,
        neutral,
        label="No supported trend",
    )

    ax.bar(
        x,
        decline,
        bottom=neutral,
        label="Supported decline",
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in SEASONS
    ])

    ax.set_ylabel(
        "Share of lost Annual improvement (%)"
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.set_title(
        "Loss of Annual improvement almost always reflects "
        "loss of directional support, not reversal"
    )

    ax.legend(
        frameon=False,
    )

    for i in range(
        len(
            SEASONS
        )
    ):
        ax.text(
            i,
            neutral[i] / 2,
            f"{neutral[i]:.1f}%",
            ha="center",
            va="center",
        )

        ax.text(
            i,
            neutral[i] + decline[i],
            f"{decline[i]:.2f}% decline",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B06_supported_improvement_loss_mechanism",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 9. B07 — PAIRWISE ANNUAL RETENTION
# =============================================================================

def plot_B07_pairwise_retention(
    pairwise_df,
):
    print(
        "[B07] Pairwise Annual retention..."
    )

    sub = pairwise_df.loc[
        pairwise_df[
            "signal"
        ]
        == PRIMARY_SIGNAL_NAME
    ].copy()

    order = {
        s: i
        for i, s in enumerate(
            SEASONS
        )
    }

    sub["order"] = sub[
        "season"
    ].map(
        order
    )

    sub = sub.sort_values(
        "order"
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    x = np.arange(
        len(sub)
    )

    y = sub[
        "annual_retention_pct"
    ].to_numpy()

    ax.vlines(
        x,
        0,
        y,
        linewidth=1.2,
    )

    ax.scatter(
        x,
        y,
        s=80,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in sub[
            "season"
        ]
    ])

    ax.set_ylabel(
        "Annual supported-improvement footprint retained (%)"
    )

    ax.set_title(
        "Less than three-fifths of Annual supported improvement "
        "is retained in any single quarter"
    )

    ax.set_ylim(
        0,
        100,
    )

    for i, value in enumerate(
        y
    ):
        ax.text(
            i,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B07_supported_improvement_pairwise_Annual_retention",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 10. B08 — BROAD VS CONSERVATIVE PERSISTENCE
# =============================================================================

def plot_B08_broad_vs_conservative(
    persistence_df,
):
    print(
        "[B08] Broad vs conservative persistence..."
    )

    broad = exact_q_rows(
        persistence_df,
        PRIMARY_SIGNAL_NAME,
    )

    conservative = exact_q_rows(
        persistence_df,
        CONSERVATIVE_SIGNAL_NAME,
    )

    q = np.arange(
        5
    )

    broad_pct = broad[
        "pct_of_Annual_signal"
    ].to_numpy()

    conservative_pct = conservative[
        "pct_of_Annual_signal"
    ].to_numpy()

    width = 0.38

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        q - width / 2,
        broad_pct,
        width=width,
        label=PRIMARY_SIGNAL_LABEL,
    )

    ax.bar(
        q + width / 2,
        conservative_pct,
        width=width,
        label=CONSERVATIVE_SIGNAL_LABEL,
    )

    ax.set_xticks(
        q
    )

    ax.set_xticklabels(
        PERSISTENCE_TICK_LABELS
    )

    ax.set_xlabel(
        "Quarterly windows reproducing the respective Annual signal"
    )

    ax.set_ylabel(
        "Share of respective Annual footprint (%)"
    )

    ax.set_title(
        "Adding State and Performance narrows the footprint "
        "but does not increase temporal persistence"
    )

    ax.legend(
        frameon=False,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B08_broad_vs_conservative_q0_q4_persistence",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 11. B09 — BROAD VS CONSERVATIVE HIGHER-PERSISTENCE MAPS
# =============================================================================

def plot_B09_broad_vs_conservative_maps(
    visual,
):
    print(
        "[B09] Broad vs conservative higher-persistence maps..."
    )

    countries = load_country_boundaries()

    broad_core = (
        visual[
            "primary"
        ][
            "Annual"
        ]
        & (
            visual[
                "q_primary"
            ]
            >= CORE_MIN_Q
        )
    )

    conservative_core = (
        visual[
            "conservative"
        ][
            "Annual"
        ]
        & (
            visual[
                "q_conservative"
            ]
            >= CORE_MIN_Q
        )
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 8),
    )

    for ax, mask, title in [
        (
            axes[0],
            broad_core,
            (
                "Supported improvement\n"
                "reproduced in ≥3 quarters"
            ),
        ),
        (
            axes[1],
            conservative_core,
            (
                "Conservative STP improvement\n"
                "reproduced in ≥3 quarters"
            ),
        ),
    ]:

        data = np.full(
            visual[
                "shape"
            ],
            np.nan,
            dtype=np.float32,
        )

        data[
            mask
        ] = 1

        draw_signal_map(
            ax=ax,
            data=data,
            bounds=visual[
                "bounds"
            ],
            countries=countries,
            title=title,
            vmin=0,
            vmax=1,
        )

    fig.suptitle(
        "Higher-persistence ecological improvement under broad "
        "and conservative criteria",
        fontsize=14,
    )

    save_figure(
        fig,
        "B09_broad_vs_conservative_higher_persistence_maps",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 12. COUNTRY MAP HELPERS
# =============================================================================

def normalise_code(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"[^A-Z0-9]+",
        "",
        str(value).upper(),
    )


def find_country_join_column(
    gdf,
    country_codes,
):
    """
    Find the boundary attribute with strongest overlap with Script 14 country
    codes (normally ISO3).

    This avoids hard-coding one geopackage field name.
    """
    target = {
        normalise_code(
            x
        )
        for x in country_codes
        if normalise_code(
            x
        )
    }

    preferred = [
        "ISO_A3",
        "ADM0_A3",
        "ISO3",
        "ISO",
        "COUNTRY",
        "CODE",
    ]

    columns = list(
        gdf.columns
    )

    ordered = []

    for name in preferred:
        if name in columns:
            ordered.append(
                name
            )

    ordered.extend([
        c
        for c in columns
        if c not in ordered
        and c != gdf.geometry.name
    ])

    best_col = None
    best_overlap = -1

    for col in ordered:

        try:
            vals = {
                normalise_code(
                    x
                )
                for x in gdf[
                    col
                ].dropna()
            }
        except Exception:
            continue

        overlap = len(
            target
            & vals
        )

        if overlap > best_overlap:
            best_col = col
            best_overlap = overlap

    if best_col is None or best_overlap < 10:
        raise RuntimeError(
            "Could not identify a country-code field in the Africa "
            "boundary geopackage with adequate overlap with Script 14."
        )

    return (
        best_col,
        best_overlap,
    )


def country_choropleth_table(
    country_df,
):
    countries = load_country_boundaries()

    codes = country_df[
        "country"
    ].astype(
        str
    ).tolist()

    join_col, overlap = find_country_join_column(
        countries,
        codes,
    )

    print(
        f"  Country map join field: {join_col} "
        f"({overlap} matching codes)"
    )

    countries = countries.copy()

    countries[
        "_join_code"
    ] = countries[
        join_col
    ].map(
        normalise_code
    )

    lookup = country_df.copy()

    lookup[
        "_join_code"
    ] = lookup[
        "country"
    ].map(
        normalise_code
    )

    merged = countries.merge(
        lookup,
        on="_join_code",
        how="left",
    )

    return merged


# =============================================================================
# 13. B10 — COUNTRY q4 RETENTION CHOROPLETH
# =============================================================================

def plot_B10_country_q4_map(
    country_df,
):
    print(
        "[B10] Country q4 retention choropleth..."
    )

    gdf = country_choropleth_table(
        country_df
    )

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    gdf.plot(
        column=(
            "q4_Trend_positive_retention_pct_of_Annual"
        ),
        ax=ax,
        legend=True,
        missing_kwds={
            "label": "No value",
        },
        legend_kwds={
            "label": (
                "Annual supported improvement retained "
                "in all four quarters (%)"
            )
        },
    )

    gdf.boundary.plot(
        ax=ax,
        linewidth=0.35,
    )

    apply_africa_extent(
        ax,
        gdf,
    )

    clean_map_axis(
        ax
    )

    ax.set_title(
        "Country-level persistence of Annual supported improvement"
    )

    save_figure(
        fig,
        "B10_country_q4_supported_improvement_retention_map",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 14. B11 — COUNTRY EXTENT VS PERSISTENCE
# =============================================================================

def plot_B11_country_extent_vs_persistence(
    country_df,
):
    print(
        "[B11] Country improvement extent vs q4 retention..."
    )

    df = country_df.copy()

    fig, ax = plt.subplots(
        figsize=(8.5, 7)
    )

    ax.scatter(
        df[
            "annual_Trend_positive_pct_country_domain"
        ],
        df[
            "q4_Trend_positive_retention_pct_of_Annual"
        ],
        s=55,
    )

    ax.set_xlabel(
        "Annual supported improvement (% of country common domain)"
    )

    ax.set_ylabel(
        "Annual supported improvement retained in all four quarters (%)"
    )

    ax.set_title(
        "Large apparent improvement extent does not imply "
        "high temporal persistence"
    )

    # Annotate a small exploratory set of influential/extreme cases.
    selected = set()

    selected.update(
        df.nlargest(
            4,
            "annual_Trend_positive_pct_country_domain",
        )[
            "country"
        ]
    )

    selected.update(
        df.nlargest(
            4,
            "q4_Trend_positive_retention_pct_of_Annual",
        )[
            "country"
        ]
    )

    selected.update(
        df.nsmallest(
            4,
            "q4_Trend_positive_retention_pct_of_Annual",
        )[
            "country"
        ]
    )

    for _, row in df.loc[
        df[
            "country"
        ].isin(
            selected
        )
    ].iterrows():

        ax.annotate(
            str(
                row[
                    "country"
                ]
            ),
            (
                row[
                    "annual_Trend_positive_pct_country_domain"
                ],
                row[
                    "q4_Trend_positive_retention_pct_of_Annual"
                ],
            ),
            xytext=(
                4,
                4,
            ),
            textcoords="offset points",
            fontsize=8.5,
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B11_country_improvement_extent_vs_q4_persistence",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 15. B12 — BROAD VS CONSERVATIVE COUNTRY PERSISTENCE
# =============================================================================

def plot_B12_country_broad_vs_conservative(
    country_df,
):
    print(
        "[B12] Country broad-vs-conservative q4 retention..."
    )

    df = country_df.copy()

    x = df[
        "q4_Trend_positive_retention_pct_of_Annual"
    ]

    y = df[
        "q4_conservative_STP_retention_pct_of_Annual"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(
        x,
        y,
        s=55,
    )

    max_val = float(
        np.nanmax(
            np.concatenate([
                x.to_numpy(
                    dtype=float
                ),
                y.to_numpy(
                    dtype=float
                ),
            ])
        )
    )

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
        "Trend-only q4 retention (%)"
    )

    ax.set_ylabel(
        "Conservative STP q4 retention (%)"
    )

    ax.set_title(
        "Additional ecological corroboration does not uniformly "
        "increase temporal persistence"
    )

    diff = (
        y
        - x
    ).abs()

    top = df.loc[
        diff.nlargest(
            8
        ).index
    ]

    for _, row in top.iterrows():

        ax.annotate(
            str(
                row[
                    "country"
                ]
            ),
            (
                row[
                    "q4_Trend_positive_retention_pct_of_Annual"
                ],
                row[
                    "q4_conservative_STP_retention_pct_of_Annual"
                ],
            ),
            xytext=(
                4,
                4,
            ),
            textcoords="offset points",
            fontsize=8.5,
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "B12_country_broad_vs_conservative_q4_persistence",
        FIG_DIR_B,
    )

    figure_done(
        fig
    )


# =============================================================================
# 16. EXPLORATORY MANIFEST / CONSOLE SUMMARY
# =============================================================================

def write_manifest():
    rows = [
        ("B01", "Supported-improvement extent", "bar"),
        ("B02", "Annual and quarterly supported-improvement footprints", "map series"),
        ("B03", "Annual supported-improvement q0–q4 persistence", "map"),
        ("B04", "Exact q0–q4 persistence distribution", "bar"),
        ("B05", "Higher-persistence core vs conditional envelope", "map"),
        ("B06", "Loss-of-improvement mechanism", "stacked bar"),
        ("B07", "Pairwise Annual retention", "lollipop"),
        ("B08", "Broad vs conservative persistence", "grouped bar"),
        ("B09", "Broad vs conservative higher-persistence footprints", "paired maps"),
        ("B10", "Country q4 retention", "choropleth"),
        ("B11", "Country extent vs persistence", "scatter"),
        ("B12", "Country broad vs conservative q4 retention", "scatter"),
    ]

    manifest = pd.DataFrame(
        rows,
        columns=[
            "figure_id",
            "exploratory_question",
            "visual_type",
        ],
    )

    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        INTERMEDIATE_DIR
        / "B00_visual_manifest.csv"
    )

    manifest.to_csv(
        path,
        index=False,
    )

    return path


def print_key_results(
    tables,
):
    summary = tables[
        "summary"
    ].set_index(
        "metric"
    )[
        "value"
    ]

    print()
    print("=" * 108)
    print("CHAPTER B — KEY MONITORING RESULTS")
    print("=" * 108)

    print(
        "Annual supported improvement: "
        f"{summary['Annual_Trend_positive_pct_domain']:.2f}% "
        "of joint common domain"
    )

    print(
        "Quarterly supported-improvement extent range: "
        f"{summary['Trend_positive_min_season_pct_domain']:.2f}%–"
        f"{summary['Trend_positive_max_season_pct_domain']:.2f}%"
    )

    print(
        "Pairwise Annual retention range: "
        f"{summary['Trend_positive_min_pairwise_Annual_retention_pct']:.2f}%–"
        f"{summary['Trend_positive_max_pairwise_Annual_retention_pct']:.2f}%"
    )

    print(
        "Annual footprint reproduced in all 4 quarters: "
        f"{summary['Trend_positive_q4_retention_pct_of_Annual']:.2f}%"
    )

    print(
        "Annual footprint reproduced in >=3 quarters: "
        f"{summary['Trend_positive_q3plus_retention_pct_of_Annual']:.2f}%"
    )

    print()
    print(
        "Conservative STP q4 retention: "
        f"{summary['Conservative_STP_q4_retention_pct_of_Annual']:.2f}%"
    )

    print(
        "Conservative STP q3+ retention: "
        f"{summary['Conservative_STP_q3plus_retention_pct_of_Annual']:.2f}%"
    )

    mechanism = tables[
        "transition"
    ][
        [
            "season",
            "weakened_to_neutral_pct_of_lost",
            "reversed_to_degradation_pct_of_lost",
        ]
    ].copy()

    mechanism = mechanism.rename(
        columns={
            "weakened_to_neutral_pct_of_lost": (
                "lost_directional_support_pct"
            ),
            "reversed_to_degradation_pct_of_lost": (
                "supported_decline_pct"
            ),
        }
    )

    print()
    print(
        "When Annual supported improvement is not reproduced:"
    )

    print(
        mechanism.round(
            3
        ).to_string(
            index=False
        )
    )

    print("=" * 108)


# =============================================================================
# 17. MAIN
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
    print("15B — RESTORATION-MONITORING EXPLORATORY VISUAL ATLAS")
    print("=" * 108)
    print(
        "Primary signal      : statistically supported Trend improvement"
    )
    print(
        "Conservative check  : Historical Persistent Poor + supported improvement + Performance gain"
    )
    print(
        "Interpretation      : ecological monitoring signal, NOT area under restoration"
    )
    print(
        f"Map overview max dim : {MAP_MAX_DIM:,} pixels"
    )
    print(
        f"Figure output        : {FIG_DIR_B}"
    )
    print("=" * 108)

    tables = load_script14_tables()

    # Maps are read once at overview resolution and reused.
    visual = load_monitoring_overviews()

    plot_B01_extent(
        tables["extent"]
    )

    plot_B02_improvement_maps(
        visual
    )

    plot_B03_q_map(
        visual
    )

    plot_B04_q_distribution(
        tables[
            "persistence"
        ]
    )

    plot_B05_core_envelope(
        visual
    )

    plot_B06_loss_mechanism(
        tables[
            "transition"
        ]
    )

    plot_B07_pairwise_retention(
        tables[
            "pairwise"
        ]
    )

    plot_B08_broad_vs_conservative(
        tables[
            "persistence"
        ]
    )

    plot_B09_broad_vs_conservative_maps(
        visual
    )

    plot_B10_country_q4_map(
        tables[
            "country"
        ]
    )

    plot_B11_country_extent_vs_persistence(
        tables[
            "country"
        ]
    )

    plot_B12_country_broad_vs_conservative(
        tables[
            "country"
        ]
    )

    manifest_path = write_manifest()

    print_key_results(
        tables
    )

    print()
    print("=" * 108)
    print("15B COMPLETE")
    print("=" * 108)
    print(
        f"Figures   : {FIG_DIR_B}"
    )
    print(
        f"Manifest  : {manifest_path}"
    )
    print(
        "STATUS    : PASS"
    )
    print()
    print(
        "Next visual chapter after review: "
        "15C degradation-to-decision exploration."
    )


if __name__ == "__main__":
    main()
# %%
