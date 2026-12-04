#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15D_financial_allocation_exploration.py

EXPLORATORY VISUAL ATLAS — CHAPTER D
=====================================

Question:
    How does observation-window sensitivity propagate into prospective
    restoration expenditure, national prioritisation and resource allocation?

INTERPRETATION BOUNDARY
-----------------------
All monetary values are scenario-based PROSPECTIVE direct project costs
(2024 USD) under the previously defined restoration portfolio.

They are NOT:
    - realised expenditure;
    - financial loss;
    - wasted or misallocated finance;
    - restoration benefits;
    - BCR/ROI;
    - social welfare impacts;
    - proof of optimal allocation.

PRIMARY PORTFOLIO
-----------------
    Pmin = 1 pixel = 6.25 ha
    Participating LULCs = Cropland, Tree cover, Shrubland, Grassland
    Costs fixed by LULC across observation windows.

OUTPUT FAMILIES
---------------
D01  Annual restoration-decision attrition funnel
D02  Area change vs prospective-cost change across observation windows
D03  Annual LULC area share vs cost share
D04  Retained / Annual-only / quarterly-only prospective cost
D05  Retained / Annual-only / quarterly-only spatial maps
D06  Annual prospective-cost persistence distribution
D07  Annual portfolio persistence map
D08  Africa-wide net budget change vs gross portfolio displacement
D09  Country stable-budget / unstable-geography diagnostic
D10  Cost-assumption sensitivity interval plot
D11  Annual size-normalised national investment-pressure map
D12  All-four-persistent national investment-pressure map
D13  Largest Annual -> all-four-persistent national priority-rank shifts
D14  National priority-rank shift map
D15  Annual vs all-four-persistent investment pressure
D16  Top-5 / Top-10 / Top-15 priority overlap
D17  Area pressure vs financial pressure (Annual and persistent)
D18  Area-rank -> finance-rank shifts (Annual and persistent)
D19  Country share of continental portfolio redistribution
D20  Country x quarter financial-share-change heatmap

READER-FACING PERSISTENCE LABELS
--------------------------------
Internally, q=0..4 is still used for calculation, but figures show:
    None | One | Two | Three | All four

REQUIRES
--------
visual_config.py in the same folder or importable.

Designed for direct execution in standard Python / Spyder.
No argparse.
"""
#%%
from __future__ import annotations

from pathlib import Path
import re

# Shared primary portfolio configuration, also importable when run standalone.
import sys as _sys
from pathlib import Path as _PortfolioPath
_ProjectDir = _PortfolioPath(__file__).resolve().parents[2]
if str(_ProjectDir) not in _sys.path:
    _sys.path.insert(0, str(_ProjectDir))
from src.portfolio_config import PRIMARY_PMIN, PRIMARY_PMIN_AREA_HA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import rasterio
from rasterio.enums import Resampling

try:
    from visual_config import (
        FIG_DIR_D,
        VISUAL_INTERMEDIATE_DIR,
        OUTPUTS_ROOT,
        JOINT_COMMON_DOMAIN,
        WINDOWS,
        SEASONS,
        WINDOW_LABELS,
        WINDOW_SHORT_LABELS,
        configure_matplotlib,
        ensure_visual_directories,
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

ECONOMIC_DIR = OUTPUTS_ROOT / "economic"

INTERMEDIATE_DIR = (
    VISUAL_INTERMEDIATE_DIR
    / "D_financial_allocation"
)



MAP_MAX_DIM = 1600
SHOW_FIGURES = False

PARTICIPATING_LULC = {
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

PERSISTENCE_TICK_LABELS = [
    "None",
    "One",
    "Two",
    "Three",
    "All four",
]

# -------------------------------------------------------------------------
# Existing analytical outputs.
# -------------------------------------------------------------------------

FILES = {
    "07_funnel": (
        ECONOMIC_DIR
        / "07_economic_eligibility_funnel.csv"
    ),
    "08_patch": (
        ECONOMIC_DIR
        / "08_patch_feasibility_summary.csv"
    ),
    "09_budget": (
        ECONOMIC_DIR
        / "09_portfolio_budget_summary.csv"
    ),
    "09_budget_lulc": (
        ECONOMIC_DIR
        / "09_portfolio_budget_by_lulc.csv"
    ),
    "09_displacement": (
        ECONOMIC_DIR
        / "09_portfolio_displacement_summary.csv"
    ),
    "09_persistence": (
        ECONOMIC_DIR
        / "09_annual_persistence_exposure.csv"
    ),
    "10_robustness": (
        ECONOMIC_DIR
        / "10_cost_sensitivity_primary_pmin_robustness.csv"
    ),
    "11_multiscale": (
        ECONOMIC_DIR
        / "11_multiscale_financial_summary.csv"
    ),
    "11_country": (
        ECONOMIC_DIR
        / "11_country_financial_redistribution.csv"
    ),
    "11_share": (
        ECONOMIC_DIR
        / "11_country_share_redistribution_summary.csv"
    ),
    "12_ranking": (
        ECONOMIC_DIR
        / "12_country_priority_ranking.csv"
    ),
    "12_topk": (
        ECONOMIC_DIR
        / "12_country_priority_topk_overlap.csv"
    ),
    "13_country": (
        ECONOMIC_DIR
        / "13_area_vs_finance_country_ranking.csv"
    ),
    "13_topk": (
        ECONOMIC_DIR
        / "13_area_vs_finance_topk_overlap.csv"
    ),
}

ELIGIBLE_RASTERS = {
    w: (
        ECONOMIC_DIR
        / f"08_eligible_STP_{w}_Pmin{PRIMARY_PMIN}.tif"
    )
    for w in WINDOWS
}


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def figure_done(fig):
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def validate_inputs():
    required = list(
        FILES.values()
    ) + list(
        ELIGIBLE_RASTERS.values()
    )

    missing = [
        p
        for p in required
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing Chapter-D input(s):\n"
            + "\n".join(
                f"  - {p}"
                for p in missing
            )
        )


def load_tables():
    validate_inputs()

    return {
        key: pd.read_csv(
            path
        )
        for key, path in FILES.items()
    }


def primary_pmin(
    df,
):
    if "pmin_pixels" not in df.columns:
        return df.copy()

    return df.loc[
        pd.to_numeric(
            df[
                "pmin_pixels"
            ],
            errors="coerce",
        )
        == PRIMARY_PMIN
    ].copy()


def window_order(
    series,
):
    lookup = {
        w: i
        for i, w in enumerate(
            WINDOWS
        )
    }

    return series.map(
        lookup
    )


def season_order(
    series,
):
    lookup = {
        s: i
        for i, s in enumerate(
            SEASONS
        )
    }

    return series.map(
        lookup
    )


def money_billions(
    x,
):
    return np.asarray(
        x,
        dtype=float,
    ) / 1e9


def safe_scale_bubbles(
    values,
    min_size=35,
    max_size=450,
):
    arr = np.asarray(
        values,
        dtype=float,
    )

    valid = np.isfinite(
        arr
    ) & (
        arr > 0
    )

    out = np.full(
        arr.shape,
        min_size,
        dtype=float,
    )

    if not valid.any():
        return out

    v = np.sqrt(
        arr[
            valid
        ]
    )

    vmin = v.min()
    vmax = v.max()

    if vmax == vmin:
        out[
            valid
        ] = (
            min_size
            + max_size
        ) / 2
    else:
        out[
            valid
        ] = (
            min_size
            + (
                v
                - vmin
            )
            / (
                vmax
                - vmin
            )
            * (
                max_size
                - min_size
            )
        )

    return out


# =============================================================================
# 3. COUNTRY MAP HELPERS
# =============================================================================

def normalise_code(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"[^A-Z0-9]+",
        "",
        str(
            value
        ).upper(),
    )


def find_country_join_column(
    gdf,
    country_codes,
):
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

    ordered = []

    for name in preferred:
        if name in gdf.columns:
            ordered.append(
                name
            )

    ordered.extend([
        c
        for c in gdf.columns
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

    if (
        best_col is None
        or best_overlap < 10
    ):
        raise RuntimeError(
            "Could not identify a country-code field in the Africa boundary "
            "geopackage with adequate overlap with the financial tables."
        )

    return (
        best_col,
        best_overlap,
    )


def merge_country_values(
    country_df,
):
    countries = load_country_boundaries()

    join_col, overlap = (
        find_country_join_column(
            countries,
            country_df[
                "country"
            ].astype(
                str
            ),
        )
    )

    print(
        f"  Country map join: {join_col} "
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

    values = country_df.copy()

    values[
        "_join_code"
    ] = values[
        "country"
    ].map(
        normalise_code
    )

    return countries.merge(
        values,
        on="_join_code",
        how="left",
    )


def country_choropleth(
    df,
    column,
    title,
    legend_label,
    stem,
):
    gdf = merge_country_values(
        df
    )

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    gdf.plot(
        column=column,
        ax=ax,
        legend=True,
        missing_kwds={
            "label": "No value",
        },
        legend_kwds={
            "label": legend_label,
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
        title
    )

    save_figure(
        fig,
        stem,
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 4. RASTER OVERVIEW HELPERS
# =============================================================================

def overview_shape(
    src,
):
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


def eligible_overview_shape():
    with rasterio.open(
        ELIGIBLE_RASTERS[
            "Annual"
        ]
    ) as src:
        return overview_shape(
            src
        )


def read_overview(
    path,
    shape,
):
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


def imshow_extent(
    bounds,
):
    return (
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
    )


def load_eligible_overviews():
    shape = eligible_overview_shape()

    arrays = {}

    bounds = None
    crs = None

    for w in WINDOWS:

        arr, b, c = read_overview(
            ELIGIBLE_RASTERS[
                w
            ],
            shape,
        )

        arrays[
            w
        ] = arr

        if bounds is None:
            bounds = b
            crs = c

    masks = {
        w: np.isin(
            arrays[
                w
            ],
            list(
                PARTICIPATING_LULC
            ),
        )
        for w in WINDOWS
    }

    q = np.zeros(
        shape,
        dtype=np.uint8,
    )

    for season in SEASONS:

        q += masks[
            season
        ].astype(
            np.uint8
        )

    return {
        "shape": shape,
        "arrays": arrays,
        "masks": masks,
        "q": q,
        "bounds": bounds,
        "crs": crs,
    }


def draw_financial_map(
    ax,
    data,
    visual,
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
            visual[
                "bounds"
            ]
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


# =============================================================================
# 5. D01 — ANNUAL DECISION FUNNEL
# =============================================================================

def plot_D01_funnel(
    tables,
):
    print(
        "[D01] Annual restoration-decision funnel..."
    )

    funnel = tables[
        "07_funnel"
    ].loc[
        tables[
            "07_funnel"
        ][
            "window"
        ]
        == "Annual"
    ].copy()

    funnel = funnel.sort_values(
        "stage_order"
    )

    patch = primary_pmin(
        tables[
            "08_patch"
        ]
    )

    patch = patch.loc[
        patch[
            "window"
        ]
        == "Annual"
    ]

    if patch.empty:
        raise RuntimeError(
            "No Annual Pmin1 row found in 08_patch_feasibility_summary.csv"
        )

    pmin_area = float(
        patch[
            "retained_area_ha"
        ].iloc[
            0
        ]
    )

    rows = [
        {
            "stage": str(
                row[
                    "stage"
                ]
            ),
            "area_ha": float(
                row[
                    "area_ha"
                ]
            ),
        }
        for _, row in funnel.iterrows()
    ]

    # Append Pmin1 only if not already represented.
    rows.append({
        "stage": (
            "Pmin1 pixel-eligible portfolio"
        ),
        "area_ha": pmin_area,
    })

    df = pd.DataFrame(
        rows
    )

    # Remove duplicate areas/stages caused by equivalent Script-07 endpoints.
    df = df.drop_duplicates(
        subset=[
            "stage",
            "area_ha",
        ]
    )

    df[
        "area_mha"
    ] = (
        df[
            "area_ha"
        ]
        / 1e6
    )

    budget = primary_pmin(
        tables[
            "09_budget"
        ]
    )

    annual_budget = budget.loc[
        budget[
            "window"
        ]
        == "Annual",
        "prospective_project_cost_2024_usd",
    ]

    annual_cost_b = (
        float(
            annual_budget.iloc[
                0
            ]
        )
        / 1e9
        if not annual_budget.empty
        else np.nan
    )

    fig, ax = plt.subplots(
        figsize=(10, 6.5)
    )

    y = np.arange(
        len(
            df
        )
    )

    ax.barh(
        y,
        df[
            "area_mha"
        ],
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        df[
            "stage"
        ]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Area (million ha)"
    )

    title = (
        "Annual ecological diagnosis contracts through the "
        "restoration-decision filters"
    )

    if np.isfinite(
        annual_cost_b
    ):
        title += (
            f"\nFinal Pmin1 portfolio: "
            f"US${annual_cost_b:.2f} billion prospective direct project cost"
        )

    ax.set_title(
        title
    )

    for i, value in enumerate(
        df[
            "area_mha"
        ]
    ):
        ax.text(
            value,
            i,
            f" {value:.1f}",
            va="center",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D01_Annual_restoration_decision_funnel",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 6. D02 — AREA CHANGE VS COST CHANGE
# =============================================================================

def plot_D02_area_vs_cost_change(
    tables,
):
    print(
        "[D02] Area change vs prospective-cost change..."
    )

    df = primary_pmin(
        tables[
            "09_budget"
        ]
    ).copy()

    df[
        "order"
    ] = window_order(
        df[
            "window"
        ]
    )

    df = df.sort_values(
        "order"
    )

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )

    x = np.arange(
        len(
            df
        )
    )

    width = 0.36

    ax.bar(
        x
        - width
        / 2,
        df[
            "delta_area_from_annual_pct"
        ],
        width=width,
        label="Eligible area change",
    )

    ax.bar(
        x
        + width
        / 2,
        df[
            "delta_cost_from_annual_pct"
        ],
        width=width,
        label="Prospective cost change",
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            w
        ]
        for w in df[
            "window"
        ]
    ])

    ax.set_ylabel(
        "Change from Annual (%)"
    )

    ax.set_title(
        "Observation windows alter eligible area and prospective "
        "investment requirement by different amounts"
    )

    ax.legend(
        frameon=False,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D02_area_change_vs_prospective_cost_change",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 7. D03 — ANNUAL LULC AREA SHARE VS COST SHARE
# =============================================================================

def plot_D03_lulc_area_vs_cost_share(
    tables,
):
    print(
        "[D03] Annual LULC area share vs cost share..."
    )

    df = primary_pmin(
        tables[
            "09_budget_lulc"
        ]
    )

    df = df.loc[
        df[
            "window"
        ]
        == "Annual"
    ].copy()

    df = df.sort_values(
        "lulc_code"
    )

    x = np.arange(
        len(
            df
        )
    )

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        x
        - width
        / 2,
        df[
            "pct_of_window_portfolio_area"
        ],
        width=width,
        label="Area share",
    )

    ax.bar(
        x
        + width
        / 2,
        df[
            "pct_of_window_portfolio_cost"
        ],
        width=width,
        label="Cost share",
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        df[
            "lulc_label"
        ]
    )

    ax.set_ylabel(
        "Share of Annual portfolio (%)"
    )

    ax.set_title(
        "Land-system cost intensity separates hectares from dollars"
    )

    ax.legend(
        frameon=False,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D03_Annual_LULC_area_share_vs_cost_share",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 8. D04 — R / L / G PROSPECTIVE COST
# =============================================================================

def plot_D04_RLG_cost(
    tables,
):
    print(
        "[D04] Retained / Annual-only / quarterly-only cost..."
    )

    df = primary_pmin(
        tables[
            "09_displacement"
        ]
    ).copy()

    df[
        "order"
    ] = season_order(
        df[
            "season"
        ]
    )

    df = df.sort_values(
        "order"
    )

    x = np.arange(
        len(
            df
        )
    )

    R = money_billions(
        df[
            "retained_cost_usd_R"
        ]
    )

    L = money_billions(
        df[
            "annual_only_cost_usd_L"
        ]
    )

    G = money_billions(
        df[
            "seasonal_only_cost_usd_G"
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 6.5)
    )

    ax.bar(
        x,
        R,
        label="Retained in both",
    )

    ax.bar(
        x,
        L,
        bottom=R,
        label="Annual-only",
    )

    ax.bar(
        x,
        G,
        bottom=R
        + L,
        label="Quarter-only",
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in df[
            "season"
        ]
    ])

    ax.set_ylabel(
        "Prospective direct project cost (US$ billion)"
    )

    ax.set_title(
        "Gross portfolio turnover is much larger than net budget change"
    )

    ax.legend(
        frameon=False,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D04_retained_Annual_only_quarter_only_cost",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 9. D05 — R / L / G SPATIAL MAPS
# =============================================================================

def plot_D05_RLG_maps(
    visual,
):
    print(
        "[D05] Retained / Annual-only / quarter-only maps..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "masks"
    ][
        "Annual"
    ]

    for season in SEASONS:

        quarter = visual[
            "masks"
        ][
            season
        ]

        retained = (
            annual
            & quarter
        )

        annual_only = (
            annual
            & ~quarter
        )

        quarter_only = (
            quarter
            & ~annual
        )

        data = np.full(
            visual[
                "shape"
            ],
            np.nan,
            dtype=np.float32,
        )

        data[
            retained
        ] = 1

        data[
            annual_only
        ] = 2

        data[
            quarter_only
        ] = 3

        fig, ax = plt.subplots(
            figsize=(9, 10)
        )

        draw_financial_map(
            ax=ax,
            data=data,
            visual=visual,
            countries=countries,
            title=(
                f"Annual vs {WINDOW_LABELS[season]} "
                "restoration-investment geography"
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
                "Retained",
                "Annual-only",
                "Quarter-only",
            ],
        )

        save_figure(
            fig,
            (
                "D05_RLG_spatial_displacement_"
                f"{season}"
            ),
            FIG_DIR_D,
        )

        figure_done(
            fig
        )


# =============================================================================
# 10. D06 — FINANCIAL PERSISTENCE DISTRIBUTION
# =============================================================================

def plot_D06_financial_persistence(
    tables,
):
    print(
        "[D06] Financial persistence distribution..."
    )

    df = primary_pmin(
        tables[
            "09_persistence"
        ]
    ).copy()

    df[
        "seasonal_reproduction_count_q"
    ] = pd.to_numeric(
        df[
            "seasonal_reproduction_count_q"
        ]
    ).astype(int)

    df = df.sort_values(
        "seasonal_reproduction_count_q"
    )

    x = np.arange(
        5
    )

    y = df[
        "pct_of_annual_portfolio_cost"
    ].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8.5, 6)
    )

    ax.bar(
        x,
        y,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        PERSISTENCE_TICK_LABELS
    )

    ax.set_xlabel(
        "Quarterly windows reproducing the Annual investment location"
    )

    ax.set_ylabel(
        "Share of Annual prospective cost (%)"
    )

    ax.set_title(
        "Annual prospective finance is distributed across "
        "weakly and strongly reproduced locations"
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
        "D06_financial_persistence_None_to_All_four",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 11. D07 — FINANCIAL PERSISTENCE MAP
# =============================================================================

def plot_D07_financial_persistence_map(
    visual,
):
    print(
        "[D07] Financial persistence map..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "masks"
    ][
        "Annual"
    ]

    data = visual[
        "q"
    ].astype(
        np.float32
    )

    data[
        ~annual
    ] = np.nan

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_financial_map(
        ax=ax,
        data=data,
        visual=visual,
        countries=countries,
        title=(
            "Annual investment locations reproduced across quarterly windows"
        ),
        vmin=0,
        vmax=4,
        colorbar=True,
        colorbar_label=(
            "Quarterly windows reproducing the Annual investment location"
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
        "D07_financial_persistence_map_None_to_All_four",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 12. D08 — AFRICA NET CHANGE VS GROSS DISPLACEMENT
# =============================================================================

def plot_D08_africa_net_vs_displacement(
    tables,
):
    print(
        "[D08] Africa net budget change vs gross displacement..."
    )

    df = primary_pmin(
        tables[
            "09_displacement"
        ]
    ).copy()

    fig, ax = plt.subplots(
        figsize=(8.5, 7)
    )

    ax.scatter(
        df[
            "net_budget_change_pct_annual"
        ],
        df[
            "gross_displacement_pct_annual_budget"
        ],
        s=90,
    )

    ax.axvline(
        0,
        linewidth=0.8,
    )

    # Reader-facing labels: use full quarter names rather than
    # internal abbreviations (JFM, AMJ, JAS, OND).
    quarter_labels = {
        "JFM": "Jan–Mar",
        "AMJ": "Apr–Jun",
        "JAS": "Jul–Sep",
        "OND": "Oct–Dec",
    }

    for _, row in df.iterrows():

        short_label = WINDOW_SHORT_LABELS[
            row[
                "season"
            ]
        ]

        ax.annotate(
            quarter_labels.get(
                short_label,
                WINDOW_LABELS[
                    row[
                        "season"
                    ]
                ],
            ),
            (
                row[
                    "net_budget_change_pct_annual"
                ],
                row[
                    "gross_displacement_pct_annual_budget"
                ],
            ),
            xytext=(
                6,
                6,
            ),
            textcoords="offset points",
            fontsize=9.5,
        )

    ax.set_xlabel(
        "Net prospective-budget change from Annual (%)"
    )

    ax.set_ylabel(
        "Gross cost-weighted portfolio displacement (% of Annual budget)"
    )

    ax.set_title(
        "Stable aggregate budgets can conceal unstable investment geography"
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D08_Africa_net_budget_change_vs_gross_displacement",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 13. D09 — COUNTRY STABLE-BUDGET / UNSTABLE-GEOGRAPHY
# =============================================================================

def plot_D09_country_stable_budget_unstable_geography(
    tables,
):
    print(
        "[D09] Country stable-budget / unstable-geography diagnostic..."
    )

    df = tables[
        "11_country"
    ].copy()

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    for season in SEASONS:

        sub = df.loc[
            df[
                "season"
            ]
            == season
        ]

        ax.scatter(
            sub[
                "net_budget_change_pct_annual"
            ],
            sub[
                "gross_displacement_pct_annual_budget"
            ],
            s=safe_scale_bubbles(
                sub[
                    "annual_budget_usd"
                ],
                min_size=20,
                max_size=240,
            ),
            alpha=0.65,
            label=WINDOW_LABELS[
                season
            ],
        )

    # Primary diagnostic boundaries.
    ax.axvline(
        -10,
        linestyle="--",
        linewidth=0.9,
    )

    ax.axvline(
        10,
        linestyle="--",
        linewidth=0.9,
    )

    ax.axhline(
        50,
        linestyle="--",
        linewidth=0.9,
    )

    flagged = df.loc[
        df[
            "stable_budget_unstable_geography_primary"
        ].astype(
            bool
        )
    ]

    # Label a small set with largest gross displacement among flagged cases.
    label_rows = flagged.nlargest(
        min(
            12,
            len(
                flagged
            ),
        ),
        "gross_displacement_pct_annual_budget",
    )

    for _, row in label_rows.iterrows():

        ax.annotate(
            f"{row['country']} {WINDOW_SHORT_LABELS[row['season']]}",
            (
                row[
                    "net_budget_change_pct_annual"
                ],
                row[
                    "gross_displacement_pct_annual_budget"
                ],
            ),
            xytext=(
                4,
                4,
            ),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(
        "National net prospective-budget change from Annual (%)"
    )

    ax.set_ylabel(
        "Within-country gross displacement (% of Annual budget)"
    )

    ax.set_title(
        "Some national budgets remain similar while investment geography turns over"
    )

    ax.legend(
        frameon=False,
        title="Quarter",
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D09_country_stable_budget_unstable_geography",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 14. D10 — COST-ASSUMPTION SENSITIVITY
# =============================================================================

def plot_D10_cost_sensitivity(
    tables,
):
    print(
        "[D10] Cost-assumption sensitivity..."
    )

    df = tables[
        "10_robustness"
    ].copy()

    df = df.loc[
        (
            pd.to_numeric(
                df[
                    "pmin_pixels"
                ],
                errors="coerce",
            )
            == PRIMARY_PMIN
        )
        & (
            df[
                "scenario_group"
            ]
            == "All scenarios"
        )
    ].copy()

    df[
        "order"
    ] = season_order(
        df[
            "season"
        ]
    )

    df = df.sort_values(
        "order"
    )

    x = np.arange(
        len(
            df
        )
    )

    low = df[
        "min_gross_displacement_pct_annual_budget"
    ].to_numpy()

    high = df[
        "max_gross_displacement_pct_annual_budget"
    ].to_numpy()

    mid = (
        low
        + high
    ) / 2

    fig, ax = plt.subplots(
        figsize=(8.5, 6)
    )

    ax.errorbar(
        x,
        mid,
        yerr=np.vstack([
            mid
            - low,
            high
            - mid,
        ]),
        fmt="o",
        capsize=5,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in df[
            "season"
        ]
    ])

    ax.set_ylabel(
        "Gross displacement (% of Annual prospective budget)"
    )

    ax.set_title(
        "Large financial displacement persists across alternative cost assumptions"
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D10_cost_assumption_sensitivity_gross_displacement_range",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 15. D11 / D12 — NATIONAL INVESTMENT-PRESSURE MAPS
# =============================================================================

def plot_D11_D12_priority_maps(
    tables,
):
    print(
        "[D11–D12] National investment-pressure maps..."
    )

    ranking = tables[
        "12_ranking"
    ].copy()

    country_choropleth(
        df=ranking,
        column=(
            "annual_investment_pressure_usd_per_veg_ha"
        ),
        title=(
            "Annual prospective restoration-investment pressure"
        ),
        legend_label=(
            "Prospective cost per national vegetated hectare "
            "(2024 US$/ha)"
        ),
        stem=(
            "D11_Annual_national_investment_pressure_map"
        ),
    )

    country_choropleth(
        df=ranking,
        column=(
            "persistent_investment_pressure_usd_per_veg_ha"
        ),
        title=(
            "Investment pressure after requiring reproduction "
            "in all four quarterly windows"
        ),
        legend_label=(
            "All-four-persistent prospective cost per national "
            "vegetated hectare (2024 US$/ha)"
        ),
        stem=(
            "D12_All_four_persistent_national_investment_pressure_map"
        ),
    )


# =============================================================================
# 16. D13 — LARGEST NATIONAL PRIORITY-RANK SHIFTS
# =============================================================================

def plot_D13_priority_rank_shifts(
    tables,
):
    print(
        "[D13] Largest Annual -> all-four-persistent rank shifts..."
    )

    df = tables[
        "12_ranking"
    ].copy()

    df[
        "abs_shift"
    ] = pd.to_numeric(
        df[
            "priority_rank_shift"
        ],
        errors="coerce",
    ).abs()

    df = df.nlargest(
        min(
            18,
            len(
                df
            ),
        ),
        "abs_shift",
    ).sort_values(
        "annual_priority_rank"
    )

    y = np.arange(
        len(
            df
        )
    )

    fig, ax = plt.subplots(
        figsize=(11.5, 8)
    )

    for i, (_, row) in enumerate(
        df.iterrows()
    ):

        a = float(
            row[
                "annual_priority_rank"
            ]
        )

        p = float(
            row[
                "persistent_priority_rank"
            ]
        )

        # Arrow runs from the Annual rank to the all-four-quarter rank.
        # Because rank 1 is displayed on the right, a rightward arrow means
        # higher relative investment priority after the robustness screen.
        ax.annotate(
            "",
            xy=(p, i),
            xytext=(a, i),
            arrowprops=dict(
                arrowstyle="-|>",
                linewidth=1.25,
                shrinkA=5,
                shrinkB=5,
            ),
            zorder=1,
        )

        # Distinct endpoint symbols make the before/after ranks explicit.
        ax.scatter(
            a,
            i,
            s=52,
            marker="o",
            zorder=3,
        )

        ax.scatter(
            p,
            i,
            s=52,
            marker="D",
            zorder=3,
        )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        df[
            "country"
        ]
    )

    ax.invert_xaxis()

    ax.set_xlabel(
        "National investment-priority rank (1 = highest)"
    )

    ax.set_title(
        "Largest national priority shifts after requiring "
        "reproduction in all four quarters"
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7,
            label="Annual rank",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="None",
            markersize=7,
            label="All-four-quarter rank",
        ),
        Line2D(
            [0, 1],
            [0, 0],
            linestyle="-",
            linewidth=1.25,
            marker=">",
            markevery=[1],
            markersize=7,
            label="Toward rank 1 = higher priority",
        ),
        Line2D(
            [0, 1],
            [0, 0],
            linestyle="-",
            linewidth=1.25,
            marker="<",
            markevery=[0],
            markersize=7,
            label="Away from rank 1 = lower priority",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        title="Shift direction",
        borderaxespad=0.0,
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D13_largest_Annual_to_All_four_priority_rank_shifts",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 17. D14 — PRIORITY-RANK SHIFT MAP
# =============================================================================

def plot_D14_priority_shift_map(
    tables,
):
    print(
        "[D14] Priority-rank shift map..."
    )

    ranking = tables[
        "12_ranking"
    ].copy()

    country_choropleth(
        df=ranking,
        column=(
            "priority_rank_shift"
        ),
        title=(
            "Change in national investment-priority rank after "
            "all-four-quarter robustness screening"
        ),
        legend_label=(
            "Rank shift\n(positive = moves up after robustness screen)"
        ),
        stem=(
            "D14_national_priority_rank_shift_map"
        ),
    )


# =============================================================================
# 18. D15 — ANNUAL VS PERSISTENT INVESTMENT PRESSURE
# =============================================================================

def plot_D15_annual_vs_persistent_pressure(
    tables,
):
    print(
        "[D15] Annual vs all-four-persistent investment pressure..."
    )

    df = tables[
        "12_ranking"
    ].copy()

    x = df[
        "annual_investment_pressure_usd_per_veg_ha"
    ].to_numpy(
        dtype=float
    )

    y = df[
        "persistent_investment_pressure_usd_per_veg_ha"
    ].to_numpy(
        dtype=float
    )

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
                x,
                y,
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

    movers = df.nlargest(
        10,
        "absolute_priority_rank_shift",
    )

    for _, row in movers.iterrows():

        ax.annotate(
            str(
                row[
                    "country"
                ]
            ),
            (
                row[
                    "annual_investment_pressure_usd_per_veg_ha"
                ],
                row[
                    "persistent_investment_pressure_usd_per_veg_ha"
                ],
            ),
            xytext=(
                4,
                4,
            ),
            textcoords="offset points",
            fontsize=8.5,
        )

    ax.set_xlabel(
        "Annual investment pressure (2024 US$/national vegetated ha)"
    )

    ax.set_ylabel(
        "All-four-persistent investment pressure "
        "(2024 US$/national vegetated ha)"
    )

    ax.set_title(
        "Temporal robustness screening changes the intensity "
        "and ordering of national investment pressure"
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D15_Annual_vs_All_four_persistent_investment_pressure",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 19. D16 — TOP-K PRIORITY OVERLAP
# =============================================================================

def plot_D16_topk_overlap(
    tables,
):
    print(
        "[D16] Top-k priority overlap..."
    )

    df = tables[
        "12_topk"
    ].copy()

    df = df.sort_values(
        "top_k"
    )

    fig, ax = plt.subplots(
        figsize=(7.5, 5.8)
    )

    x = np.arange(
        len(
            df
        )
    )

    ax.bar(
        x,
        df[
            "overlap_pct_of_top_k"
        ],
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        f"Top {int(k)}"
        for k in df[
            "top_k"
        ]
    ])

    ax.set_ylabel(
        "Annual vs all-four-persistent overlap (%)"
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.set_title(
        "Temporal robustness affects the highest-priority countries "
        "more strongly than the broader candidate set"
    )

    for i, value in enumerate(
        df[
            "overlap_pct_of_top_k"
        ]
    ):

        ax.text(
            i,
            value,
            f"{value:.0f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "D16_TopK_Annual_vs_All_four_priority_overlap",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 20. D17 — AREA PRESSURE VS FINANCIAL PRESSURE
# =============================================================================

def plot_D17_area_vs_finance(
    tables,
):
    print(
        "[D17] Area pressure vs financial pressure..."
    )

    df = tables[
        "13_country"
    ].copy()

    configs = [
        (
            "Annual",
            "annual_eligible_share_of_vegetated_pct",
            "annual_investment_pressure_usd_per_veg_ha",
            "annual_abs_area_to_finance_rank_shift",
            "D17_Annual_area_pressure_vs_financial_pressure",
        ),
        (
            "All-four persistent",
            "persistent_eligible_share_of_vegetated_pct",
            "persistent_investment_pressure_usd_per_veg_ha",
            "persistent_abs_area_to_finance_rank_shift",
            "D17_All_four_area_pressure_vs_financial_pressure",
        ),
    ]

    for (
        label,
        xcol,
        ycol,
        shiftcol,
        stem,
    ) in configs:

        fig, ax = plt.subplots(
            figsize=(8, 7)
        )

        ax.scatter(
            df[
                xcol
            ],
            df[
                ycol
            ],
            s=55,
        )

        movers = df.nlargest(
            min(
                10,
                len(
                    df
                ),
            ),
            shiftcol,
        )

        for _, row in movers.iterrows():

            ax.annotate(
                str(
                    row[
                        "country"
                    ]
                ),
                (
                    row[
                        xcol
                    ],
                    row[
                        ycol
                    ],
                ),
                xytext=(
                    4,
                    4,
                ),
                textcoords="offset points",
                fontsize=8.5,
            )

        ax.set_xlabel(
            f"{label} eligible area "
            "(% of national vegetated domain)"
        )

        ax.set_ylabel(
            f"{label} prospective financial pressure "
            "(2024 US$/national vegetated ha)"
        )

        ax.set_title(
            f"{label}: financial pressure largely tracks extent "
            "but is modified by intervention cost intensity"
        )

        despine_chart(
            ax
        )

        save_figure(
            fig,
            stem,
            FIG_DIR_D,
        )

        figure_done(
            fig
        )


# =============================================================================
# 21. D18 — AREA-RANK -> FINANCE-RANK SHIFTS
# =============================================================================

def plot_D18_area_to_finance_rank_shift(
    tables,
):
    print(
        "[D18] Area-rank -> finance-rank shifts..."
    )

    df = tables[
        "13_country"
    ].copy()

    configs = [
        (
            "Annual",
            "annual_area_priority_rank",
            "annual_finance_priority_rank_closure",
            "annual_abs_area_to_finance_rank_shift",
            "D18_Annual_area_rank_to_finance_rank_shift",
        ),
        (
            "All-four persistent",
            "persistent_area_priority_rank",
            "persistent_finance_priority_rank_closure",
            "persistent_abs_area_to_finance_rank_shift",
            "D18_All_four_area_rank_to_finance_rank_shift",
        ),
    ]

    for (
        label,
        area_rank,
        finance_rank,
        abs_shift,
        stem,
    ) in configs:

        sub = df.nlargest(
            min(
                15,
                len(
                    df
                ),
            ),
            abs_shift,
        ).copy()

        sub = sub.sort_values(
            area_rank
        )

        y = np.arange(
            len(
                sub
            )
        )

        fig, ax = plt.subplots(
            figsize=(9, 7.5)
        )

        for i, (_, row) in enumerate(
            sub.iterrows()
        ):

            a = float(
                row[
                    area_rank
                ]
            )

            f = float(
                row[
                    finance_rank
                ]
            )

            ax.plot(
                [
                    a,
                    f,
                ],
                [
                    i,
                    i,
                ],
                linewidth=1.2,
            )

            ax.scatter(
                [
                    a,
                    f,
                ],
                [
                    i,
                    i,
                ],
                s=42,
            )

        ax.set_yticks(
            y
        )

        ax.set_yticklabels(
            sub[
                "country"
            ]
        )

        ax.invert_xaxis()

        ax.set_xlabel(
            "Priority rank (1 = highest)"
        )

        ax.set_title(
            f"{label}: largest shifts from area-based "
            "to finance-based national priority"
        )

        despine_chart(
            ax
        )

        save_figure(
            fig,
            stem,
            FIG_DIR_D,
        )

        figure_done(
            fig
        )


# =============================================================================
# 22. D19 — COUNTRY SHARE REDISTRIBUTION
# =============================================================================

def plot_D19_country_share_redistribution(
    tables,
):
    print(
        "[D19] Country allocation-share redistribution..."
    )

    df = tables[
        "11_country"
    ].copy()

    for season in SEASONS:

        sub = df.loc[
            df[
                "season"
            ]
            == season
        ].copy()

        sub[
            "abs_change"
        ] = sub[
            "country_budget_share_change_pp"
        ].abs()

        sub = sub.nlargest(
            min(
                18,
                len(
                    sub
                ),
            ),
            "abs_change",
        ).sort_values(
            "country_budget_share_change_pp"
        )

        y = np.arange(
            len(
                sub
            )
        )

        fig, ax = plt.subplots(
            figsize=(9, 7.5)
        )

        ax.barh(
            y,
            sub[
                "country_budget_share_change_pp"
            ],
        )

        ax.axvline(
            0,
            linewidth=0.8,
        )

        ax.set_yticks(
            y
        )

        ax.set_yticklabels(
            sub[
                "country"
            ]
        )

        ax.set_xlabel(
            "Change in share of continental prospective portfolio "
            "(percentage points)"
        )

        ax.set_title(
            f"{WINDOW_LABELS[season]}: largest country-share "
            "redistributions after normalising continental budget size"
        )

        despine_chart(
            ax
        )

        save_figure(
            fig,
            (
                "D19_country_portfolio_share_redistribution_"
                f"{season}"
            ),
            FIG_DIR_D,
        )

        figure_done(
            fig
        )


# =============================================================================
# 23. D20 — COUNTRY x QUARTER SHARE-CHANGE HEATMAP
# =============================================================================

def plot_D20_country_share_heatmap(
    tables,
):
    print(
        "[D20] Country x quarter financial-share-change heatmap..."
    )

    df = tables[
        "11_country"
    ].copy()

    ordering = (
        df.groupby(
            "country",
            as_index=False,
        )[
            "country_budget_share_change_pp"
        ]
        .agg(
            lambda x: np.nanmean(
                np.abs(
                    x
                )
            )
        )
        .sort_values(
            "country_budget_share_change_pp",
            ascending=False,
        )
    )

    countries = ordering[
        "country"
    ].tolist()

    matrix = np.full(
        (
            len(
                countries
            ),
            len(
                SEASONS
            ),
        ),
        np.nan,
        dtype=float,
    )

    for i, country in enumerate(
        countries
    ):

        for j, season in enumerate(
            SEASONS
        ):

            row = df.loc[
                (
                    df[
                        "country"
                    ]
                    == country
                )
                & (
                    df[
                        "season"
                    ]
                    == season
                ),
                "country_budget_share_change_pp",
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

    max_abs = float(
        np.nanmax(
            np.abs(
                matrix
            )
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 13)
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        vmin=-max_abs,
        vmax=max_abs,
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
                countries
            )
        )
    )

    ax.set_yticklabels(
        countries
    )

    ax.set_xlabel(
        "Quarterly temporal representation"
    )

    ax.set_ylabel(
        "Country"
    )

    ax.set_title(
        "Observation windows redistribute countries' shares "
        "of the continental prospective portfolio"
    )

    cb = fig.colorbar(
        image,
        ax=ax,
        fraction=0.03,
        pad=0.02,
    )

    cb.set_label(
        "Change from Annual country portfolio share (percentage points)"
    )

    save_figure(
        fig,
        "D20_country_quarter_financial_share_change_heatmap",
        FIG_DIR_D,
    )

    figure_done(
        fig
    )


# =============================================================================
# 24. MANIFEST + CONSOLE SUMMARY
# =============================================================================

def write_manifest():
    rows = [
        ("D01", "Annual restoration-decision funnel", "horizontal bars"),
        ("D02", "Area change vs cost change", "grouped bars"),
        ("D03", "Annual LULC area share vs cost share", "grouped bars"),
        ("D04", "Retained / Annual-only / quarter-only cost", "stacked bars"),
        ("D05", "Retained / Annual-only / quarter-only geography", "map series"),
        ("D06", "Annual financial persistence distribution", "bar"),
        ("D07", "Annual financial persistence geography", "map"),
        ("D08", "Africa net change vs gross displacement", "scatter"),
        ("D09", "Country stable-budget / unstable-geography", "bubble scatter"),
        ("D10", "Cost-assumption sensitivity", "interval"),
        ("D11", "Annual national investment pressure", "choropleth"),
        ("D12", "All-four-persistent national investment pressure", "choropleth"),
        ("D13", "Largest national priority-rank shifts", "dumbbell"),
        ("D14", "National priority-rank shift", "choropleth"),
        ("D15", "Annual vs all-four-persistent investment pressure", "scatter"),
        ("D16", "Top-k national priority overlap", "bar"),
        ("D17", "Area pressure vs finance pressure", "scatter family"),
        ("D18", "Area-rank to finance-rank shifts", "dumbbell family"),
        ("D19", "Country share redistribution", "diverging bar family"),
        ("D20", "Country x quarter portfolio-share change", "heatmap"),
    ]

    df = pd.DataFrame(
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
        / "D00_visual_manifest.csv"
    )

    df.to_csv(
        path,
        index=False,
    )

    return path


def print_key_results(
    tables,
):
    budget = primary_pmin(
        tables[
            "09_budget"
        ]
    )

    displacement = primary_pmin(
        tables[
            "09_displacement"
        ]
    )

    persistence = primary_pmin(
        tables[
            "09_persistence"
        ]
    )

    annual = budget.loc[
        budget[
            "window"
        ]
        == "Annual"
    ].iloc[
        0
    ]

    print()
    print("=" * 112)
    print("CHAPTER D — KEY FINANCIAL-ALLOCATION RESULTS")
    print("=" * 112)

    print(
        f"Annual primary portfolio: "
        f"{annual['eligible_area_ha'] / 1e6:.3f} Mha | "
        f"US${annual['prospective_project_cost_2024_usd'] / 1e9:.3f} billion"
    )

    print()
    print("Annual-vs-quarter portfolio change:")

    print(
        displacement[
            [
                "season",
                "net_budget_change_pct_annual",
                "gross_displacement_pct_annual_budget",
                "cost_weighted_annual_portfolio_retention_pct",
                "financial_compensation_ratio",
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
    print("Annual prospective-cost persistence:")

    persistence = persistence.sort_values(
        "seasonal_reproduction_count_q"
    )

    temp = persistence[
        [
            "seasonal_reproduction_count_q",
            "pct_of_annual_portfolio_cost",
        ]
    ].copy()

    temp[
        "persistence_label"
    ] = temp[
        "seasonal_reproduction_count_q"
    ].astype(
        int
    ).map(
        dict(
            enumerate(
                PERSISTENCE_TICK_LABELS
            )
        )
    )

    print(
        temp[
            [
                "persistence_label",
                "pct_of_annual_portfolio_cost",
            ]
        ]
        .round(
            3
        )
        .to_string(
            index=False
        )
    )

    multiscale = tables[
        "11_multiscale"
    ]

    print()
    print("Between-country redistribution:")

    print(
        multiscale[
            [
                "season",
                "between_country_budget_share_TV_pct",
                "africa_gross_within_country_displacement_pct_annual_budget",
                "n_primary_stable_budget_unstable_geography",
            ]
        ]
        .round(
            3
        )
        .to_string(
            index=False
        )
    )

    print("=" * 112)


# =============================================================================
# 25. MAIN
# =============================================================================

def main():
    configure_matplotlib()
    ensure_visual_directories()
    validate_inputs()

    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 112)
    print("15D — FINANCIAL-ALLOCATION EXPLORATORY VISUAL ATLAS")
    print("=" * 112)
    print(
        "Primary portfolio : Pmin1 = 6.25 ha pixel-eligibility (no minimum patch)"
    )
    print(
        "Costs             : fixed LULC-specific 2024 USD direct project-cost scenario"
    )
    print(
        "Persistence       : reader labels None / One / Two / Three / All four"
    )
    print(
        "Interpretation    : prospective allocation exposure, not realised spending"
    )
    print(
        f"Figures           : {FIG_DIR_D}"
    )
    print("=" * 112)

    tables = load_tables()

    # Read primary Pmin1 rasters once at overview resolution.
    visual = load_eligible_overviews()

    plot_D01_funnel(
        tables
    )

    plot_D02_area_vs_cost_change(
        tables
    )

    plot_D03_lulc_area_vs_cost_share(
        tables
    )

    plot_D04_RLG_cost(
        tables
    )

    plot_D05_RLG_maps(
        visual
    )

    plot_D06_financial_persistence(
        tables
    )

    plot_D07_financial_persistence_map(
        visual
    )

    plot_D08_africa_net_vs_displacement(
        tables
    )

    plot_D09_country_stable_budget_unstable_geography(
        tables
    )

    plot_D10_cost_sensitivity(
        tables
    )

    plot_D11_D12_priority_maps(
        tables
    )

    plot_D13_priority_rank_shifts(
        tables
    )

    plot_D14_priority_shift_map(
        tables
    )

    plot_D15_annual_vs_persistent_pressure(
        tables
    )

    plot_D16_topk_overlap(
        tables
    )

    plot_D17_area_vs_finance(
        tables
    )

    plot_D18_area_to_finance_rank_shift(
        tables
    )

    plot_D19_country_share_redistribution(
        tables
    )

    plot_D20_country_share_heatmap(
        tables
    )

    manifest = write_manifest()

    print_key_results(
        tables
    )

    print()
    print("=" * 112)
    print("15D COMPLETE")
    print("=" * 112)
    print(
        f"Figures  : {FIG_DIR_D}"
    )
    print(
        f"Manifest : {manifest}"
    )
    print(
        "STATUS   : PASS"
    )
    print()
    print(
        "After reviewing A-D, the next step is figure triage: "
        "Main text / Supplementary / working-draft only."
    )


if __name__ == "__main__":
    main()
# %%
