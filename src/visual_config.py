#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visual_config.py

Shared visual configuration and lightweight plotting helpers for the
Seasonal Robustness exploratory figure atlas.

PURPOSE
-------
This file contains ONLY visual infrastructure:
    - project/output paths
    - common labels and ordering
    - figure export settings
    - shared map extent/projection settings
    - lightweight plotting helpers

It deliberately contains NO ecological or financial calculations.

The exploratory workflow is:
    15A ecological sensitivity
    15B restoration monitoring
    15C degradation-to-decision
    15D financial allocation

Later, selected figures can be extracted into independent publication scripts.

Designed for standard Python / Spyder execution.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import geopandas as gpd


# =============================================================================
# 1. PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(
    workspace_path('')
)

INPUT_ROOT = PROJECT_ROOT / "Produc_metrics"

ANALYSIS_ROOT = PROJECT_ROOT / "analysis"

OUTPUTS_ROOT = ANALYSIS_ROOT / "outputs"

EXPLORATORY_FIG_ROOT = OUTPUTS_ROOT / "figures_exploratory"

FIG_DIR_A = EXPLORATORY_FIG_ROOT / "A_ecological_sensitivity"
FIG_DIR_B = EXPLORATORY_FIG_ROOT / "B_restoration_monitoring"
FIG_DIR_C = EXPLORATORY_FIG_ROOT / "C_degradation_decision"
FIG_DIR_D = EXPLORATORY_FIG_ROOT / "D_financial_allocation"

VISUAL_INTERMEDIATE_DIR = (
    EXPLORATORY_FIG_ROOT / "intermediates"
)

COMMON_DOMAIN_DIR = OUTPUTS_ROOT / "common_domains"

JOINT_COMMON_DOMAIN = (
    COMMON_DOMAIN_DIR
    / "01_common_domain_joint_EA250m.tif"
)

COUNTRY_GPKG_CANDIDATES = [
    INPUT_ROOT / "Africa_49States_Undisputed.gpkg",
    INPUT_ROOT / "MajorLULC" / "Africa_49States_Undisputed.gpkg",
]

COUNTRY_ID_RASTER = (
    INPUT_ROOT
    / "MajorLULC"
    / "Country_ID_EA250m.tif"
)

ECOREGION_ID_RASTER = (
    INPUT_ROOT
    / "MajorLULC"
    / "Ecoregion_ID_EA250m.tif"
)

LULC_2022_RASTER = (
    INPUT_ROOT
    / "MajorLULC"
    / "LULC_major_reporting_2022_EA250m.tif"
)


# =============================================================================
# 2. COMMON ANALYSIS CONSTANTS
# =============================================================================

CRS_EA = "EPSG:6933"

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

WINDOW_LABELS = {
    "Annual": "Annual",
    "Jan_Mar": "Jan–Mar",
    "Apr_Jun": "Apr–Jun",
    "Jul_Sep": "Jul–Sep",
    "Oct_Dec": "Oct–Dec",
}

WINDOW_SHORT_LABELS = {
    "Annual": "Annual",
    "Jan_Mar": "JFM",
    "Apr_Jun": "AMJ",
    "Jul_Sep": "JAS",
    "Oct_Dec": "OND",
}


# =============================================================================
# 3. CLASS LABELS
# =============================================================================

STATE_LABELS = {
    1: "Persistent Poor",
    2: "Majority Poor",
    3: "Persistent Fair",
    4: "Majority Fair",
    5: "Persistent Good",
    6: "Majority Good",
    7: "Mixed",
}

TREND_LABELS = {
    1: "Supported decline",
    2: "No supported trend",
    3: "Supported improvement",
}

PERFORMANCE_LABELS = {
    1: "Strong loss",
    2: "Moderate loss",
    3: "Stable",
    4: "Moderate gain",
    5: "Strong gain",
}

LULC_LABELS = {
    1: "Cropland",
    2: "Cropland mosaic",
    3: "Natural/cropland mosaic",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
    7: "Sparse/bare",
    8: "Wetland/flooded vegetation",
    9: "Urban",
    10: "Water/snow/ice",
    11: "Natural vegetation mosaic",
}

PERSISTENCE_LABELS = {
    0: "0 quarters",
    1: "1 quarter",
    2: "2 quarters",
    3: "3 quarters",
    4: "4 quarters",
}


# =============================================================================
# 4. FIGURE SETTINGS
# =============================================================================

# Exploratory figures are intentionally high enough quality for review,
# but not yet treated as final journal-production figures.
FIG_DPI_PNG = 300
FIG_DPI_PDF = 300

DEFAULT_FIGSIZE = (10, 7)

DEFAULT_FONT_SIZE = 11
TITLE_FONT_SIZE = 13
PANEL_LABEL_SIZE = 13

SAVE_PNG = True
SAVE_PDF = False

TRANSPARENT_BACKGROUND = False

# For expensive visual intermediates. Each exploratory script may use this.
FORCE_REBUILD = False


# =============================================================================
# 5. DIRECTORY HELPERS
# =============================================================================

def ensure_visual_directories() -> None:
    """Create the shared exploratory visual-output folders."""
    for folder in [
        EXPLORATORY_FIG_ROOT,
        FIG_DIR_A,
        FIG_DIR_B,
        FIG_DIR_C,
        FIG_DIR_D,
        VISUAL_INTERMEDIATE_DIR,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )


def chapter_output_dirs(chapter_dir: Path) -> tuple[Path, Path]:
    """
    Return PNG and PDF subdirectories for an exploratory chapter.
    """
    png_dir = chapter_dir / "png"
    pdf_dir = chapter_dir / "pdf"

    png_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return png_dir, pdf_dir


# =============================================================================
# 6. SOURCE-PATH HELPERS
# =============================================================================

def state_raster(window: str) -> Path:
    """Exact validated production State raster."""
    return (PROJECT_ROOT / "Codes" / "Africa" / "STATE_3year_Consensus" / window /
            f"State3yr_Recent_2020_2022_ecological_parametric_{window}_EA250m.tif")


def trend_raster(window: str) -> Path:
    """Exact validated production 3-class Trend raster."""
    return (
        INPUT_ROOT
        / "TREND"
        / window
        / (
            "TrendNDVI_Trend_2001_2022_"
            f"TrendDirection3Class_PMKNW_{window}_EA250m.tif"
        )
    )


def performance_raster(window: str) -> Path:
    """Exact validated production 5-bin Performance raster."""
    return (
        INPUT_ROOT
        / "PEFORM"
        / window
        / (
            "PerfNDVI_Performance_2022_vs_Baseline_"
            f"Performance_class_5bin_{window}_EA250m.tif"
        )
    )


def resolve_country_gpkg() -> Path:
    """
    Resolve the Africa country-boundary geopackage used for map context.
    """
    hits = [
        p for p in COUNTRY_GPKG_CANDIDATES
        if p.exists()
    ]

    if len(hits) == 1:
        return hits[0]

    if len(hits) > 1:
        # Prefer the top-level production copy if both are present.
        return hits[0]

    raise FileNotFoundError(
        "Africa country-boundary GPKG was not found.\n"
        "Checked:\n"
        + "\n".join(
            f"  - {p}"
            for p in COUNTRY_GPKG_CANDIDATES
        )
    )


def validate_core_visual_inputs() -> None:
    """
    Validate only the common inputs required by most exploratory scripts.
    Individual scripts should additionally validate their own CSV/raster inputs.
    """
    required = [
        JOINT_COMMON_DOMAIN,
        COUNTRY_ID_RASTER,
        ECOREGION_ID_RASTER,
        LULC_2022_RASTER,
    ]

    for w in WINDOWS:
        required.extend([
            state_raster(w),
            trend_raster(w),
            performance_raster(w),
        ])

    missing = [
        p for p in required
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing visual-analysis input(s):\n"
            + "\n".join(
                f"  - {p}"
                for p in missing
            )
        )


# =============================================================================
# 7. MAP HELPERS
# =============================================================================

_COUNTRY_BOUNDARY_CACHE = None


def load_country_boundaries(
    target_crs: str = CRS_EA,
) -> gpd.GeoDataFrame:
    """
    Load Africa country boundaries once and reproject to the target CRS.

    Geometry is used for visual context only; raster classification remains
    the source of quantitative evidence.
    """
    global _COUNTRY_BOUNDARY_CACHE

    if _COUNTRY_BOUNDARY_CACHE is None:
        gpkg = resolve_country_gpkg()

        gdf = gpd.read_file(gpkg)

        if gdf.crs is None:
            raise ValueError(
                f"Country boundary file has no CRS:\n{gpkg}"
            )

        gdf = gdf.to_crs(
            target_crs
        )

        _COUNTRY_BOUNDARY_CACHE = gdf

    return _COUNTRY_BOUNDARY_CACHE.copy()


def africa_extent_from_boundaries(
    gdf: Optional[gpd.GeoDataFrame] = None,
    pad_fraction: float = 0.02,
) -> tuple[float, float, float, float]:
    """
    Return a consistent Africa plotting extent.

    Output:
        xmin, xmax, ymin, ymax
    """
    if gdf is None:
        gdf = load_country_boundaries()

    xmin, ymin, xmax, ymax = gdf.total_bounds

    dx = xmax - xmin
    dy = ymax - ymin

    return (
        xmin - dx * pad_fraction,
        xmax + dx * pad_fraction,
        ymin - dy * pad_fraction,
        ymax + dy * pad_fraction,
    )


def draw_country_boundaries(
    ax,
    gdf: Optional[gpd.GeoDataFrame] = None,
    linewidth: float = 0.35,
    alpha: float = 0.70,
):
    """
    Draw country outlines over a raster map.

    No fill colour is specified here; the function draws boundaries only.
    """
    if gdf is None:
        gdf = load_country_boundaries()

    gdf.boundary.plot(
        ax=ax,
        linewidth=linewidth,
        alpha=alpha,
    )

    return ax


def apply_africa_extent(
    ax,
    gdf: Optional[gpd.GeoDataFrame] = None,
    pad_fraction: float = 0.02,
):
    """
    Apply one consistent map extent and equal aspect.
    """
    xmin, xmax, ymin, ymax = africa_extent_from_boundaries(
        gdf=gdf,
        pad_fraction=pad_fraction,
    )

    ax.set_xlim(
        xmin,
        xmax,
    )

    ax.set_ylim(
        ymin,
        ymax,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    return ax


def clean_map_axis(
    ax,
    show_frame: bool = False,
):
    """
    Remove map-axis ticks and optionally the frame.
    """
    ax.set_xticks([])
    ax.set_yticks([])

    if not show_frame:
        for spine in ax.spines.values():
            spine.set_visible(False)

    return ax


# =============================================================================
# 8. CHART HELPERS
# =============================================================================

def format_percent_axis(
    ax,
    axis: str = "y",
    decimals: int = 0,
):
    """Format a matplotlib axis as percentage-point values."""
    formatter = mticker.PercentFormatter(
        xmax=100,
        decimals=decimals,
    )

    if axis.lower() == "y":
        ax.yaxis.set_major_formatter(
            formatter
        )
    elif axis.lower() == "x":
        ax.xaxis.set_major_formatter(
            formatter
        )
    else:
        raise ValueError(
            "axis must be 'x' or 'y'"
        )

    return ax


def format_millions_axis(
    ax,
    axis: str = "y",
):
    """Format values in millions for compact exploratory charts."""
    formatter = mticker.FuncFormatter(
        lambda x, pos: f"{x / 1_000_000:.1f}"
    )

    if axis.lower() == "y":
        ax.yaxis.set_major_formatter(
            formatter
        )
    elif axis.lower() == "x":
        ax.xaxis.set_major_formatter(
            formatter
        )
    else:
        raise ValueError(
            "axis must be 'x' or 'y'"
        )

    return ax


def add_panel_label(
    ax,
    label: str,
    x: float = -0.03,
    y: float = 1.03,
):
    """Add journal-style panel label such as '(a)'."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
    )

    return ax


def despine_chart(
    ax,
):
    """Lightweight chart cleanup without applying a custom style."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


# =============================================================================
# 9. EXPORT HELPERS
# =============================================================================

def save_figure(
    fig,
    stem: str,
    chapter_dir: Path,
    save_png: Optional[bool] = None,
    save_pdf: Optional[bool] = None,
    dpi_png: int = FIG_DPI_PNG,
    dpi_pdf: int = FIG_DPI_PDF,
    bbox_inches: str = "tight",
):
    """
    Save an exploratory figure using consistent folder structure.

    Example
    -------
    save_figure(
        fig,
        "A01_STP_class_composition",
        FIG_DIR_A,
    )
    """
    ensure_visual_directories()

    png_dir, pdf_dir = chapter_output_dirs(
        chapter_dir
    )

    if save_png is None:
        save_png = SAVE_PNG

    if save_pdf is None:
        save_pdf = SAVE_PDF

    outputs = []

    if save_png:
        png_path = png_dir / f"{stem}.png"

        fig.savefig(
            png_path,
            dpi=dpi_png,
            bbox_inches=bbox_inches,
            transparent=TRANSPARENT_BACKGROUND,
        )

        outputs.append(
            png_path
        )

    if save_pdf:
        pdf_path = pdf_dir / f"{stem}.pdf"

        fig.savefig(
            pdf_path,
            dpi=dpi_pdf,
            bbox_inches=bbox_inches,
            transparent=TRANSPARENT_BACKGROUND,
        )

        outputs.append(
            pdf_path
        )

    return outputs


# =============================================================================
# 10. DISPLAY / SESSION HELPERS
# =============================================================================

def configure_matplotlib():
    """
    Apply only restrained typography defaults.

    No global colour palette or matplotlib style is imposed here so that
    semantic colour decisions can be made explicitly in the final figure
    scripts after exploratory review.
    """
    plt.rcParams.update({
        "font.size": DEFAULT_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": DEFAULT_FONT_SIZE,
        "xtick.labelsize": DEFAULT_FONT_SIZE - 1,
        "ytick.labelsize": DEFAULT_FONT_SIZE - 1,
        "legend.fontsize": DEFAULT_FONT_SIZE - 1,
    })


def print_visual_config_summary():
    """Print a compact configuration summary for reproducibility."""
    print("=" * 100)
    print("SEASONAL ROBUSTNESS — SHARED VISUAL CONFIGURATION")
    print("=" * 100)
    print(f"Project root        : {PROJECT_ROOT}")
    print(f"Input root          : {INPUT_ROOT}")
    print(f"Analysis root       : {ANALYSIS_ROOT}")
    print(f"Exploratory figures: {EXPLORATORY_FIG_ROOT}")
    print(f"Intermediates       : {VISUAL_INTERMEDIATE_DIR}")
    print(f"Common domain       : {JOINT_COMMON_DOMAIN}")
    print(f"CRS                 : {CRS_EA}")
    print(f"Pixel area          : {PIXEL_AREA_HA} ha")
    print(f"Force rebuild       : {FORCE_REBUILD}")
    print("=" * 100)


# =============================================================================
# 11. OPTIONAL DIRECT TEST
# =============================================================================

if __name__ == "__main__":

    configure_matplotlib()
    ensure_visual_directories()
    validate_core_visual_inputs()

    countries = load_country_boundaries()

    print_visual_config_summary()

    print()
    print(
        f"Country features loaded: {len(countries):,}"
    )
    print(
        "Africa map extent:"
    )
    print(
        africa_extent_from_boundaries(
            countries
        )
    )
    print()
    print("STATUS: PASS")

# %%
