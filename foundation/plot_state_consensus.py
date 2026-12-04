#!/usr/bin/env python3
"""
EXPLORE AFRICA 3-YEAR STATE CONSENSUS: MULTI-FIGURE REPORT
=========================================================
Run AFTER state_consensus.py successfully finishes.
Reads ONLY summary_all_seasons_wide.csv; it does not read the large rasters,
and does not redo State, Trend, Performance or LULC calculations.

Requirements:
    pip install pandas numpy matplotlib

Run:
    python plot_state_consensus.py

Results:
    ...\\STATE_3year_Consensus\\EXPLORATION_PLOTS\\
        01_...png ... 10_...png
        index.html (open this file in a browser)
        state_exploration_metrics.csv
        state_exploration_log.txt

Interpretation safeguards:
    * class % uses that row's VALID three-year area (not entire Africa).
    * 'Baseline - Recent' differences are differences in aggregate proportions,
      NOT pixel-level change, restoration, or transition estimates.
    * 'Quarter - Annual' differences are aggregate differences, NOT spatial overlap.
    * 3/3 and 2/3 State agreement does not independently validate ecological condition.
"""

from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from datetime import datetime
from html import escape
from pathlib import Path
from time import perf_counter
import logging
import math
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Patch

# -----------------------------------------------------------------------------
# CONFIGURATION: if your original processing root differed, change only this.
# -----------------------------------------------------------------------------
INPUT_ROOT = Path(workspace_path('Codes/Africa/STATE_3year_Consensus'))
SUMMARY_CSV = INPUT_ROOT / "summary_all_seasons_wide.csv"
OUTPUT_DIR = INPUT_ROOT / "EXPLORATION_PLOTS"
DPI = 170
SAVE_SVG = False                 # True also writes editable vector SVG versions
SAVE_PDF = False                 # True also writes a single-page PDF per figure
# Optional: 10 existing consensus GeoTIFFs (2 periods x 5 seasons) are read
# at reduced resolution for a spatial atlas. Slowest step on HDD / network drives.
# The default CSV-only run is substantially faster and requires no rasterio.
MAKE_RASTER_QUICKLOOKS = False
MAP_VARIANTS = [("ecological", "parametric")]  # add any other reference/method pair
MAP_MAX_DIMENSION = 1050      # approximate image pixels on the longest raster axis

SEASONS = ["Annual", "Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]
PERIODS = ["Baseline", "Recent"]
REFERENCES = ["ecological", "policy"]
METHODS = ["parametric", "quantile"]
VARIANTS = [(r, m) for r in REFERENCES for m in METHODS]
VARIANT_LABELS = {
    ("ecological", "parametric"): "Ecological · Parametric",
    ("ecological", "quantile"): "Ecological · Quantile",
    ("policy", "parametric"): "Policy · Parametric",
    ("policy", "quantile"): "Policy · Quantile",
}
SEASON_LABELS = {"Annual": "Annual", "Jan_Mar": "Jan–Mar", "Apr_Jun": "Apr–Jun",
                 "Jul_Sep": "Jul–Sep", "Oct_Dec": "Oct–Dec"}
CLASS_NAMES = {
    1: "Persistent Poor", 2: "Majority Poor", 3: "Persistent Fair",
    4: "Majority Fair", 5: "Persistent Good", 6: "Majority Good",
    7: "Mixed (1/1/1)",
}
CLASS_COLORS = {
    1: "#891C2D", 2: "#E97D74", 3: "#B8893C", 4: "#F8D070",
    5: "#1E6F48", 6: "#8BC28E", 7: "#8D9299",
}

OUTPUTS: list[tuple[str, str, str]] = []
LOG = logging.getLogger("state3yr_plots")


def setup_logging() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(OUTPUT_DIR / "state_exploration_log.txt", mode="w", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOG.addHandler(handler)


def setup_plots() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.labelsize": 9.5, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False,
    })


def save(fig, filename: str, label: str, interpretation: str) -> None:
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    if SAVE_SVG:
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    OUTPUTS.append((filename, label, interpretation))
    LOG.info("  Saved %-50s", filename)


def load_summary() -> pd.DataFrame:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find summary CSV: {SUMMARY_CSV}\n"
            "Run the 3-year State consensus processing first, or edit INPUT_ROOT."
        )
    df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    required = ["season", "period", "reference", "method", "valid_pixels",
                "nodata_pixels", "valid_area_mha", "valid_coverage_pct"]
    required += [f"class{i}_{suffix}" for i in range(1, 8)
                 for suffix in ("pct", "mha")]
    absent = [col for col in required if col not in df.columns]
    if absent:
        raise ValueError(f"Summary CSV is missing columns: {absent}")
    keys = ["season", "period", "reference", "method"]
    if df.duplicated(keys).any():
        raise ValueError("Repeated season/period/reference/method rows detected in summary CSV")
    bad = df[(~df["season"].isin(SEASONS)) | (~df["period"].isin(PERIODS)) |
             (~df["reference"].isin(REFERENCES)) | (~df["method"].isin(METHODS))]
    if not bad.empty:
        LOG.warning("Ignoring %d rows with unrecognised season/period/variant", len(bad))
        df = df.drop(index=bad.index)
    if df.empty:
        raise ValueError("No rows matched the expected five representations and four variants")

    num_cols = [f"class{i}_{suffix}" for i in range(1, 8)
                for suffix in ("pct", "mha")]
    num_cols += ["valid_area_mha", "valid_coverage_pct", "valid_pixels", "nodata_pixels"]
    if "elapsed_seconds" in df.columns:
        num_cols += ["elapsed_seconds"]
    for column in num_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[num_cols[:14]].isna().any().any():
        LOG.warning("Some class areas or percentages are missing; affected chart cells will be blank")
    pct_sum = df[[f"class{i}_pct" for i in range(1, 8)]].sum(axis=1, min_count=1)
    suspect = df[(df["valid_pixels"] > 0) & (pct_sum - 100).abs().gt(0.2)]
    if len(suspect):
        LOG.warning("%d row(s): class percentages do not sum to 100%% (check source CSV)", len(suspect))

    expected = len(SEASONS) * len(PERIODS) * len(VARIANTS)
    LOG.info("Loaded %d/%d expected season × period × variant records", len(df), expected)
    if len(df) < expected:
        LOG.warning("Partial results: blank cells will indicate unavailable combinations")

    # The three compositional categories are mutually exclusive within a valid 3-year domain.
    df["persistent_pct"] = df[["class1_pct", "class3_pct", "class5_pct"]].sum(axis=1, min_count=3)
    df["majority_pct"] = df[["class2_pct", "class4_pct", "class6_pct"]].sum(axis=1, min_count=3)
    df["mixed_pct"] = df["class7_pct"]
    df["persistent_poor_pct"] = df["class1_pct"]
    df["persistent_poor_mha"] = df["class1_mha"]
    df["poor_any_pct"] = df[["class1_pct", "class2_pct"]].sum(axis=1, min_count=2)
    df["poor_any_mha"] = df[["class1_mha", "class2_mha"]].sum(axis=1, min_count=2)
    df["variant"] = df.apply(lambda x: VARIANT_LABELS[(x["reference"], x["method"])], axis=1)
    return df


def row_for(df: pd.DataFrame, season: str, period: str, variant: tuple[str, str]):
    match = df[(df.season == season) & (df.period == period) &
               (df.reference == variant[0]) & (df.method == variant[1])]
    return match.iloc[0] if len(match) else None


def panel_title(fig, title: str, sub: str) -> None:
    fig.suptitle(title, y=0.995, size=15, weight="bold")
    fig.text(0.5, 0.968, sub, ha="center", va="top", fontsize=9, color="#555555")


def heatmap(ax, matrix, rowlabels, collabels, title: str, *,
            cmap="YlOrRd", vmin=None, vmax=None, center=False, unit="%", decimals=1,
            contrast_label=True, colorbar=True):
    v = np.asarray(matrix, dtype=float)
    good = v[np.isfinite(v)]
    lo = float(good.min()) if good.size else 0.0
    hi = float(good.max()) if good.size else 1.0
    if center:
        extent = max(abs(lo), abs(hi), abs(vmin or 0), abs(vmax or 0), 0.05)
        norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
        img = ax.imshow(v, aspect="auto", cmap="RdBu_r", norm=norm)
    else:
        norm = Normalize(vmin=0 if vmin is None else vmin,
                         vmax=max(1, hi) if vmax is None else vmax)
        img = ax.imshow(v, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(collabels)))
    ax.set_xticklabels(collabels)
    ax.set_yticks(np.arange(len(rowlabels)))
    ax.set_yticklabels(rowlabels)
    ax.set_title(title, pad=9)
    ax.set_xticks(np.arange(-.5, len(collabels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rowlabels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines[["left", "bottom"]].set_visible(False)
    for iy in range(v.shape[0]):
        for ix in range(v.shape[1]):
            val = v[iy, ix]
            if math.isfinite(val):
                # Use dark ink on most tiles; switch to white on very intense tiles.
                intensity = float(norm(val))
                fg = "white" if contrast_label and intensity > .76 else "#1c2530"
                ax.text(ix, iy, f"{val:.{decimals}f}", ha="center", va="center",
                        color=fg, fontsize=7.7, weight="bold" if center and abs(val) >= .5 else "normal")
            else:
                ax.text(ix, iy, "—", ha="center", va="center", color="#888888", fontsize=9)
    if colorbar:
        cb = ax.figure.colorbar(img, ax=ax, fraction=.035, pad=.025, shrink=.87)
        cb.ax.set_ylabel(unit, rotation=90, labelpad=7, fontsize=8)
    return img


def plot_class_composition(df: pd.DataFrame, period: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    panel_title(fig, f"Seven-class State composition | {period} ({'2001–2003' if period == 'Baseline' else '2020–2022'})",
                "Share of valid three-year pixels · 3/3 = persistent · 2/3 = majority · mixed = one of each")
    for ax, variant in zip(axes.flat, VARIANTS):
        offsets = np.zeros(len(SEASONS))
        ypos = np.arange(len(SEASONS))
        for code in range(1, 8):
            widths = [row[f"class{code}_pct"] if (row := row_for(df, season, period, variant)) is not None
                      else 0 for season in SEASONS]
            ax.barh(ypos, widths, left=offsets, height=.70,
                    color=CLASS_COLORS[code], edgecolor="white", linewidth=.4)
            offsets += np.nan_to_num(widths)
        ax.set_yticks(ypos, [SEASON_LABELS[s] for s in SEASONS])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)])
        ax.set_title(VARIANT_LABELS[variant], loc="left")
        ax.xaxis.grid(True, color="#E6E9EE", linewidth=.8)
        ax.set_axisbelow(True)
    patches = [Patch(facecolor=CLASS_COLORS[i], label=f"{i} · {CLASS_NAMES[i]}") for i in range(1, 8)]
    fig.legend(handles=patches, ncol=4, loc="lower center", bbox_to_anchor=(.5, .025),
               frameon=False, fontsize=9)
    fig.subplots_adjust(top=.90, bottom=.17, hspace=.33, wspace=.21)
    n = "01" if period == "Baseline" else "02"
    save(fig, f"{n}_seven_classes_{period.lower()}.png",
         f"{n} · Seven-class composition ({period})",
         "Each bar sums to 100% of that season/variant's valid 3-year pixels; compare category mix, not spatial overlap.")


def plot_consensus_strength(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 11.8))
    panel_title(fig, "How consistent are annual State labels?",
                "Persistent = same class in 3/3 years · Majority = same class in 2/3 · Mixed = Poor/Fair/Good")
    xs = [(s, p) for p in PERIODS for s in SEASONS]
    cols = [f"{SEASON_LABELS[s]}\n{'B' if p == 'Baseline' else 'R'}" for s, p in xs]
    for ax, metric, title in zip(axes,
                                 ["persistent_pct", "majority_pct", "mixed_pct"],
                                 ["Persistent (all classes, 3/3)",
                                  "Majority (all classes, 2/3)",
                                  "Mixed (one Poor, one Fair, one Good)"]):
        matrix = [[row[metric] if (row := row_for(df, s, p, variant)) is not None else np.nan
                   for s, p in xs] for variant in VARIANTS]
        vmax = float(np.nanmax(np.asarray(matrix, dtype=float))) if np.isfinite(matrix).any() else 100
        heatmap(ax, matrix, [VARIANT_LABELS[v] for v in VARIANTS], cols,
                title, cmap="YlGnBu", vmin=0, vmax=max(vmax, 1), unit="% of valid domain")
        ax.axvline(4.5, color="#393939", linewidth=1.5)
    fig.subplots_adjust(top=.91, bottom=.06, left=.19, right=.95, hspace=.47)
    save(fig, "03_consensus_strength_heatmaps.png", "03 · Persistent / majority / mixed",
         "Compare whether a season consistently classifies the SAME State over three annual observations. Each heatmap has its own legend scale.")


def plot_poor_footprints(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.7))
    panel_title(fig, "Poor-State footprint: persistent versus majority",
                "Area in million hectares (Mha) · Baseline B = 2001–2003; Recent R = 2020–2022")
    pairs = [(s, p) for p in PERIODS for s in SEASONS]
    labels = [f"{SEASON_LABELS[s]}  {'B' if p == 'Baseline' else 'R'}" for s, p in pairs]
    vals = [float(r["poor_any_mha"]) for _, r in df.iterrows() if math.isfinite(r["poor_any_mha"])]
    xlim = (max(vals) * 1.15) if vals else 1
    for ax, variant in zip(axes.flat, VARIANTS):
        a = [row["class1_mha"] if (row := row_for(df, s, p, variant)) is not None else 0 for s, p in pairs]
        b = [row["class2_mha"] if (row := row_for(df, s, p, variant)) is not None else 0 for s, p in pairs]
        pos = np.arange(len(pairs))
        ax.barh(pos, a, color=CLASS_COLORS[1], label="Persistent Poor (3/3)", height=.72)
        ax.barh(pos, b, left=np.nan_to_num(a), color=CLASS_COLORS[2], label="Majority Poor (2/3)", height=.72)
        ax.set_yticks(pos, labels)
        ax.invert_yaxis()
        ax.axhline(4.5, color="#333333", linewidth=1.1)
        ax.set_xlim(0, xlim)
        ax.set_xlabel("Area (Mha)")
        ax.set_title(VARIANT_LABELS[variant], loc="left")
        ax.xaxis.grid(True, color="#E6E9EE", linewidth=.8)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=CLASS_COLORS[1], label="Persistent Poor (3/3)"),
                        Patch(facecolor=CLASS_COLORS[2], label="Majority Poor (2/3)")],
               ncol=2, loc="lower center", bbox_to_anchor=(.5, .01), frameon=False)
    fig.subplots_adjust(top=.91, bottom=.10, hspace=.44, wspace=.27)
    save(fig, "04_poor_area_persistent_majority.png", "04 · Poor footprint (Mha)",
         "Persistent Poor (class 1) is a subset of Poor 2/3-or-better (classes 1+2). Baseline and recent are distinct periods, not observed trajectories.")


def plot_strict_poor_share(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    panel_title(fig, "Strict Poor State (3/3) — fraction of valid pixels",
                "This is the proposed eligibility State signal; it is not equivalent to verified ecosystem degradation")
    mats = []
    for period in PERIODS:
        mats.append([[row["class1_pct"] if (row := row_for(df, s, period, variant)) is not None else np.nan
                      for s in SEASONS] for variant in VARIANTS])
    maxval = float(np.nanmax(np.asarray(mats, dtype=float))) if np.isfinite(mats).any() else 100
    for ax, period, mat in zip(axes, PERIODS, mats):
        heatmap(ax, mat, [VARIANT_LABELS[v] for v in VARIANTS],
                [SEASON_LABELS[s] for s in SEASONS], period, cmap="Reds", vmax=max(maxval, 1),
                unit="% of valid domain", decimals=2)
    fig.subplots_adjust(top=.79, left=.15, right=.98, wspace=.37, bottom=.16)
    save(fig, "05_persistent_poor_percent_heatmap.png", "05 · Strict Poor across representations",
         "Same colour scale for Baseline and Recent; share is measured against each row's valid 3-year domain.")


def plot_quarter_minus_annual(df: pd.DataFrame, period: str) -> None:
    quarterly = SEASONS[1:]
    matrices = []
    for variant in VARIANTS:
        base = row_for(df, "Annual", period, variant)
        matrix = []
        for code in range(1, 8):
            matrix.append([row[f"class{code}_pct"] - base[f"class{code}_pct"]
                           if base is not None and (row := row_for(df, s, period, variant)) is not None
                           else np.nan for s in quarterly])
        matrices.append(matrix)
    finite = np.asarray(matrices, dtype=float)
    lim = max(0.10, float(np.nanmax(np.abs(finite))) if np.isfinite(finite).any() else 1)
    fig, axes = plt.subplots(2, 2, figsize=(13.7, 13.0))
    panel_title(fig, f"Quarterly minus Annual | {period}",
                "Difference in class prevalence (percentage points) · signed values, same colour scale across panels")
    for ax, variant, matrix in zip(axes.flat, VARIANTS, matrices):
        heatmap(ax, matrix, [CLASS_NAMES[i] for i in range(1, 8)],
                [SEASON_LABELS[s] for s in quarterly], VARIANT_LABELS[variant], center=True,
                unit="Percentage points", decimals=2, vmax=lim)
    fig.subplots_adjust(top=.92, bottom=.07, left=.19, right=.95, hspace=.27, wspace=.35)
    n = "06" if period == "Baseline" else "07"
    save(fig, f"{n}_quarter_minus_annual_{period.lower()}.png",
         f"{n} · Quarter − Annual ({period})",
         "Changes in class shares are not evidence of pixel-level coincidence. Annual is a reference representation, not ecological truth.")


def plot_recent_minus_baseline(df: pd.DataFrame) -> None:
    matrices = []
    for variant in VARIANTS:
        mat = []
        for code in range(1, 8):
            row = []
            for season in SEASONS:
                recent = row_for(df, season, "Recent", variant)
                baseline = row_for(df, season, "Baseline", variant)
                row.append(recent[f"class{code}_pct"] - baseline[f"class{code}_pct"]
                           if recent is not None and baseline is not None else np.nan)
            mat.append(row)
        matrices.append(mat)
    finite = np.asarray(matrices, dtype=float)
    lim = max(0.10, float(np.nanmax(np.abs(finite))) if np.isfinite(finite).any() else 1)
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 12.4))
    panel_title(fig, "Recent minus Baseline — changes in area shares",
                "2020–2022 compared with 2001–2003 (percentage points). NOT a pixel-transition matrix")
    for ax, variant, mat in zip(axes.flat, VARIANTS, matrices):
        heatmap(ax, mat, [CLASS_NAMES[i] for i in range(1, 8)],
                [SEASON_LABELS[s] for s in SEASONS], VARIANT_LABELS[variant],
                center=True, unit="Percentage points", decimals=2, vmax=lim)
    fig.subplots_adjust(top=.92, left=.18, right=.96, bottom=.07, wspace=.33, hspace=.29)
    save(fig, "08_recent_minus_baseline_class_share.png", "08 · Recent − baseline (descriptive)",
         "Only aggregate shares are compared. Changes in the common valid area can affect results; do not interpret as actual pixel movement or recovery.")


def plot_cross_variant_strict_poor(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.15))
    panel_title(fig, "Sensitivity to the benchmark/reference configuration",
                "Persistent Poor (3/3 years) in Mha · use to select and justify the primary analysis variant")
    mats = []
    for period in PERIODS:
        mats.append([[row["class1_mha"] if (row := row_for(df, s, period, variant)) is not None else np.nan
                      for s in SEASONS] for variant in VARIANTS])
    maxval = float(np.nanmax(np.asarray(mats, dtype=float))) if np.isfinite(mats).any() else 1
    for ax, period, mat in zip(axes, PERIODS, mats):
        heatmap(ax, mat, [VARIANT_LABELS[v] for v in VARIANTS],
                [SEASON_LABELS[s] for s in SEASONS], period,
                cmap="YlOrBr", vmin=0, vmax=max(maxval, 1), unit="Mha", decimals=2)
    fig.subplots_adjust(top=.78, left=.15, right=.98, wspace=.36, bottom=.17)
    save(fig, "09_strict_poor_method_sensitivity.png", "09 · Method/reference sensitivity",
         "Compares the same strict State concept across ecological/policy and parametric/quantile assumptions. Same scale across the two panels.")


def plot_domain_qc(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(15.4, 8.7))
    panel_title(fig, "Quality control: data coverage and valid assessment area",
                "Strong differences in valid area can confound raw area comparisons across seasons or periods")
    col_pairs = [(s, p) for p in PERIODS for s in SEASONS]
    for ax, metric, title, decimals, unit in [
        (axes[0], "valid_area_mha", "Valid assessment area", 1, "Mha"),
        (axes[1], "valid_coverage_pct", "Valid pixel coverage of the raster", 1, "%")]:
        mat = [[row[metric] if (row := row_for(df, s, p, variant)) is not None else np.nan
                for s, p in col_pairs] for variant in VARIANTS]
        heatmap(ax, mat, [VARIANT_LABELS[v] for v in VARIANTS],
                [f"{SEASON_LABELS[s]}\n{'B' if p=='Baseline' else 'R'}" for s, p in col_pairs],
                title, cmap="Blues", vmin=0, unit=unit, decimals=decimals)
        ax.axvline(4.5, color="#333333", linewidth=1.2)
    fig.subplots_adjust(top=.90, bottom=.09, left=.18, right=.95, hspace=.48)
    save(fig, "10_valid_area_quality_control.png", "10 · Domain QA/QC",
         "Check valid domain comparability before interpreting Mha differences as effects of temporal representation.")



def plot_spatial_quicklook(variant: tuple[str, str]) -> None:
    """Optional 2 × 5 spatial preview using EXISTING GeoTIFF output (not analytics).

    Coarse nearest-neighbour sampling may miss small patches. It must not be
    used to estimate class area, spatial agreement, or Jaccard statistics.
    """
    try:
        import rasterio
        from rasterio.enums import Resampling
        from matplotlib.colors import ListedColormap, BoundaryNorm
    except ImportError as exc:
        raise ImportError("Optional spatial quicklook requires rasterio") from exc

    fig, axes = plt.subplots(2, 5, figsize=(20, 9.1))
    panel_title(fig, "Spatial quicklook | " + VARIANT_LABELS[variant],
                "Top: Baseline 2001–2003 · Bottom: Recent 2020–2022 · nearest-neighbour preview (NOT for area accounting)")
    cmap = ListedColormap([CLASS_COLORS[i] for i in range(1, 8)])
    cmap.set_bad("#FFFFFF")
    norm = BoundaryNorm(np.arange(0.5, 8, 1), cmap.N)
    for ri, period in enumerate(PERIODS):
        a, b, c = ((2001, 2002, 2003) if period == "Baseline" else (2020, 2021, 2022))
        for ci, season in enumerate(SEASONS):
            path = (INPUT_ROOT / season /
                    f"State3yr_{period}_{a}_{c}_{variant[0]}_{variant[1]}_{season}_EA250m.tif")
            if not path.exists():
                LOG.warning("Missing optional map raster: %s", path)
                axes[ri, ci].text(.5, .5, "Raster not found", ha="center", va="center",
                                  transform=axes[ri, ci].transAxes)
                axes[ri, ci].axis("off")
                continue
            with rasterio.open(path) as src:
                factor = min(1.0, MAP_MAX_DIMENSION / max(src.width, src.height))
                out_h = max(1, round(src.height * factor))
                out_w = max(1, round(src.width * factor))
                small = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.nearest)
                small = np.ma.masked_equal(small, 0)
                extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
            axes[ri, ci].imshow(small, cmap=cmap, norm=norm, extent=extent,
                                origin="upper", interpolation="nearest")
            axes[ri, ci].set_title(SEASON_LABELS[season], fontsize=11)
            if ci == 0:
                axes[ri, ci].set_ylabel(period, fontsize=11, weight="bold")
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])
            axes[ri, ci].set_aspect("equal", adjustable="box")
    legend = [Patch(facecolor=CLASS_COLORS[i], label=f"{i} · {CLASS_NAMES[i]}") for i in range(1, 8)]
    fig.legend(handles=legend, ncol=4, loc="lower center", bbox_to_anchor=(.5, .015), frameon=False)
    fig.subplots_adjust(left=.02, right=.98, bottom=.12, top=.88, hspace=.18, wspace=.04)
    label = f"11 · Spatial atlas ({VARIANT_LABELS[variant]})"
    save(fig, f"11_spatial_quicklook_{variant[0]}_{variant[1]}.png", label,
         "Coarse display-only rasters: 7-class cartographic overview. Spatial disagreement needs pixel-level analysis, NOT downsampled previews.")


def compare_and_export(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for metric in ["class1_mha", "class1_pct", "poor_any_mha", "poor_any_pct"]:
        lookup = out[out.season == "Annual"][["period", "reference", "method", metric]].rename(
            columns={metric: "annual_reference_" + metric})
        out = out.merge(lookup, how="left", on=["period", "reference", "method"], validate="many_to_one")
        out["delta_vs_annual_" + metric] = out[metric] - out["annual_reference_" + metric]
    ordered = ["period", "season", "reference", "method", "valid_area_mha", "valid_coverage_pct",
               "class1_mha", "class1_pct", "class2_mha", "class2_pct", "poor_any_mha", "poor_any_pct",
               "class3_mha", "class3_pct", "class4_mha", "class4_pct", "class5_mha", "class5_pct",
               "class6_mha", "class6_pct", "class7_mha", "class7_pct", "persistent_pct",
               "majority_pct", "mixed_pct"]
    ordered += [x for x in out.columns if x.startswith("delta_vs_annual_")]
    ordered += ["elapsed_seconds"] if "elapsed_seconds" in out.columns else []
    present = [c for c in ordered if c in out]
    out[present].to_csv(OUTPUT_DIR / "state_exploration_metrics.csv", index=False, encoding="utf-8-sig")
    return out


def automatic_diagnostics(df: pd.DataFrame) -> list[str]:
    messages = []
    messages.append(f"Rows analysed: {len(df)}/40 expected (5 seasons × 2 periods × 4 variants).")
    if df["valid_area_mha"].isna().any():
        messages.append("CAUTION: Some valid-area values are missing. Verify CRS / pixel areas in the input script.")
    for period in PERIODS:
        for variant in VARIANTS:
            subset = df[(df.period == period) & (df.reference == variant[0]) &
                        (df.method == variant[1])]
            vals = subset["valid_area_mha"].dropna().to_numpy()
            if len(vals) >= 2 and np.min(vals) > 0:
                difference = (np.max(vals) - np.min(vals)) / np.min(vals) * 100
                if difference > 1.0:
                    messages.append(
                        f"CAUTION: {period}, {VARIANT_LABELS[variant]}: season-specific valid areas differ "
                        f"by {difference:.2f}% relative to the smallest season. Investigate before "
                        "interpreting raw Mha shifts as pure representation effects."
                    )
    messages.extend([
        "Class 1 (Persistent Poor) = Poor for all 3 years; class 2 = Poor for exactly 2 years.",
        "Persistent Poor in 2001–2003 is a historical productivity-State signal; it does not independently verify historical ecosystem degradation.",
        "Do not interpret Mha differences as Jaccard/spatial overlap: pixel-wise rasters are required.",
        "Do not interpret baseline/recent class-share differences as within-pixel ecological transitions.",
        "For investments, rerun the STRICT degradation intersection and cost workflow if class 1 replaces single-year State.",
    ])
    for message in messages:
        LOG.info("DIAGNOSTIC: %s", message)
    return messages


def write_index(messages: list[str]) -> None:
    # A lightweight, offline gallery; works without internet access or extra dependencies.
    nav = "".join(f'<a href="#{i}">{escape(label)}</a>' for i, (_, label, _) in enumerate(OUTPUTS, 1))
    cards = "".join(
        '<section class="card" id="{id}"><h2>{title}</h2><p>{desc}</p>'
        '<a href="{img}"><img src="{img}" alt="{title}" loading="lazy"></a></section>'.format(
            id=i, title=escape(label), desc=escape(description), img=escape(filename)
        ) for i, (filename, label, description) in enumerate(OUTPUTS, 1)
    )
    alerts = "".join(f"<li>{escape(msg)}</li>" for msg in messages)
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Africa 3-year State — exploration figures</title>
<style>
:root{font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif;color:#213046;background:#f4f6f9}
body{margin:0}header{background:#142b3b;color:white;padding:26px max(24px,calc((100vw - 1250px)/2))}
header h1{margin:0 0 8px;font-size:29px}header p{color:#d2e0eb;max-width:1000px;line-height:1.6;margin:0}
main{max-width:1250px;margin:25px auto;padding:0 20px}nav{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}
nav a{color:#124d71;text-decoration:none;background:white;border:1px solid #dae2ea;padding:9px 12px;border-radius:9px}
.card{background:white;padding:22px;margin:18px 0;border:1px solid #e0e7ee;border-radius:13px;
box-shadow:0 2px 7px #091d2911}.card h2{margin:0 0 8px;font-size:21px}.card p{color:#506071;line-height:1.6}
.card img{width:100%;height:auto;object-fit:contain;border:1px solid #ebedf0;border-radius:6px}
.warning{background:#fff9ea;border-left:5px solid #bf8b30;padding:16px 20px;border-radius:5px}
.warning li{margin:7px 0;line-height:1.5}a{color:#124d71}
</style></head><body><header><h1>Africa · Three-year State consensus</h1>
<p>Visual audit of seven categorical classes across Annual and quarterly representations, baseline (2001–2003), recent (2020–2022), and four State model configurations. All plots come from the exported summary CSV; no reclassification occurs.</p></header>
<main><h2>At-a-glance navigation</h2><nav>'''+nav+'''</nav>
<div class="warning"><b>Reading guide and safeguards</b><ul>'''+alerts+'''</ul></div>
<p><a href="state_exploration_metrics.csv">Download comparison metrics (CSV)</a> · <a href="state_exploration_log.txt">Processing log</a></p>
'''+cards+'''</main></body></html>'''
    (OUTPUT_DIR / "index.html").write_text(html, encoding="utf-8")
    LOG.info("Saved interactive navigation page: %s", OUTPUT_DIR / "index.html")


def main() -> None:
    total_start = perf_counter()
    setup_logging()
    setup_plots()
    LOG.info("Started at %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    LOG.info("Input CSV: %s", SUMMARY_CSV)
    LOG.info("Output directory: %s", OUTPUT_DIR)
    stage = perf_counter()
    df = load_summary()
    LOG.info("STAGE 1 CSV load and validation: %.2f s", perf_counter() - stage)

    steps = [
        ("01 Seven-class baseline", lambda: plot_class_composition(df, "Baseline")),
        ("02 Seven-class recent", lambda: plot_class_composition(df, "Recent")),
        ("03 Consensus strength", lambda: plot_consensus_strength(df)),
        ("04 Poor footprints", lambda: plot_poor_footprints(df)),
        ("05 Strict Poor shares", lambda: plot_strict_poor_share(df)),
        ("06 Quarter minus Annual baseline", lambda: plot_quarter_minus_annual(df, "Baseline")),
        ("07 Quarter minus Annual recent", lambda: plot_quarter_minus_annual(df, "Recent")),
        ("08 Baseline vs recent", lambda: plot_recent_minus_baseline(df)),
        ("09 Reference/method sensitivity", lambda: plot_cross_variant_strict_poor(df)),
        ("10 Valid assessment area QA", lambda: plot_domain_qc(df)),
    ]
    for label, callback in steps:
        stage = perf_counter()
        LOG.info("Starting %s", label)
        callback()
        LOG.info("DONE %s in %.2f s", label, perf_counter() - stage)

    if MAKE_RASTER_QUICKLOOKS:
        for variant in MAP_VARIANTS:
            stage = perf_counter()
            plot_spatial_quicklook(variant)
            LOG.info("Optional atlas %s generated in %.2f s", variant, perf_counter() - stage)

    stage = perf_counter()
    compare_and_export(df)
    messages = automatic_diagnostics(df)
    write_index(messages)
    LOG.info("STAGE 3 metrics, diagnostic log, and HTML: %.2f s", perf_counter() - stage)
    LOG.info("COMPLETE: %d images generated in %.2f s (%.2f minutes)",
             len(OUTPUTS), perf_counter() - total_start, (perf_counter() - total_start) / 60)
    LOG.info("OPEN THIS FILE IN YOUR BROWSER: %s", OUTPUT_DIR / "index.html")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG.exception("Plot generation failed")
        raise

# %%
