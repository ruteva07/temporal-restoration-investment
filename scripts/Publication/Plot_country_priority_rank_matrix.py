# 3-year State (Ecological-Parametric) publication supplement.
# Reads NEW 12_country_priority_ranking.csv only; never edits source rasters.
"""
FIGURE: National restoration priority shifts with financial costing
        and temporal persistence

Input
-----
12_country_priority_ranking.csv

The figure contains three comparison blocks in ONE matrix:

A | Annual portfolio
    Area-based priority -> Finance-based priority -> rank shift

B | All-four-quarter persistent portfolio
    Area-based priority -> Finance-based priority -> rank shift

C | Temporal effect on finance priority
    Annual finance priority -> Persistent finance priority -> rank shift

Default area-based priority
---------------------------
Countries are ranked by eligible restoration area as a SHARE of the national
vegetated domain. This is the appropriate comparison with the finance-priority
metric, which is prospective project cost per hectare of national vegetated
domain ("investment pressure").

Set AREA_BASIS = "absolute" below if you instead want to rank countries by
total eligible hectares.

Interpretation of shift cells
-----------------------------
↑n = moves UP by n priority positions
↓n = moves DOWN by n priority positions
—  = unchanged

Rows are ordered by Annual finance priority, so the original prioritisation
is the visual reference. Rank cells <= TOP_N receive a thick border.

Outputs
-------
Figure_country_priority_matrix_ALL.png
Figure_country_priority_matrix_TOP20.png
country_priority_matrix_values.csv
country_priority_matrix_summary.csv
"""
from src.release_paths import workspace_path, repository_path
#%%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable


# =============================================================================
# USER SETTINGS
# =============================================================================

# Put the CSV beside this script, or replace this path with the full CSV path.
INPUT_CSV = Path(workspace_path('analysis/outputs/economic/12_country_priority_ranking.csv'))
OUT_DIR = INPUT_CSV.parent / "COUNTRY_PRIORITY_MATRIX_3YR_STATE"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# "share" = eligible area as % of national vegetated domain (recommended)
# "absolute" = total eligible hectares
AREA_BASIS = "share"

TOP_N = 5

# Number of rows in the compact presentation version.
TOP_DISPLAY = 20

# Figure resolution
DPI = 300


# =============================================================================
# HELPERS
# =============================================================================

def rank_desc(series):
    """Largest value receives rank 1."""
    return series.rank(method="min", ascending=False).astype(int)


def spearman_rank_corr(x, y):
    """
    Spearman correlation without scipy:
    Pearson correlation of average ranks.
    """
    x = pd.Series(x)
    y = pd.Series(y)

    ok = x.notna() & y.notna()
    x = x[ok]
    y = y[ok]

    if len(x) < 3:
        return np.nan

    rx = x.rank(method="average")
    ry = y.rank(method="average")

    if rx.std(ddof=0) == 0 or ry.std(ddof=0) == 0:
        return np.nan

    return float(np.corrcoef(rx, ry)[0, 1])


def topn_overlap(rank_a, rank_b, n=5):
    a = set(rank_a.index[rank_a <= n])
    b = set(rank_b.index[rank_b <= n])
    return len(a & b), 100 * len(a & b) / n


def shift_text(delta):
    """
    delta = comparison rank - reference rank.
    Negative -> rank number decreased -> priority moved up.
    Positive -> rank number increased -> priority moved down.
    """
    if pd.isna(delta):
        return ""
    delta = int(delta)
    if delta < 0:
        return f"↑{abs(delta)}"
    if delta > 0:
        return f"↓{delta}"
    return "—"


# =============================================================================
# LOAD AND CALCULATE RANKS
# =============================================================================

def prepare_data():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"\nInput CSV not found:\n{INPUT_CSV}\n\n"
            "Place '12_country_priority_ranking.csv' beside this script "
            "or edit INPUT_CSV in USER SETTINGS."
        )

    df = pd.read_csv(INPUT_CSV)

    required = [
        "country",
        "annual_eligible_area_ha",
        "annual_eligible_share_of_vegetated_pct",
        "annual_investment_pressure_usd_per_veg_ha",
        "persistent_q4_area_ha",
        "persistent_eligible_share_of_vegetated_pct",
        "persistent_investment_pressure_usd_per_veg_ha",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    df = df.copy()
    df["country"] = df["country"].astype(str).str.strip()

    if AREA_BASIS.lower() == "share":
        annual_area_var = "annual_eligible_share_of_vegetated_pct"
        persistent_area_var = "persistent_eligible_share_of_vegetated_pct"
        area_label = "eligible-area share"
    elif AREA_BASIS.lower() == "absolute":
        annual_area_var = "annual_eligible_area_ha"
        persistent_area_var = "persistent_q4_area_ha"
        area_label = "eligible area"
    else:
        raise ValueError("AREA_BASIS must be 'share' or 'absolute'.")

    # Recalculate all ranks from underlying variables to keep definitions explicit.
    df["annual_area_rank"] = rank_desc(df[annual_area_var])
    df["annual_finance_rank"] = rank_desc(
        df["annual_investment_pressure_usd_per_veg_ha"]
    )

    df["persistent_area_rank"] = rank_desc(df[persistent_area_var])
    df["persistent_finance_rank"] = rank_desc(
        df["persistent_investment_pressure_usd_per_veg_ha"]
    )

    # Shift: comparison rank - reference rank
    df["annual_area_to_finance_shift"] = (
        df["annual_finance_rank"] - df["annual_area_rank"]
    )

    df["persistent_area_to_finance_shift"] = (
        df["persistent_finance_rank"] - df["persistent_area_rank"]
    )

    df["annual_to_persistent_finance_shift"] = (
        df["persistent_finance_rank"] - df["annual_finance_rank"]
    )

    # Order all rows from the Annual finance prioritisation.
    df = df.sort_values(
        ["annual_finance_rank", "country"]
    ).reset_index(drop=True)

    return df, area_label


# =============================================================================
# SUMMARY STATISTICS
# =============================================================================

def calculate_summary(df, area_label):
    # A: Annual area vs finance
    rho_a = spearman_rank_corr(
        df["annual_area_rank"],
        df["annual_finance_rank"],
    )
    med_a = df["annual_area_to_finance_shift"].abs().median()
    ov_a_n, ov_a_pct = topn_overlap(
        df.set_index("country")["annual_area_rank"],
        df.set_index("country")["annual_finance_rank"],
        TOP_N,
    )

    # B: Persistent area vs finance
    rho_b = spearman_rank_corr(
        df["persistent_area_rank"],
        df["persistent_finance_rank"],
    )
    med_b = df["persistent_area_to_finance_shift"].abs().median()
    ov_b_n, ov_b_pct = topn_overlap(
        df.set_index("country")["persistent_area_rank"],
        df.set_index("country")["persistent_finance_rank"],
        TOP_N,
    )

    # C: Annual finance vs persistent finance
    rho_c = spearman_rank_corr(
        df["annual_finance_rank"],
        df["persistent_finance_rank"],
    )
    med_c = df["annual_to_persistent_finance_shift"].abs().median()
    ov_c_n, ov_c_pct = topn_overlap(
        df.set_index("country")["annual_finance_rank"],
        df.set_index("country")["persistent_finance_rank"],
        TOP_N,
    )

    summary = pd.DataFrame(
        [
            {
                "comparison": "A_Annual_area_vs_finance",
                "area_basis": area_label,
                "spearman_rho": rho_a,
                "median_absolute_rank_shift": med_a,
                "topN": TOP_N,
                "topN_overlap_n": ov_a_n,
                "topN_overlap_pct": ov_a_pct,
            },
            {
                "comparison": "B_Persistent_area_vs_finance",
                "area_basis": area_label,
                "spearman_rho": rho_b,
                "median_absolute_rank_shift": med_b,
                "topN": TOP_N,
                "topN_overlap_n": ov_b_n,
                "topN_overlap_pct": ov_b_pct,
            },
            {
                "comparison": "C_Annual_vs_persistent_finance",
                "area_basis": "finance only",
                "spearman_rho": rho_c,
                "median_absolute_rank_shift": med_c,
                "topN": TOP_N,
                "topN_overlap_n": ov_c_n,
                "topN_overlap_pct": ov_c_pct,
            },
        ]
    )

    return summary


# =============================================================================
# DRAW ONE MATRIX FIGURE
# =============================================================================

def draw_matrix(df_plot, summary, outfile, title_suffix=""):
    """
    One axes, three comparison blocks.

    Rank cells use one common rank scale.
    Shift cells use a separate diverging scale centred on zero.
    """
    n = len(df_plot)
    max_rank = int(
        max(
            df_plot[
                [
                    "annual_area_rank",
                    "annual_finance_rank",
                    "persistent_area_rank",
                    "persistent_finance_rank",
                ]
            ].max()
        )
    )

    max_shift = int(
        max(
            1,
            np.nanmax(
                np.abs(
                    df_plot[
                        [
                            "annual_area_to_finance_shift",
                            "persistent_area_to_finance_shift",
                            "annual_to_persistent_finance_shift",
                        ]
                    ].to_numpy(dtype=float)
                )
            ),
        )
    )

    # Column x positions.
    # Narrow gaps separate A, B and C.
    x_positions = [0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2]

    column_labels = [
        "Area rank",
        "Finance rank",
        "Δ",
        "Area rank",
        "Finance rank",
        "Δ",
        "Annual rank",
        "Persistent rank",
        "Δ",
    ]

    rank_columns = {
        0: "annual_area_rank",
        1: "annual_finance_rank",
        3: "persistent_area_rank",
        4: "persistent_finance_rank",
        6: "annual_finance_rank",
        7: "persistent_finance_rank",
    }

    shift_columns = {
        2: "annual_area_to_finance_shift",
        5: "persistent_area_to_finance_shift",
        8: "annual_to_persistent_finance_shift",
    }

    # Figure size scales with rows while keeping text readable.
    fig_h = max(7.0, 0.34 * n + 3.8)
    fig, ax = plt.subplots(figsize=(13.6, fig_h))

    rank_norm = Normalize(vmin=1, vmax=max_rank)
    shift_norm = TwoSlopeNorm(
        vmin=-max_shift,
        vcenter=0,
        vmax=max_shift,
    )

    # Colormaps:
    # rank: darker = higher priority after reversal below
    rank_cmap = plt.get_cmap("viridis_r")
    shift_cmap = plt.get_cmap("coolwarm")

    cell_w = 0.88
    cell_h = 0.82

    for row_i, (_, r) in enumerate(df_plot.iterrows()):
        y = row_i

        # ---- rank cells ----
        for col_i, data_col in rank_columns.items():
            x = x_positions[col_i]
            rank_value = int(r[data_col])

            face = rank_cmap(rank_norm(rank_value))

            rect = Rectangle(
                (x - cell_w / 2, y - cell_h / 2),
                cell_w,
                cell_h,
                facecolor=face,
                edgecolor="black",
                linewidth=2.0 if rank_value <= TOP_N else 0.35,
            )
            ax.add_patch(rect)

            # Adaptive text colour from luminance.
            rr, gg, bb, _ = face
            lum = 0.299 * rr + 0.587 * gg + 0.114 * bb
            txt_colour = "black" if lum > 0.58 else "white"

            ax.text(
                x,
                y,
                str(rank_value),
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if rank_value <= TOP_N else "normal",
                color=txt_colour,
            )

        # ---- shift cells ----
        for col_i, data_col in shift_columns.items():
            x = x_positions[col_i]
            delta = int(r[data_col])

            face = shift_cmap(shift_norm(delta))

            rect = Rectangle(
                (x - cell_w / 2, y - cell_h / 2),
                cell_w,
                cell_h,
                facecolor=face,
                edgecolor="black",
                linewidth=0.35,
            )
            ax.add_patch(rect)

            rr, gg, bb, _ = face
            lum = 0.299 * rr + 0.587 * gg + 0.114 * bb
            txt_colour = "black" if lum > 0.58 else "white"

            ax.text(
                x,
                y,
                shift_text(delta),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=txt_colour,
            )

    # -------------------------------------------------------------------------
    # Axes and row labels
    # -------------------------------------------------------------------------
    ax.set_xlim(-0.7, 10.0)
    ax.set_ylim(n - 0.45, -3.05)

    ax.set_yticks(range(n))
    ax.set_yticklabels(
        df_plot["country"],
        fontsize=8.5,
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        column_labels,
        fontsize=9.2,
        fontweight="bold",
    )

    ax.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
        length=0,
        pad=5,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=5,
    )

    # Remove ordinary plot frame/grid.
    for spine in ax.spines.values():
        spine.set_visible(False)

    # -------------------------------------------------------------------------
    # Group headings and statistics
    # -------------------------------------------------------------------------
    sA = summary.iloc[0]
    sB = summary.iloc[1]
    sC = summary.iloc[2]

    group_y = -2.20

    ax.text(
        1.0,
        group_y,
        "A | Annual portfolio\n"
        f"ρ={sA['spearman_rho']:.2f}; Top-{TOP_N} overlap={sA['topN_overlap_pct']:.0f}%",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
    )

    ax.text(
        4.6,
        group_y,
        "B | All-four-quarter persistent\n"
        f"ρ={sB['spearman_rho']:.2f}; Top-{TOP_N} overlap={sB['topN_overlap_pct']:.0f}%",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
    )

    ax.text(
        8.2,
        group_y,
        "C | Temporal effect on finance\n"
        f"ρ={sC['spearman_rho']:.2f}; Top-{TOP_N} overlap={sC['topN_overlap_pct']:.0f}%",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
    )

    # Vertical separators between the three conceptual comparisons.
    ax.axvline(2.8, linewidth=1.0, alpha=0.45)
    ax.axvline(6.4, linewidth=1.0, alpha=0.45)

    # Horizontal line after the original Annual finance Top-N.
    # Because rows are sorted by Annual finance rank.
    if n > TOP_N:
        ax.axhline(
            TOP_N - 0.5,
            linewidth=1.1,
            linestyle="--",
            alpha=0.55,
        )

    # -------------------------------------------------------------------------
    # COLOUR LEGENDS
    # -------------------------------------------------------------------------
    rank_sm = ScalarMappable(norm=rank_norm, cmap=rank_cmap)
    rank_sm.set_array([])

    cax_rank = fig.add_axes([0.18, 0.035, 0.27, 0.012])
    cb_rank = fig.colorbar(rank_sm, cax=cax_rank, orientation="horizontal")
    cb_rank.set_label(
        "Investment-pressure rank (1 = highest)",
        fontsize=8.5,
        labelpad=3,
    )
    cb_rank.ax.tick_params(labelsize=7.8, length=2)

    rank_ticks = sorted(set([1, TOP_N, 10, 20, 30, 40, max_rank]))
    rank_ticks = [t for t in rank_ticks if 1 <= t <= max_rank]
    cb_rank.set_ticks(rank_ticks)

    shift_sm = ScalarMappable(norm=shift_norm, cmap=shift_cmap)
    shift_sm.set_array([])

    cax_shift = fig.add_axes([0.56, 0.035, 0.27, 0.012])
    cb_shift = fig.colorbar(shift_sm, cax=cax_shift, orientation="horizontal")
    cb_shift.set_label(
        "Rank shift  (blue = moves up; red = moves down)",
        fontsize=8.5,
        labelpad=3,
    )
    cb_shift.ax.tick_params(labelsize=7.8, length=2)

    shift_ticks = sorted(set([
        -max_shift,
        -10 if max_shift >= 10 else -max_shift,
        -5 if max_shift >= 5 else -max_shift,
        0,
        5 if max_shift >= 5 else max_shift,
        10 if max_shift >= 10 else max_shift,
        max_shift,
    ]))
    shift_ticks = [t for t in shift_ticks if -max_shift <= t <= max_shift]
    cb_shift.set_ticks(shift_ticks)

    # -------------------------------------------------------------------------
    # Figure title and interpretation note
    # -------------------------------------------------------------------------
    basis_text = (
        "eligible-area share of national vegetated domain"
        if AREA_BASIS.lower() == "share"
        else "absolute eligible area"
    )

    main_title = (
        "National restoration-investment pressure shifts with financial costing and temporal persistence "
        "and temporal persistence"
    )
    if title_suffix:
        main_title += f" — {title_suffix}"

    fig.suptitle(
        main_title,
        fontsize=14.2,
        fontweight="bold",
        y=0.92,
    )

    fig.text(
        0.5,
        0.003,
        "Area priority uses "
        + basis_text
        + ". Finance priority uses prospective project cost per hectare of national vegetated domain. "
          "Rank 1 = highest priority; thick borders mark Top-5 ranks. "
          "Shift: ↑ = moves to higher priority, ↓ = moves to lower priority.",
        ha="center",
        va="bottom",
        fontsize=7.7,
    )

    fig.subplots_adjust(
        left=0.01,
        right=0.985,
        top=0.875,
        bottom=0.05,
    )

    fig.savefig(
        outfile,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    df, area_label = prepare_data()
    summary = calculate_summary(df, area_label)

    # Save exact values used in the figure.
    matrix_cols = [
        "country",
        "annual_area_rank",
        "annual_finance_rank",
        "annual_area_to_finance_shift",
        "persistent_area_rank",
        "persistent_finance_rank",
        "persistent_area_to_finance_shift",
        "annual_to_persistent_finance_shift",
    ]

    df[matrix_cols].to_csv(
        OUT_DIR / "country_priority_matrix_values.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "country_priority_matrix_summary.csv",
        index=False,
    )

    # Full-country version
    draw_matrix(
        df,
        summary,
        OUT_DIR / "Figure_country_priority_matrix_ALL.png",
        title_suffix="all countries",
    )

    # Compact presentation version:
    # Take countries appearing in the Top-N under ANY of the four core rankings,
    # then add highest Annual finance priorities until TOP_DISPLAY rows are reached.
    core_mask = (
        (df["annual_area_rank"] <= TOP_N)
        | (df["annual_finance_rank"] <= TOP_N)
        | (df["persistent_area_rank"] <= TOP_N)
        | (df["persistent_finance_rank"] <= TOP_N)
    )

    must_show = list(df.loc[core_mask, "country"])

    compact_countries = must_show.copy()

    for country in df["country"]:
        if country not in compact_countries:
            compact_countries.append(country)
        if len(compact_countries) >= TOP_DISPLAY:
            break

    compact = (
        df[df["country"].isin(compact_countries)]
        .sort_values(["annual_finance_rank", "country"])
        .copy()
    )

    draw_matrix(
        compact,
        summary,
        OUT_DIR / "Figure_country_priority_matrix_TOP20.png",
        title_suffix="priority countries",
    )

    print("=" * 78)
    print("COUNTRY PRIORITY MATRIX COMPLETE")
    print("=" * 78)
    print(f"Input: {INPUT_CSV}")
    print(f"Area basis: {AREA_BASIS}")
    print()
    print(summary.to_string(index=False))
    print()
    print("Outputs:")
    print(OUT_DIR / "Figure_country_priority_matrix_ALL.png")
    print(OUT_DIR / "Figure_country_priority_matrix_TOP20.png")
    print(OUT_DIR / "country_priority_matrix_values.csv")
    print(OUT_DIR / "country_priority_matrix_summary.csv")


if __name__ == "__main__":
    main()

# %%
