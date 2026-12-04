#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_multiscale_financial_redistribution.py

Q04f — MULTI-SCALE FINANCIAL REDISTRIBUTION
============================================

PURPOSE
-------
Extend the economic analysis from Africa-wide totals to the geographic
distribution of prospective restoration investment.

The analysis follows three nested policy scales:

    Africa total
        -> allocation among countries
            -> spatial displacement within countries

The key question is:

    Can apparently stable aggregate or national restoration budgets conceal
    substantial redistribution of where investment would be directed?

This script uses the PRIMARY economic portfolio only:

    Pmin = 1 pixel = 6.25 ha
    Primary Verhoeven-based cost mapping from Script 09

It does NOT change the ecological trigger, land-system screen, patch filter,
or cost assumptions. It therefore isolates the geographic redistribution
already embedded in the primary Annual-versus-seasonal portfolios.

REQUIRED INPUT
--------------
09_primary_country_displacement.csv

For each country and season the input contains:

    R = prospective cost retained in both Annual and seasonal portfolios
    L = Annual-only prospective cost
    G = seasonal-only prospective cost

Therefore:

    B_A,c = R_c + L_c
    B_s,c = R_c + G_c
    Delta B_c = G_c - L_c
    D_c = L_c + G_c

where D_c is gross within-country cost-weighted portfolio displacement.

ANALYSES
--------

A. AFRICA-WIDE FINANCIAL CHANGE
   Reconstruct total Annual and seasonal prospective budgets and total
   within-country displacement from the country table.

B. BETWEEN-COUNTRY BUDGET REDISTRIBUTION
   For country c and window w:

       p_c,w = B_c,w / sum_c(B_c,w)

   Country-share redistribution between Annual and season s is:

       TV_country,s = 0.5 * sum_c |p_c,s - p_c,A|

   This is a normalised compositional measure. It answers how much the
   DISTRIBUTION of the continental portfolio among countries changes after
   removing the effect of the different Africa-wide total budget.

   TV = 0 means identical country budget shares.
   TV = 1 means completely non-overlapping country-share distributions.

   For readability it is also reported as percent.

   An "Annual-budget-equivalent" value is additionally reported as:

       TV_country,s * B_A,Africa

   This is only a scale-equivalent representation of the share shift. It is
   NOT actual financial loss, expenditure, or a literal transfer between
   governments.

C. WITHIN-COUNTRY SPATIAL DISPLACEMENT
   For each country:

       Gross displacement % = 100 * (L_c + G_c) / B_A,c

       Annual retention % = 100 * R_c / B_A,c

       Cost-weighted Jaccard = R_c / (R_c + L_c + G_c)

       Financial compensation ratio:
       FCR = 1 - |G_c - L_c| / (G_c + L_c)

   High FCR means Annual-only and seasonal-only prospective costs are similar
   in magnitude, so a small net budget change can conceal large geographic
   turnover.

D. "STABLE BUDGET — UNSTABLE GEOGRAPHY" DIAGNOSTIC
   Primary transparent diagnostic:

       |Delta B_c| / B_A,c <= 10%
       AND
       D_c / B_A,c >= 50%

   These thresholds are NOT ecological or economic laws. Therefore the script
   also produces a threshold-sensitivity table for:

       budget stability thresholds: 5%, 10%, 20%
       displacement thresholds:     50%, 75%, 100%

   Both country counts and the share of Africa's Annual portfolio represented
   by flagged countries are reported.

INTERPRETATION BOUNDARY
-----------------------
The analysis concerns scenario-based PROSPECTIVE direct project-cost
allocation. It does not establish:

  • realised spending;
  • wasted finance;
  • restoration success;
  • social welfare change;
  • benefit-cost ratios;
  • causal effects of restoration.

OUTPUTS
-------
11_multiscale_financial_summary.csv
11_country_financial_redistribution.csv
11_country_share_redistribution_summary.csv
11_stable_budget_unstable_geography.csv
11_stable_budget_unstable_geography_threshold_sensitivity.csv
11_multiscale_financial_identity_audit.csv

Designed for direct execution in Spyder / standard Python.
No argparse is used.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

from pathlib import Path

import numpy as np
import pandas as pd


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

INPUT_COUNTRY_DISPLACEMENT = (
    ECONOMIC_OUTPUT_DIR / "09_primary_country_displacement.csv"
)

# Optional cross-check against Script 09 Africa-wide primary budget summary.
OPTIONAL_BUDGET_SUMMARY = (
    ECONOMIC_OUTPUT_DIR / "09_portfolio_budget_summary.csv"
)

SEASONS = ["Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]



# Primary diagnostic thresholds.
PRIMARY_STABLE_BUDGET_THRESHOLD_PCT = 10.0
PRIMARY_HIGH_DISPLACEMENT_THRESHOLD_PCT = 50.0

# Threshold sensitivity — avoids making the primary diagnostic threshold
# appear uniquely privileged.
BUDGET_STABILITY_THRESHOLDS_PCT = [5.0, 10.0, 20.0]
DISPLACEMENT_THRESHOLDS_PCT = [50.0, 75.0, 100.0]

# Monetary identity tolerance.
USD_TOL = 0.01


# =============================================================================
# REQUIRED COLUMNS
# =============================================================================

REQUIRED_COLUMNS = {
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
}


# =============================================================================
# HELPERS
# =============================================================================

def pct(num, den):
    """Return percentage, NaN when denominator is zero."""
    if den == 0 or pd.isna(den):
        return np.nan
    return 100.0 * num / den


def safe_div(num, den):
    """Return fraction, NaN when denominator is zero."""
    if den == 0 or pd.isna(den):
        return np.nan
    return num / den


def fcr(gain_cost, loss_cost):
    """Financial compensation ratio."""
    gross = gain_cost + loss_cost
    if gross <= 0:
        return np.nan
    return 1.0 - abs(gain_cost - loss_cost) / gross


def validate_input(df):
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            "09_primary_country_displacement.csv is missing required columns:\n"
            + "\n".join(f"  - {c}" for c in sorted(missing))
        )

    bad_seasons = sorted(set(df["season"].dropna()) - set(SEASONS))
    if bad_seasons:
        raise ValueError(
            f"Unexpected season labels in input: {bad_seasons}"
        )

    duplicated = df.duplicated(
        subset=["season", "country_id"],
        keep=False,
    )
    if duplicated.any():
        examples = df.loc[
            duplicated,
            ["season", "country_id", "country"],
        ].head(20)
        raise ValueError(
            "Duplicate season-country rows found.\n"
            f"{examples.to_string(index=False)}"
        )


def make_diagnostic_class(net_abs_pct, displacement_pct):
    """
    Diagnostic categories using the primary 10% / 50% thresholds.
    These are descriptive screening labels only.
    """
    if pd.isna(net_abs_pct) or pd.isna(displacement_pct):
        return "Undefined"

    stable = (
        net_abs_pct
        <= PRIMARY_STABLE_BUDGET_THRESHOLD_PCT
    )
    unstable_geo = (
        displacement_pct
        >= PRIMARY_HIGH_DISPLACEMENT_THRESHOLD_PCT
    )

    if stable and unstable_geo:
        return "Stable budget - unstable geography"
    if (not stable) and unstable_geo:
        return "Budget-sensitive - unstable geography"
    if stable and (not unstable_geo):
        return "Stable budget - lower displacement"
    return "Budget-sensitive - lower displacement"


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 108)
    print("Q04f — MULTI-SCALE FINANCIAL REDISTRIBUTION")
    print("=" * 108)
    print(f"Input: {INPUT_COUNTRY_DISPLACEMENT}")
    print(
        f"Primary portfolio: Pmin={PRIMARY_PMIN} pixels "
        f"({PRIMARY_PMIN_AREA_HA:.1f} ha)"
    )
    print()

    if not INPUT_COUNTRY_DISPLACEMENT.exists():
        raise FileNotFoundError(
            "Required Script-09 country displacement file not found:\n"
            f"{INPUT_COUNTRY_DISPLACEMENT}"
        )

    df = pd.read_csv(INPUT_COUNTRY_DISPLACEMENT)
    validate_input(df)

    # -------------------------------------------------------------------------
    # Reconstruct core country-window quantities from R, L, G.
    # -------------------------------------------------------------------------
    df = df.copy()

    df["annual_budget_usd"] = (
        df["retained_cost_usd_R"]
        + df["annual_only_cost_usd_L"]
    )

    df["season_budget_usd"] = (
        df["retained_cost_usd_R"]
        + df["seasonal_only_cost_usd_G"]
    )

    df["reconstructed_net_change_usd"] = (
        df["seasonal_only_cost_usd_G"]
        - df["annual_only_cost_usd_L"]
    )

    df["reconstructed_gross_displacement_usd"] = (
        df["annual_only_cost_usd_L"]
        + df["seasonal_only_cost_usd_G"]
    )

    df["net_budget_change_pct_annual"] = np.where(
        df["annual_budget_usd"] > 0,
        100.0
        * (
            df["season_budget_usd"]
            - df["annual_budget_usd"]
        )
        / df["annual_budget_usd"],
        np.nan,
    )

    df["abs_net_budget_change_pct_annual"] = (
        df["net_budget_change_pct_annual"].abs()
    )

    df["gross_displacement_pct_annual_budget"] = np.where(
        df["annual_budget_usd"] > 0,
        100.0
        * df["reconstructed_gross_displacement_usd"]
        / df["annual_budget_usd"],
        np.nan,
    )

    df["annual_portfolio_retention_pct"] = np.where(
        df["annual_budget_usd"] > 0,
        100.0
        * df["retained_cost_usd_R"]
        / df["annual_budget_usd"],
        np.nan,
    )

    df["season_portfolio_overlap_pct"] = np.where(
        df["season_budget_usd"] > 0,
        100.0
        * df["retained_cost_usd_R"]
        / df["season_budget_usd"],
        np.nan,
    )

    union_cost = (
        df["retained_cost_usd_R"]
        + df["annual_only_cost_usd_L"]
        + df["seasonal_only_cost_usd_G"]
    )

    df["cost_weighted_jaccard"] = np.where(
        union_cost > 0,
        df["retained_cost_usd_R"] / union_cost,
        np.nan,
    )

    df["reconstructed_fcr"] = [
        fcr(g, l)
        for g, l in zip(
            df["seasonal_only_cost_usd_G"],
            df["annual_only_cost_usd_L"],
        )
    ]

    # -------------------------------------------------------------------------
    # Identity audit at country-season level.
    # -------------------------------------------------------------------------
    df["audit_net_change_error_usd"] = (
        df["net_budget_change_usd_G_minus_L"]
        - df["reconstructed_net_change_usd"]
    )

    df["audit_gross_displacement_error_usd"] = (
        df["gross_portfolio_displacement_usd"]
        - df["reconstructed_gross_displacement_usd"]
    )

    df["audit_fcr_error"] = (
        df["financial_compensation_ratio"]
        - df["reconstructed_fcr"]
    )

    df["audit_net_change_pass"] = (
        df["audit_net_change_error_usd"].abs()
        < USD_TOL
    )

    df["audit_gross_displacement_pass"] = (
        df["audit_gross_displacement_error_usd"].abs()
        < USD_TOL
    )

    df["audit_fcr_pass"] = (
        df["audit_fcr_error"].abs()
        < 1e-12
    ) | (
        df["audit_fcr_error"].isna()
        & df["financial_compensation_ratio"].isna()
        & df["reconstructed_fcr"].isna()
    )

    # -------------------------------------------------------------------------
    # Annual country budget must be invariant across the four season rows.
    # -------------------------------------------------------------------------
    annual_consistency = (
        df.groupby(["country_id", "country"])["annual_budget_usd"]
        .agg(["min", "max"])
        .reset_index()
    )

    annual_consistency["annual_budget_range_usd"] = (
        annual_consistency["max"]
        - annual_consistency["min"]
    )

    annual_consistency["annual_budget_consistent"] = (
        annual_consistency["annual_budget_range_usd"].abs()
        < USD_TOL
    )

    bad_annual = annual_consistency.loc[
        ~annual_consistency["annual_budget_consistent"]
    ]

    if not bad_annual.empty:
        raise RuntimeError(
            "Annual country budgets are not invariant across season rows.\n"
            + bad_annual.head(20).to_string(index=False)
        )

    # -------------------------------------------------------------------------
    # Africa-wide summaries and country budget shares.
    # -------------------------------------------------------------------------
    multiscale_rows = []
    share_summary_rows = []
    country_frames = []

    for season in SEASONS:

        sdf = df.loc[df["season"] == season].copy()

        if sdf.empty:
            raise RuntimeError(
                f"No rows found for season {season}."
            )

        africa_annual_budget = sdf["annual_budget_usd"].sum()
        africa_season_budget = sdf["season_budget_usd"].sum()

        africa_R = sdf["retained_cost_usd_R"].sum()
        africa_L = sdf["annual_only_cost_usd_L"].sum()
        africa_G = sdf["seasonal_only_cost_usd_G"].sum()
        africa_D = africa_L + africa_G

        africa_net = (
            africa_season_budget
            - africa_annual_budget
        )

        # Country share of continental budget in each temporal representation.
        sdf["annual_country_budget_share"] = (
            sdf["annual_budget_usd"]
            / africa_annual_budget
        )

        sdf["season_country_budget_share"] = (
            sdf["season_budget_usd"]
            / africa_season_budget
        )

        sdf["country_budget_share_change"] = (
            sdf["season_country_budget_share"]
            - sdf["annual_country_budget_share"]
        )

        sdf["country_budget_share_change_pp"] = (
            100.0
            * sdf["country_budget_share_change"]
        )

        sdf["abs_country_budget_share_change_pp"] = (
            sdf["country_budget_share_change_pp"].abs()
        )

        # Half the absolute share difference: country contribution to total
        # variation in the continental country-share composition.
        sdf["country_contribution_to_TV_fraction"] = (
            0.5
            * sdf["country_budget_share_change"].abs()
        )

        sdf["country_contribution_to_TV_pct"] = (
            100.0
            * sdf["country_contribution_to_TV_fraction"]
        )

        tv_fraction = (
            0.5
            * sdf["country_budget_share_change"].abs().sum()
        )

        tv_pct = 100.0 * tv_fraction

        annual_budget_equivalent_usd = (
            tv_fraction
            * africa_annual_budget
        )

        # Diagnostic classification.
        sdf["diagnostic_class"] = [
            make_diagnostic_class(n, d)
            for n, d in zip(
                sdf["abs_net_budget_change_pct_annual"],
                sdf["gross_displacement_pct_annual_budget"],
            )
        ]

        sdf["stable_budget_10pct"] = (
            sdf["abs_net_budget_change_pct_annual"]
            <= PRIMARY_STABLE_BUDGET_THRESHOLD_PCT
        )

        sdf["high_displacement_50pct"] = (
            sdf["gross_displacement_pct_annual_budget"]
            >= PRIMARY_HIGH_DISPLACEMENT_THRESHOLD_PCT
        )

        sdf["stable_budget_unstable_geography_primary"] = (
            sdf["stable_budget_10pct"]
            & sdf["high_displacement_50pct"]
        )

        # Rankings within season.
        sdf["rank_abs_budget_share_change"] = (
            sdf["abs_country_budget_share_change_pp"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )

        sdf["rank_gross_displacement_usd"] = (
            sdf["reconstructed_gross_displacement_usd"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )

        sdf["rank_gross_displacement_pct"] = (
            sdf["gross_displacement_pct_annual_budget"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )

        sdf["rank_abs_net_budget_change_pct"] = (
            sdf["abs_net_budget_change_pct_annual"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )

        # How much of Africa's Annual portfolio sits in primary flagged countries?
        flagged = sdf.loc[
            sdf["stable_budget_unstable_geography_primary"]
        ]

        flagged_annual_budget = flagged["annual_budget_usd"].sum()

        n_increase = int(
            (sdf["net_budget_change_pct_annual"] > 0).sum()
        )
        n_decrease = int(
            (sdf["net_budget_change_pct_annual"] < 0).sum()
        )
        n_near_zero = int(
            np.isclose(
                sdf["net_budget_change_pct_annual"],
                0.0,
                atol=1e-12,
            ).sum()
        )

        multiscale_rows.append({
            "pmin_pixels": PRIMARY_PMIN,
            "pmin_area_ha": PRIMARY_PMIN_AREA_HA,
            "season": season,
            "n_countries": len(sdf),
            "africa_annual_budget_usd": africa_annual_budget,
            "africa_season_budget_usd": africa_season_budget,
            "africa_net_budget_change_usd": africa_net,
            "africa_net_budget_change_pct": pct(
                africa_net,
                africa_annual_budget,
            ),
            "africa_retained_cost_usd_R": africa_R,
            "africa_annual_only_cost_usd_L": africa_L,
            "africa_seasonal_only_cost_usd_G": africa_G,
            "africa_gross_within_country_displacement_usd": africa_D,
            "africa_gross_within_country_displacement_pct_annual_budget": pct(
                africa_D,
                africa_annual_budget,
            ),
            "africa_cost_weighted_annual_retention_pct": pct(
                africa_R,
                africa_annual_budget,
            ),
            "africa_financial_compensation_ratio": fcr(
                africa_G,
                africa_L,
            ),
            "between_country_budget_share_TV_fraction": tv_fraction,
            "between_country_budget_share_TV_pct": tv_pct,
            "annual_budget_equivalent_of_country_share_redistribution_usd": (
                annual_budget_equivalent_usd
            ),
            "annual_budget_equivalent_of_country_share_redistribution_usd_billions": (
                annual_budget_equivalent_usd / 1e9
            ),
            "n_countries_net_budget_increase": n_increase,
            "n_countries_net_budget_decrease": n_decrease,
            "n_countries_near_zero_net_change": n_near_zero,
            "n_primary_stable_budget_unstable_geography": len(flagged),
            "annual_budget_usd_in_primary_flagged_countries": (
                flagged_annual_budget
            ),
            "pct_africa_annual_budget_in_primary_flagged_countries": pct(
                flagged_annual_budget,
                africa_annual_budget,
            ),
        })

        share_summary_rows.append({
            "season": season,
            "between_country_budget_share_TV_fraction": tv_fraction,
            "between_country_budget_share_TV_pct": tv_pct,
            "annual_budget_equivalent_of_country_share_redistribution_usd": (
                annual_budget_equivalent_usd
            ),
            "annual_budget_equivalent_of_country_share_redistribution_usd_billions": (
                annual_budget_equivalent_usd / 1e9
            ),
            "largest_absolute_country_share_change_pp": (
                sdf["abs_country_budget_share_change_pp"].max()
            ),
            "country_with_largest_absolute_share_change": (
                sdf.loc[
                    sdf["abs_country_budget_share_change_pp"].idxmax(),
                    "country"
                ]
            ),
            "largest_country_share_gain_pp": (
                sdf["country_budget_share_change_pp"].max()
            ),
            "country_with_largest_share_gain": (
                sdf.loc[
                    sdf["country_budget_share_change_pp"].idxmax(),
                    "country"
                ]
            ),
            "largest_country_share_loss_pp": (
                sdf["country_budget_share_change_pp"].min()
            ),
            "country_with_largest_share_loss": (
                sdf.loc[
                    sdf["country_budget_share_change_pp"].idxmin(),
                    "country"
                ]
            ),
        })

        country_frames.append(sdf)

    country_out = pd.concat(
        country_frames,
        ignore_index=True,
    )

    multiscale = pd.DataFrame(multiscale_rows)
    share_summary = pd.DataFrame(share_summary_rows)

    # -------------------------------------------------------------------------
    # Stable-budget / unstable-geography threshold sensitivity.
    # -------------------------------------------------------------------------
    threshold_rows = []

    for season in SEASONS:

        sdf = country_out.loc[
            country_out["season"] == season
        ].copy()

        africa_annual_budget = sdf["annual_budget_usd"].sum()

        for budget_thr in BUDGET_STABILITY_THRESHOLDS_PCT:
            for displacement_thr in DISPLACEMENT_THRESHOLDS_PCT:

                flag = (
                    (
                        sdf["abs_net_budget_change_pct_annual"]
                        <= budget_thr
                    )
                    & (
                        sdf["gross_displacement_pct_annual_budget"]
                        >= displacement_thr
                    )
                )

                fdf = sdf.loc[flag]

                flagged_annual_budget = (
                    fdf["annual_budget_usd"].sum()
                )

                threshold_rows.append({
                    "season": season,
                    "budget_stability_threshold_abs_net_change_pct": (
                        budget_thr
                    ),
                    "gross_displacement_threshold_pct_annual_budget": (
                        displacement_thr
                    ),
                    "n_countries_flagged": len(fdf),
                    "pct_countries_flagged": pct(
                        len(fdf),
                        len(sdf),
                    ),
                    "annual_budget_usd_in_flagged_countries": (
                        flagged_annual_budget
                    ),
                    "pct_africa_annual_budget_in_flagged_countries": pct(
                        flagged_annual_budget,
                        africa_annual_budget,
                    ),
                    "sum_gross_displacement_usd_in_flagged_countries": (
                        fdf[
                            "reconstructed_gross_displacement_usd"
                        ].sum()
                    ),
                    "median_abs_net_budget_change_pct_flagged": (
                        fdf[
                            "abs_net_budget_change_pct_annual"
                        ].median()
                        if len(fdf) > 0
                        else np.nan
                    ),
                    "median_gross_displacement_pct_flagged": (
                        fdf[
                            "gross_displacement_pct_annual_budget"
                        ].median()
                        if len(fdf) > 0
                        else np.nan
                    ),
                })

    threshold_sensitivity = pd.DataFrame(
        threshold_rows
    )

    # -------------------------------------------------------------------------
    # Primary stable-budget / unstable-geography cases only.
    # -------------------------------------------------------------------------
    stable_unstable = country_out.loc[
        country_out[
            "stable_budget_unstable_geography_primary"
        ]
    ].copy()

    stable_unstable = stable_unstable.sort_values(
        [
            "season",
            "reconstructed_gross_displacement_usd",
        ],
        ascending=[True, False],
    )

    # -------------------------------------------------------------------------
    # Optional Script-09 Africa-wide budget cross-check.
    # -------------------------------------------------------------------------
    optional_budget_checks = []

    if OPTIONAL_BUDGET_SUMMARY.exists():

        b = pd.read_csv(OPTIONAL_BUDGET_SUMMARY)

        required_optional = {
            "pmin_pixels",
            "window",
            "prospective_project_cost_2024_usd",
        }

        if required_optional.issubset(b.columns):

            b = b.loc[
                b["pmin_pixels"] == PRIMARY_PMIN
            ].copy()

            budget_lookup = dict(
                zip(
                    b["window"],
                    b["prospective_project_cost_2024_usd"],
                )
            )

            for season in SEASONS:

                mrow = multiscale.loc[
                    multiscale["season"] == season
                ].iloc[0]

                annual_expected = budget_lookup.get(
                    "Annual",
                    np.nan,
                )

                season_expected = budget_lookup.get(
                    season,
                    np.nan,
                )

                annual_error = (
                    mrow["africa_annual_budget_usd"]
                    - annual_expected
                )

                season_error = (
                    mrow["africa_season_budget_usd"]
                    - season_expected
                )

                optional_budget_checks.append({
                    "season": season,
                    "check_type": "Script09_budget_summary",
                    "annual_reconstructed_usd": (
                        mrow["africa_annual_budget_usd"]
                    ),
                    "annual_expected_usd": annual_expected,
                    "annual_error_usd": annual_error,
                    "annual_pass_under_1cent": (
                        abs(annual_error) < USD_TOL
                    ),
                    "season_reconstructed_usd": (
                        mrow["africa_season_budget_usd"]
                    ),
                    "season_expected_usd": season_expected,
                    "season_error_usd": season_error,
                    "season_pass_under_1cent": (
                        abs(season_error) < USD_TOL
                    ),
                })

    # -------------------------------------------------------------------------
    # Main audit output.
    # -------------------------------------------------------------------------
    identity_audit = country_out[
        [
            "season",
            "country_id",
            "country",
            "audit_net_change_error_usd",
            "audit_gross_displacement_error_usd",
            "audit_fcr_error",
            "audit_net_change_pass",
            "audit_gross_displacement_pass",
            "audit_fcr_pass",
        ]
    ].copy()

    if optional_budget_checks:
        optional_checks_df = pd.DataFrame(
            optional_budget_checks
        )
    else:
        optional_checks_df = pd.DataFrame()

    # -------------------------------------------------------------------------
    # Reorder country output for interpretation.
    # -------------------------------------------------------------------------
    country_columns = [
        "season",
        "country_id",
        "country",
        "annual_budget_usd",
        "season_budget_usd",
        "reconstructed_net_change_usd",
        "net_budget_change_pct_annual",
        "abs_net_budget_change_pct_annual",
        "annual_country_budget_share",
        "season_country_budget_share",
        "country_budget_share_change_pp",
        "abs_country_budget_share_change_pp",
        "country_contribution_to_TV_pct",
        "retained_cost_usd_R",
        "annual_only_cost_usd_L",
        "seasonal_only_cost_usd_G",
        "reconstructed_gross_displacement_usd",
        "gross_displacement_pct_annual_budget",
        "annual_portfolio_retention_pct",
        "season_portfolio_overlap_pct",
        "cost_weighted_jaccard",
        "reconstructed_fcr",
        "diagnostic_class",
        "stable_budget_10pct",
        "high_displacement_50pct",
        "stable_budget_unstable_geography_primary",
        "rank_abs_budget_share_change",
        "rank_gross_displacement_usd",
        "rank_gross_displacement_pct",
        "rank_abs_net_budget_change_pct",
    ]

    country_output = country_out[
        country_columns
    ].copy()

    # -------------------------------------------------------------------------
    # Write outputs.
    # -------------------------------------------------------------------------
    out_multiscale = (
        ECONOMIC_OUTPUT_DIR
        / "11_multiscale_financial_summary.csv"
    )

    out_country = (
        ECONOMIC_OUTPUT_DIR
        / "11_country_financial_redistribution.csv"
    )

    out_share = (
        ECONOMIC_OUTPUT_DIR
        / "11_country_share_redistribution_summary.csv"
    )

    out_stable_unstable = (
        ECONOMIC_OUTPUT_DIR
        / "11_stable_budget_unstable_geography.csv"
    )

    out_threshold = (
        ECONOMIC_OUTPUT_DIR
        / "11_stable_budget_unstable_geography_threshold_sensitivity.csv"
    )

    out_audit = (
        ECONOMIC_OUTPUT_DIR
        / "11_multiscale_financial_identity_audit.csv"
    )

    multiscale.to_csv(
        out_multiscale,
        index=False,
    )

    country_output.to_csv(
        out_country,
        index=False,
    )

    share_summary.to_csv(
        out_share,
        index=False,
    )

    stable_unstable[
        country_columns
    ].to_csv(
        out_stable_unstable,
        index=False,
    )

    threshold_sensitivity.to_csv(
        out_threshold,
        index=False,
    )

    identity_audit.to_csv(
        out_audit,
        index=False,
    )

    if not optional_checks_df.empty:
        out_optional = (
            ECONOMIC_OUTPUT_DIR
            / "11_script09_budget_crosscheck.csv"
        )
        optional_checks_df.to_csv(
            out_optional,
            index=False,
        )
    else:
        out_optional = None

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------
    failed_country_audits = identity_audit.loc[
        ~(
            identity_audit["audit_net_change_pass"]
            & identity_audit["audit_gross_displacement_pass"]
            & identity_audit["audit_fcr_pass"]
        )
    ]

    if not failed_country_audits.empty:
        print()
        print("FAILED COUNTRY-LEVEL ACCOUNTING AUDITS:")
        print(
            failed_country_audits.head(20).to_string(
                index=False
            )
        )
        raise RuntimeError(
            f"{len(failed_country_audits)} country-season accounting "
            "checks failed."
        )

    if not optional_checks_df.empty:

        optional_failed = optional_checks_df.loc[
            ~(
                optional_checks_df["annual_pass_under_1cent"]
                & optional_checks_df["season_pass_under_1cent"]
            )
        ]

        if not optional_failed.empty:
            print()
            print("SCRIPT-09 AFRICA BUDGET CROSS-CHECK FAILED:")
            print(
                optional_failed.to_string(
                    index=False
                )
            )
            raise RuntimeError(
                "Reconstructed country budgets do not reproduce "
                "Script-09 Africa totals."
            )

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------
    print()
    print("=" * 108)
    print("PRIMARY MULTI-SCALE RESULTS")
    print("=" * 108)

    for _, row in multiscale.iterrows():
        print()
        print(row["season"])
        print(
            f"  Africa budget change: "
            f"{row['africa_net_budget_change_pct']:+.2f}%"
        )
        print(
            f"  Between-country budget-share TV: "
            f"{row['between_country_budget_share_TV_pct']:.2f}%"
        )
        print(
            f"  Within-country gross displacement: "
            f"{row['africa_gross_within_country_displacement_pct_annual_budget']:.2f}% "
            f"of Annual portfolio"
        )
        print(
            f"  Annual investment retained in same pixels: "
            f"{row['africa_cost_weighted_annual_retention_pct']:.2f}%"
        )
        print(
            f"  Stable-budget / unstable-geography countries "
            f"(<=10% net change; >=50% displacement): "
            f"{int(row['n_primary_stable_budget_unstable_geography'])}"
        )
        print(
            f"  These countries represent "
            f"{row['pct_africa_annual_budget_in_primary_flagged_countries']:.2f}% "
            f"of Africa Annual portfolio"
        )

    print()
    print("=" * 108)
    print("SCRIPT 11 COMPLETE — MULTI-SCALE FINANCIAL REDISTRIBUTION")
    print("=" * 108)
    print(f"Multi-scale summary:       {out_multiscale}")
    print(f"Country evidence:          {out_country}")
    print(f"Country-share summary:     {out_share}")
    print(f"Stable/unstable cases:     {out_stable_unstable}")
    print(f"Threshold sensitivity:     {out_threshold}")
    print(f"Identity audit:            {out_audit}")
    if out_optional is not None:
        print(f"Script-09 budget check:    {out_optional}")

    print()
    print("STATUS: PASS")
    print()
    print(
        "Primary interpretation target: distinguish Africa-wide budget change, "
        "redistribution among countries, and spatial displacement within "
        "countries. A stable national budget should not be interpreted as "
        "stable investment geography."
    )


if __name__ == "__main__":
    main()

# %%
