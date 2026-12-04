#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_build_economic_eligibility.py

Q04 ECONOMIC EXTENSION — PRIMARY STP RESTORATION-ELIGIBILITY FUNNEL
==================================================================

QUESTION-LED ROLE
-----------------
Conceptual Step 1 has already fixed the primary economic decision rule:

    Convergent degradation
        = State == 1 (Poor)
        AND Trend == 1 (strict confirmed degradation)
        AND Performance in {1, 2} (loss tail)

The primary economic scenario then restricts this diagnosis to:
    1 = Cropland
    4 = Tree cover
    5 = Shrubland
    6 = Grassland

and finally to the STATIC land-system screen produced by Script 06:
    stable selected LULC only.

Q04a
----
How much of the Annual and seasonal convergent-degradation footprint survives
each economic eligibility screen?

This script deliberately STOPS BEFORE:
  • connected-component / minimum patch-size filtering;
  • restoration cost assignment;
  • Trend-only sensitivity;
  • monetary portfolio analysis.

That preserves the question-led sequence:
    diagnostic evidence
        -> land-system eligibility
        -> land-system stability
        -> spatial project feasibility
        -> economic valuation.

OUTPUTS
-------
1. 07_economic_eligibility_funnel.csv
   Window-level attrition through:
      joint valid STP
      convergent degradation
      selected current LULC
      stable selected LULC

2. 07_economic_eligibility_by_lulc.csv
   Eligible pixels/area by current LULC and window.

3. 07_economic_eligibility_window_comparison.csv
   Annual-versus-season eligible-area differences before patch filtering.

4. One raster per observation window:
      07_eligible_STP_Annual.tif
      07_eligible_STP_JanMar.tif
      07_eligible_STP_AprJun.tif
      07_eligible_STP_JulSep.tif
      07_eligible_STP_OctDec.tif

   Raster values:
      0 = not economically eligible
      1 = eligible Cropland
      4 = eligible Tree cover
      5 = eligible Shrubland
      6 = eligible Grassland

IMPORTANT
---------
• Annual is a reference observation window, not ecological truth.
• "Eligible" means eligible under the DEFINED SCENARIO, not proven restoration
  need or intervention priority.
• No resampling is performed.
• Current LULC and the 10-year stability screen are held IDENTICAL across all
  five observation windows. Only the STP diagnostic window changes.

DESIGNED FOR:
Direct execution in Spyder / standard Python. No argparse is used.
Uses exact input product basenames and the Q03 joint common domain before economic screening.
Edit the CONFIG block if your folders/names differ.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import csv
import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio


# =============================================================================
# CONFIG
# =============================================================================

PRODUCTION_ROOT = Path(
    workspace_path('Produc_metrics')
)

STATE_DIR = Path(workspace_path('Codes/Africa/STATE_3year_Consensus'))
TREND_DIR = PRODUCTION_ROOT / "TREND"
PERFORMANCE_DIR = PRODUCTION_ROOT / "PEFORM"

ECONOMIC_OUTPUT_DIR = Path(
    workspace_path('analysis/outputs/economic')
)

LULC_MANIFEST = ECONOMIC_OUTPUT_DIR / "05_lulc_manifest.csv"
STABLE_ECONOMIC_LULC = ECONOMIC_OUTPUT_DIR / "06_stable_economic_lulc.tif"

# IMPORTANT FOR CONTINUITY WITH Q03
# ---------------------------------
# Q04 is an economic extension of the Q03 convergent-degradation diagnosis.
# Therefore the primary analysis should inherit the SAME joint common domain
# used by Q03 (State ∩ Trend ∩ Performance ∩ valid LULC ∩ country ∩ ecoregion)
# before adding the new economic screens.
#
# If you know the exact raster path, set it here:
##COMMON_DOMAIN_TIF = None
# Example:
COMMON_DOMAIN_TIF = Path(
    workspace_path('analysis/outputs/common_domains/01_common_domain_joint_EA250m.tif')
)

# When COMMON_DOMAIN_TIF is None, the script searches recursively under this
# root for likely joint/common-domain TIFFs and proceeds only if exactly one
# candidate is found.
COMMON_DOMAIN_SEARCH_ROOT = Path(
    workspace_path('analysis')
)

PIXEL_AREA_HA = 6.25

SELECTED_LULC = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}

VALID_STATE = set(range(1,8))
VALID_TREND = {1, 2, 3}
VALID_PERFORMANCE = {1, 2, 3, 4, 5}

# Exact production window tags used by the validated State / Trend / Performance
# pipeline. These are the same tags used in the previous Q01-Q03 analyses.
WINDOWS = ["Annual", "Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]

# Deterministic expected production basenames.
# The script searches recursively under each metric root for these EXACT basenames.
# It does not use fuzzy token matching and does not guess between auxiliary rasters.
EXPECTED_BASENAMES = {
    "State": {
        w: f"State3yr_Recent_2020_2022_ecological_parametric_{w}_EA250m.tif"
        for w in WINDOWS
    },
    "Trend": {
        w: f"TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{w}_EA250m.tif"
        for w in WINDOWS
    },
    "Performance": {
        w: f"PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{w}_EA250m.tif"
        for w in WINDOWS
    },
}


# =============================================================================
# HELPERS
# =============================================================================

def all_tifs(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"Metric folder not found:\n{folder}")
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )


def resolve_exact_metric_files(folder: Path, metric_name: str):
    """
    Resolve the five validated production rasters by exact basename.

    This deliberately avoids fuzzy discovery because the production directories
    contain auxiliary products (slopes, p-values, MK/NW layers, etc.).

    A basename may live in any subfolder under the metric root, but there must
    be exactly one exact-basename match.
    """
    files = all_tifs(folder)

    by_name = {}
    for p in files:
        by_name.setdefault(p.name.lower(), []).append(p)

    resolved = {}
    problems = []

    print()
    print(f"{metric_name} exact production-file resolution:")
    print(f"  Root: {folder}")

    for window in WINDOWS:
        expected = EXPECTED_BASENAMES[metric_name][window]
        matches = by_name.get(expected.lower(), [])

        print(f"  {window}: {len(matches)} exact match(es)")
        print(f"      expected basename: {expected}")

        for p in matches:
            print(f"      {p}")

        if len(matches) == 1:
            resolved[window] = matches[0]
        else:
            problems.append((window, expected, matches))

    if problems:
        print()
        print(f"[STOP] Exact {metric_name} production-file resolution failed.")
        print("No auxiliary raster has been substituted and nothing has been guessed.")
        print()
        print("Unresolved expected basenames:")
        for window, expected, matches in problems:
            print(f"  {window}: {expected}  | matches={len(matches)}")

        # Give a concise diagnostic listing of likely final categorical products.
        likely = []
        for p in files:
            nm = p.name.lower()
            if metric_name == "State":
                if "state_2022" in nm and "ecological_parametric" in nm:
                    likely.append(p)
            elif metric_name == "Trend":
                if "trenddirection3class_pmknw" in nm:
                    likely.append(p)
            elif metric_name == "Performance":
                if "performance_class_5bin" in nm:
                    likely.append(p)

        if likely:
            print()
            print("Likely categorical products actually present:")
            for p in likely[:100]:
                print(f"  {p}")

        raise RuntimeError(
            f"Resolve exact {metric_name} production filenames before proceeding."
        )

    return resolved


def resolve_common_domain():
    """
    Resolve the Q03 joint common-domain raster.

    This is intentionally conservative. It does not silently redefine the
    economic condition space if no prior common-domain raster can be found.
    """
    if COMMON_DOMAIN_TIF is not None:
        path = Path(COMMON_DOMAIN_TIF)
        if not path.exists():
            raise FileNotFoundError(
                f"Configured COMMON_DOMAIN_TIF does not exist:\n{path}"
            )
        print()
        print("Q03 common domain:")
        print(f"  explicit path: {path}")
        return path

    root = COMMON_DOMAIN_SEARCH_ROOT
    if not root.exists():
        raise FileNotFoundError(
            f"COMMON_DOMAIN_SEARCH_ROOT does not exist:\n{root}"
        )

    candidates = []
    for p in root.rglob("*"):
        if not (p.is_file() and p.suffix.lower() in {".tif", ".tiff"}):
            continue

        # Do not accidentally use a Q04 output as the inherited Q03 domain.
        lower_path = str(p).lower()
        if "economic" in lower_path or "q04" in lower_path:
            continue

        nm = p.stem.lower().replace("-", "_").replace(" ", "_")

        score = 0
        if "joint" in nm and "domain" in nm:
            score += 4
        if "common" in nm and "domain" in nm:
            score += 4
        if "joint" in nm and "mask" in nm:
            score += 2
        if "common" in nm and "mask" in nm:
            score += 2
        if "stp" in nm:
            score += 1

        if score >= 4:
            candidates.append((score, p))

    candidates.sort(key=lambda x: (-x[0], str(x[1]).lower()))

    print()
    print("Q03 common-domain discovery:")
    print(f"  Search root: {root}")
    print(f"  Candidate(s): {len(candidates)}")

    for score, p in candidates:
        print(f"    score={score} | {p}")

    if len(candidates) != 1:
        print()
        print("[STOP] The inherited Q03 joint common domain is not uniquely resolved.")
        print(
            "Set COMMON_DOMAIN_TIF in the CONFIG block to the exact raster "
            "created/used by the earlier common-domain analysis."
        )
        raise RuntimeError(
            "Q03 common-domain raster must be resolved before Q04 proceeds."
        )

    return candidates[0][1]


def read_lulc_manifest_end_year(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"LULC manifest not found:\n{path}")

    records = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            records.append((int(row["year"]), Path(row["path"])))

    if not records:
        raise ValueError("LULC manifest is empty.")

    records.sort(key=lambda x: x[0])
    year, raster_path = records[-1]

    if not raster_path.exists():
        raise FileNotFoundError(
            f"End-year LULC raster not found ({year}):\n{raster_path}"
        )

    return year, raster_path


def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def valid_categorical(arr, nodata, allowed):
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    valid &= np.isin(arr, list(allowed))
    return valid


def pct(numerator, denominator):
    if denominator == 0:
        return np.nan
    return 100.0 * numerator / denominator


# =============================================================================
# MAIN
# =============================================================================

def main():

    ECONOMIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("Q04a — PRIMARY STP ECONOMIC ELIGIBILITY FUNNEL")
    print("=" * 96)
    print()
    print("Primary diagnostic:")
    print("  State = 1 (Poor)")
    print("  Trend = 1 (strict confirmed degradation)")
    print("  Performance in {1,2} (loss tail)")
    print()
    print(f"Selected economic LULCs: {SELECTED_LULC}")
    print("Stable-LULC screen: Script 06 status == 1")
    print("Patch-size filtering: NOT YET APPLIED")
    print("Restoration costs:     NOT YET APPLIED")

    # -------------------------------------------------------------------------
    # Resolve metric rasters
    # -------------------------------------------------------------------------
    state_files = resolve_exact_metric_files(
        STATE_DIR,
        "State",
    )

    trend_files = resolve_exact_metric_files(
        TREND_DIR,
        "Trend",
    )

    perf_files = resolve_exact_metric_files(
        PERFORMANCE_DIR,
        "Performance",
    )

    common_domain_path = resolve_common_domain()

    end_lulc_year, end_lulc_path = read_lulc_manifest_end_year(
        LULC_MANIFEST
    )

    if not STABLE_ECONOMIC_LULC.exists():
        raise FileNotFoundError(
            f"Stable economic LULC raster not found:\n"
            f"{STABLE_ECONOMIC_LULC}"
        )

    print()
    print(f"Inherited Q03 common domain: {common_domain_path}")
    print(f"Static current LULC: {end_lulc_year} | {end_lulc_path}")
    print(f"Static stability mask: {STABLE_ECONOMIC_LULC}")

    # -------------------------------------------------------------------------
    # Process each window independently but against IDENTICAL LULC screens.
    # -------------------------------------------------------------------------
    funnel_rows = []
    lulc_rows = []

    window_stats = {}

    for window in WINDOWS:

        print()
        print("-" * 96)
        print(f"WINDOW: {window}")
        print("-" * 96)

        state_path = state_files[window]
        trend_path = trend_files[window]
        perf_path = perf_files[window]

        out_raster = (
            ECONOMIC_OUTPUT_DIR
            / f"07_eligible_STP_{window}.tif"
        )

        with ExitStack() as stack:

            state = stack.enter_context(rasterio.open(state_path))
            trend = stack.enter_context(rasterio.open(trend_path))
            perf = stack.enter_context(rasterio.open(perf_path))
            lulc = stack.enter_context(rasterio.open(end_lulc_path))
            stable = stack.enter_context(
                rasterio.open(STABLE_ECONOMIC_LULC)
            )
            domain = stack.enter_context(
                rasterio.open(common_domain_path)
            )

            ref = state

            for label, ds in [
                ("Trend", trend),
                ("Performance", perf),
                (f"LULC {end_lulc_year}", lulc),
                ("Stable economic LULC", stable),
                ("Inherited Q03 common domain", domain),
            ]:
                if not same_grid(ref, ds):
                    raise ValueError(
                        f"{window}: grid mismatch for {label}."
                    )

            profile = ref.profile.copy()
            profile.update(
                dtype="uint8",
                count=1,
                nodata=0,
                compress="DEFLATE",
                predictor=2,
                BIGTIFF="IF_SAFER",
            )

            dst = stack.enter_context(
                rasterio.open(out_raster, "w", **profile)
            )

            joint_valid_n = 0
            focal_stp_n = 0
            selected_lulc_n = 0
            stable_selected_n = 0

            by_lulc = defaultdict(int)

            unexpected_state = 0
            unexpected_trend = 0
            unexpected_perf = 0
            stable_code_mismatch = 0

            nblocks = 0

            for _, block_window in ref.block_windows(1):

                nblocks += 1

                s = state.read(1, window=block_window)
                t = trend.read(1, window=block_window)
                p = perf.read(1, window=block_window)
                lc = lulc.read(1, window=block_window)
                slc = stable.read(1, window=block_window)
                dm = domain.read(1, window=block_window)

                # -------------------------------------------------------------
                # Validity
                # -------------------------------------------------------------
                s_base_valid = np.isfinite(s)
                if state.nodata is not None:
                    s_base_valid &= s != state.nodata
                t_base_valid = np.isfinite(t)
                if trend.nodata is not None:
                    t_base_valid &= t != trend.nodata
                p_base_valid = np.isfinite(p)
                if perf.nodata is not None:
                    p_base_valid &= p != perf.nodata

                unexpected_state += int(
                    (
                        s_base_valid
                        & ~np.isin(s, list(VALID_STATE))
                    ).sum()
                )
                unexpected_trend += int(
                    (
                        t_base_valid
                        & ~np.isin(t, list(VALID_TREND))
                    ).sum()
                )
                unexpected_perf += int(
                    (
                        p_base_valid
                        & ~np.isin(p, list(VALID_PERFORMANCE))
                    ).sum()
                )

                sv = valid_categorical(
                    s, state.nodata, VALID_STATE
                )
                tv = valid_categorical(
                    t, trend.nodata, VALID_TREND
                )
                pv = valid_categorical(
                    p, perf.nodata, VALID_PERFORMANCE
                )

                domain_valid = np.isfinite(dm)
                if domain.nodata is not None:
                    domain_valid &= dm != domain.nodata
                domain_mask = domain_valid & (dm > 0)

                # Q04 inherits the Q03 condition space first, then adds the
                # new economic screens.
                joint = domain_mask & sv & tv & pv
                joint_valid_n += int(joint.sum())

                # -------------------------------------------------------------
                # STP convergent degradation
                # -------------------------------------------------------------
                focal = (
                    joint
                    & (s == 1)
                    & (t == 1)
                    & np.isin(p, [1, 2])
                )
                focal_stp_n += int(focal.sum())

                # -------------------------------------------------------------
                # Current LULC selection
                # -------------------------------------------------------------
                selected_current = np.isin(
                    lc,
                    list(SELECTED_LULC)
                )

                selected = focal & selected_current
                selected_lulc_n += int(selected.sum())

                # -------------------------------------------------------------
                # Stable selected-LULC screen from Script 06
                #
                # slc is 1/4/5/6 only where stable and selected;
                # otherwise 0.
                # -------------------------------------------------------------
                stable_selected = (
                    selected
                    & np.isin(slc, list(SELECTED_LULC))
                )

                # Cross-check that the stable-screen code agrees with the
                # current/end-year LULC class wherever it is used.
                mismatch = (
                    stable_selected
                    & (slc != lc)
                )
                stable_code_mismatch += int(mismatch.sum())

                stable_selected_n += int(
                    stable_selected.sum()
                )

                out = np.zeros(
                    lc.shape,
                    dtype=np.uint8,
                )

                out[stable_selected] = lc[
                    stable_selected
                ].astype(np.uint8)

                dst.write(
                    out,
                    1,
                    window=block_window,
                )

                for code in SELECTED_LULC:
                    n = int(
                        (
                            stable_selected
                            & (lc == code)
                        ).sum()
                    )
                    by_lulc[code] += n

                if nblocks % 250 == 0:
                    print(
                        f"Processed {nblocks:,} blocks"
                    )

        # ---------------------------------------------------------------------
        # Window-level integrity checks
        # ---------------------------------------------------------------------
        unexpected_total = (
            unexpected_state
            + unexpected_trend
            + unexpected_perf
        )

        if unexpected_total > 0:
            raise ValueError(
                f"{window}: unexpected valid categorical codes found. "
                f"State={unexpected_state:,}, "
                f"Trend={unexpected_trend:,}, "
                f"Performance={unexpected_perf:,}. "
                "Do not use outputs until resolved."
            )

        if stable_code_mismatch > 0:
            raise ValueError(
                f"{window}: {stable_code_mismatch:,} pixels have a "
                "stable-LULC code that disagrees with current LULC."
            )

        # Funnel rows
        stages = [
            (
                "Joint valid STP domain",
                joint_valid_n,
                joint_valid_n,
                joint_valid_n,
            ),
            (
                "Convergent degradation STP",
                focal_stp_n,
                joint_valid_n,
                focal_stp_n,
            ),
            (
                "STP + selected current LULC",
                selected_lulc_n,
                focal_stp_n,
                focal_stp_n,
            ),
            (
                "STP + selected LULC + stable 10-year land system",
                stable_selected_n,
                selected_lulc_n,
                focal_stp_n,
            ),
        ]

        previous_n = None
        for stage_index, (
            stage_name,
            n,
            stage_denominator,
            focal_denominator,
        ) in enumerate(stages, start=1):

            if stage_index == 1:
                retained_prev = 100.0
            else:
                retained_prev = pct(
                    n,
                    previous_n,
                )

            funnel_rows.append([
                window,
                stage_index,
                stage_name,
                n,
                n * PIXEL_AREA_HA,
                pct(n, joint_valid_n),
                retained_prev,
                (
                    np.nan
                    if stage_index == 1
                    else (
                        pct(n, focal_stp_n)
                        if focal_stp_n > 0
                        else np.nan
                    )
                ),
            ])

            previous_n = n

        for code, label in SELECTED_LULC.items():

            n = by_lulc[code]

            lulc_rows.append([
                window,
                code,
                label,
                n,
                n * PIXEL_AREA_HA,
                pct(n, stable_selected_n),
                pct(n, focal_stp_n),
            ])

        window_stats[window] = {
            "joint_valid_pixels": joint_valid_n,
            "focal_stp_pixels": focal_stp_n,
            "selected_lulc_pixels": selected_lulc_n,
            "eligible_pixels": stable_selected_n,
            "eligible_area_ha": stable_selected_n * PIXEL_AREA_HA,
            "out_raster": str(out_raster),
        }

        print()
        print(f"{window} summary")
        print(
            f"  Joint valid STP:       "
            f"{joint_valid_n:,} px | "
            f"{joint_valid_n * PIXEL_AREA_HA:,.2f} ha"
        )
        print(
            f"  Convergent degradation:"
            f" {focal_stp_n:,} px | "
            f"{focal_stp_n * PIXEL_AREA_HA:,.2f} ha"
        )
        print(
            f"  + selected LULC:       "
            f"{selected_lulc_n:,} px | "
            f"{selected_lulc_n * PIXEL_AREA_HA:,.2f} ha"
        )
        print(
            f"  + stable land system:  "
            f"{stable_selected_n:,} px | "
            f"{stable_selected_n * PIXEL_AREA_HA:,.2f} ha"
        )
        print(f"  Output: {out_raster}")

    # =========================================================================
    # WRITE OUTPUT TABLES
    # =========================================================================

    out_funnel = (
        ECONOMIC_OUTPUT_DIR
        / "07_economic_eligibility_funnel.csv"
    )

    with out_funnel.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "window",
            "stage_order",
            "stage",
            "pixels",
            "area_ha",
            "pct_of_joint_valid_stp_domain",
            "pct_retained_from_previous_stage",
            "pct_of_convergent_degradation_stp",
        ])

        w.writerows(funnel_rows)

    out_by_lulc = (
        ECONOMIC_OUTPUT_DIR
        / "07_economic_eligibility_by_lulc.csv"
    )

    with out_by_lulc.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "window",
            "lulc_code",
            "lulc_label",
            "eligible_pixels",
            "eligible_area_ha",
            "pct_of_window_eligible_area",
            "pct_of_window_convergent_degradation_stp",
        ])

        w.writerows(lulc_rows)

    out_compare = (
        ECONOMIC_OUTPUT_DIR
        / "07_economic_eligibility_window_comparison.csv"
    )

    annual = window_stats["Annual"]
    annual_area = annual["eligible_area_ha"]

    comparison_rows = []

    for window in WINDOWS:

        st = window_stats[window]

        area = st["eligible_area_ha"]
        delta_ha = area - annual_area
        delta_pct_annual = (
            100.0 * delta_ha / annual_area
            if annual_area > 0
            else np.nan
        )

        comparison_rows.append([
            window,
            st["eligible_pixels"],
            area,
            delta_ha,
            delta_pct_annual,
            pct(
                st["eligible_pixels"],
                st["focal_stp_pixels"],
            ),
            st["out_raster"],
        ])

    with out_compare.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "window",
            "eligible_pixels",
            "eligible_area_ha",
            "delta_from_annual_ha",
            "delta_from_annual_pct",
            "eligible_pct_of_window_convergent_degradation_stp",
            "eligible_raster",
        ])

        w.writerows(comparison_rows)

    # =========================================================================
    # FINAL
    # =========================================================================

    print()
    print("=" * 96)
    print("SCRIPT 07 COMPLETE — PRIMARY ECONOMIC ELIGIBILITY")
    print("=" * 96)
    print(f"Funnel:       {out_funnel}")
    print(f"By LULC:      {out_by_lulc}")
    print(f"Window compare:{out_compare}")
    print()
    print("STATUS: PASS")
    print()
    print(
        "Next scientific step: inspect the eligibility funnel before applying "
        "the Pmin={1,10,25} connected-patch feasibility screen."
    )


if __name__ == "__main__":
    main()
# %%
