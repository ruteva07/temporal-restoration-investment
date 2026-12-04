#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06b_lulc_transition_origin_destination_audit.py

Q04 ECONOMIC EXTENSION — LULC TRANSITION ORIGIN–DESTINATION AUDIT
=================================================================

QUESTION-LED ROLE
-----------------
Conceptual Step 1 has already fixed the economic land-system rule:

  • Current economic LULCs:
        1 = Cropland
        4 = Tree cover
        5 = Shrubland
        6 = Grassland

  • A persistent LULC transition is a change to a new annual class that
    persists for >= 3 consecutive annual observations.

  • The main economic portfolio will later use only pixels classified by
    Script 06 as:
        status = 1  -> Stable selected LULC

Before moving to cost assignment, this script performs a small Step-2
diagnostic:

Q04a.1
------
What confirmed persistent LULC transitions were excluded by the 10-year
land-system stability screen, and are the origin/destination patterns
internally consistent with the persistence rule?

This script DOES NOT:
  • change eligibility;
  • assign restoration costs;
  • resample any raster;
  • reinterpret annual LULC classifications;
  • claim that a transition is degradation.

INPUTS
------
1. 05_lulc_manifest.csv
2. 06_lulc_transition_status.tif
3. 06_first_confirmed_transition_year.tif

OUTPUTS
-------
1. 06b_confirmed_transition_origin_destination.csv
   Detailed aggregation by:
      first confirmed transition year
      origin LULC
      destination LULC
      current/end-year LULC

2. 06b_confirmed_transition_OD_summary.csv
   Origin -> destination totals across all years.

3. 06b_confirmed_transition_by_current_lulc.csv
   Confirmed-transition area by current selected economic LULC.

4. 06b_transition_audit_summary.csv
   Internal consistency checks.

IMPORTANT
---------
The "first confirmed transition" is the first change in the 10-year sequence
that satisfies the >=3-consecutive-observation persistence rule. A pixel may
experience another later persistent transition. Therefore the destination of
the first confirmed transition does not have to equal the final/current LULC.


"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio


# =============================================================================
# CONFIG — EDIT ONLY IF YOUR PATHS DIFFER
# =============================================================================

OUTPUT_DIR = Path(
    workspace_path('analysis/outputs/economic')
)

MANIFEST_CSV = OUTPUT_DIR / "05_lulc_manifest.csv"

TRANSITION_STATUS_TIF = OUTPUT_DIR / "06_lulc_transition_status.tif"

FIRST_TRANSITION_YEAR_TIF = OUTPUT_DIR / "06_first_confirmed_transition_year.tif"

PERSISTENCE_YEARS = 3

PIXEL_AREA_HA = 6.25

VALID_LULC_CODES = set(range(1, 12))

LULC_LABELS = {
    1: "Cropland",
    2: "Cropland mosaic",
    3: "Natural/cropland mosaic",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
    7: "Sparse/bare",
    8: "Wetland/flooded veg",
    9: "Urban",
    10: "Water/snow/ice",
    11: "Natural vegetation mosaic",
}

SELECTED_ECONOMIC_LULC = {1, 4, 5, 6}


# =============================================================================
# HELPERS
# =============================================================================

def read_manifest(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found:\n{path}")

    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            year = int(row["year"])
            raster_path = Path(row["path"])
            if not raster_path.exists():
                raise FileNotFoundError(
                    f"Annual LULC raster not found for {year}:\n{raster_path}"
                )
            rows.append((year, raster_path))

    rows.sort(key=lambda x: x[0])

    if len(rows) < PERSISTENCE_YEARS:
        raise ValueError(
            f"Only {len(rows)} annual observations found; "
            f"need at least {PERSISTENCE_YEARS}."
        )

    years = [y for y, _ in rows]
    expected = list(range(years[0], years[-1] + 1))

    if years != expected:
        raise ValueError(
            "Manifest years must be consecutive.\n"
            f"Found:    {years}\n"
            f"Expected: {expected}"
        )

    return rows


def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def decode_key(key: int):
    """
    Decode compact key:
        (((year_idx * 12) + origin) * 12 + destination) * 12 + current
    """
    current = key % 12
    key //= 12
    destination = key % 12
    key //= 12
    origin = key % 12
    year_idx = key // 12
    return year_idx, origin, destination, current


def lulc_label(code: int):
    return LULC_LABELS.get(int(code), f"Unknown LULC {code}")


# =============================================================================
# MAIN
# =============================================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(MANIFEST_CSV)
    years = [y for y, _ in manifest]

    if not TRANSITION_STATUS_TIF.exists():
        raise FileNotFoundError(
            f"Transition-status raster not found:\n{TRANSITION_STATUS_TIF}"
        )

    if not FIRST_TRANSITION_YEAR_TIF.exists():
        raise FileNotFoundError(
            f"First-transition-year raster not found:\n{FIRST_TRANSITION_YEAR_TIF}"
        )

    year_to_index = {year: i for i, year in enumerate(years)}

    # Counts
    detailed_counts = defaultdict(int)
    od_counts = defaultdict(int)
    current_counts = defaultdict(int)

    # Audit counters
    total_status2 = 0
    status2_missing_first_year = 0
    status2_invalid_first_year = 0
    status2_origin_equals_destination = 0
    status2_failed_persistence_check = 0
    status2_current_not_selected = 0
    status2_firstyear_not_earliest = 0
    status2_destination_not_current = 0
    status2_validated = 0

    nblocks = 0

    print("=" * 94)
    print("Q04a.1 — CONFIRMED PERSISTENT LULC TRANSITION ORIGIN–DESTINATION AUDIT")
    print("=" * 94)
    print(f"Years: {years[0]}-{years[-1]} ({len(years)} annual observations)")
    print(f"Persistence rule: >= {PERSISTENCE_YEARS} consecutive observations")
    print(f"Economic LULCs retained later: {sorted(SELECTED_ECONOMIC_LULC)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print()

    with ExitStack() as stack:

        lulc_srcs = [
            stack.enter_context(rasterio.open(path))
            for _, path in manifest
        ]

        status_src = stack.enter_context(
            rasterio.open(TRANSITION_STATUS_TIF)
        )

        firstyear_src = stack.enter_context(
            rasterio.open(FIRST_TRANSITION_YEAR_TIF)
        )

        ref = lulc_srcs[-1]

        # -------------------------------------------------------------
        # Exact-grid validation
        # -------------------------------------------------------------
        for (year, _), ds in zip(manifest, lulc_srcs):
            if not same_grid(ref, ds):
                raise ValueError(
                    f"Annual LULC grid mismatch for year {year}."
                )

        if not same_grid(ref, status_src):
            raise ValueError("06_lulc_transition_status.tif grid mismatch.")

        if not same_grid(ref, firstyear_src):
            raise ValueError(
                "06_first_confirmed_transition_year.tif grid mismatch."
            )

        # -------------------------------------------------------------
        # Blockwise audit
        # -------------------------------------------------------------
        for _, window in ref.block_windows(1):

            nblocks += 1

            status = status_src.read(1, window=window)
            mask = status == 2

            n_here = int(mask.sum())
            if n_here == 0:
                if nblocks % 250 == 0:
                    print(f"Processed {nblocks:,} blocks")
                continue

            total_status2 += n_here

            first_year = firstyear_src.read(1, window=window)

            arrays = [
                ds.read(1, window=window).astype(np.int16, copy=False)
                for ds in lulc_srcs
            ]
            stack_arr = np.stack(arrays, axis=0)

            current = stack_arr[-1]

            # Current selected-LULC validation
            current_selected = np.isin(
                current,
                list(SELECTED_ECONOMIC_LULC)
            )
            status2_current_not_selected += int(
                (mask & ~current_selected).sum()
            )

            # Missing first year
            missing_year = mask & (first_year == 0)
            status2_missing_first_year += int(missing_year.sum())

            # ---------------------------------------------------------
            # Work year-by-year because first transition year differs
            # among pixels.
            # ---------------------------------------------------------
            validated_mask_all = np.zeros(mask.shape, dtype=bool)

            for year in np.unique(first_year[mask]):

                year = int(year)

                if year == 0:
                    continue

                ymask = mask & (first_year == year)

                if year not in year_to_index:
                    status2_invalid_first_year += int(ymask.sum())
                    continue

                t = year_to_index[year]

                # A transition cannot start at first annual observation.
                # It also must have enough remaining years to establish
                # the >=PERSISTENCE_YEARS run.
                if (
                    t < 1
                    or t + PERSISTENCE_YEARS > len(years)
                ):
                    status2_invalid_first_year += int(ymask.sum())
                    continue

                origin = stack_arr[t - 1]
                destination = stack_arr[t]

                changed = destination != origin

                persists = np.ones(mask.shape, dtype=bool)
                for j in range(1, PERSISTENCE_YEARS):
                    persists &= (
                        stack_arr[t + j] == destination
                    )

                valid_codes = (
                    np.isin(origin, list(VALID_LULC_CODES))
                    & np.isin(destination, list(VALID_LULC_CODES))
                    & np.isin(current, list(VALID_LULC_CODES))
                )

                valid_here = (
                    ymask
                    & changed
                    & persists
                    & valid_codes
                )

                status2_origin_equals_destination += int(
                    (ymask & ~changed).sum()
                )

                status2_failed_persistence_check += int(
                    (ymask & changed & ~persists).sum()
                )

                # -----------------------------------------------------
                # Verify that the recorded year really is the earliest
                # confirmable persistent transition.
                # -----------------------------------------------------
                earlier_confirmed = np.zeros(mask.shape, dtype=bool)

                for earlier_t in range(1, t):
                    if (
                        earlier_t + PERSISTENCE_YEARS
                        > len(years)
                    ):
                        break

                    earlier_changed = (
                        stack_arr[earlier_t]
                        != stack_arr[earlier_t - 1]
                    )

                    earlier_persists = np.ones(
                        mask.shape, dtype=bool
                    )

                    for j in range(1, PERSISTENCE_YEARS):
                        earlier_persists &= (
                            stack_arr[earlier_t + j]
                            == stack_arr[earlier_t]
                        )

                    earlier_confirmed |= (
                        earlier_changed
                        & earlier_persists
                    )

                not_earliest = valid_here & earlier_confirmed

                status2_firstyear_not_earliest += int(
                    not_earliest.sum()
                )

                valid_here &= ~earlier_confirmed

                # Destination of first confirmed transition can differ
                # from the final/current class if another transition
                # happens later.
                status2_destination_not_current += int(
                    (valid_here & (destination != current)).sum()
                )

                validated_mask_all |= valid_here

                # -----------------------------------------------------
                # Aggregate detailed OD evidence.
                # -----------------------------------------------------
                if valid_here.any():

                    yy = np.full(
                        int(valid_here.sum()),
                        t,
                        dtype=np.int64
                    )

                    o = origin[valid_here].astype(
                        np.int64, copy=False
                    )
                    d = destination[valid_here].astype(
                        np.int64, copy=False
                    )
                    c = current[valid_here].astype(
                        np.int64, copy=False
                    )

                    encoded = (
                        (((yy * 12) + o) * 12 + d) * 12 + c
                    )

                    keys, freqs = np.unique(
                        encoded,
                        return_counts=True
                    )

                    for key, freq in zip(
                        keys.tolist(),
                        freqs.tolist()
                    ):
                        year_idx, oc, dc, cc = decode_key(
                            int(key)
                        )

                        transition_year = years[year_idx]

                        detailed_counts[
                            (
                                transition_year,
                                oc,
                                dc,
                                cc,
                            )
                        ] += int(freq)

                        od_counts[(oc, dc)] += int(freq)

                        current_counts[cc] += int(freq)

            status2_validated += int(
                validated_mask_all.sum()
            )

            if nblocks % 250 == 0:
                print(f"Processed {nblocks:,} blocks")

    # =========================================================================
    # OUTPUT 1 — detailed first-transition origin/destination/current table
    # =========================================================================

    out_detail = (
        OUTPUT_DIR
        / "06b_confirmed_transition_origin_destination.csv"
    )

    with out_detail.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "first_confirmed_transition_year",
            "origin_lulc_code",
            "origin_lulc_label",
            "destination_lulc_code",
            "destination_lulc_label",
            "current_lulc_code",
            "current_lulc_label",
            "destination_equals_current",
            "pixels",
            "area_ha",
        ])

        for (
            year,
            origin,
            destination,
            current,
        ), n in sorted(detailed_counts.items()):

            w.writerow([
                year,
                origin,
                lulc_label(origin),
                destination,
                lulc_label(destination),
                current,
                lulc_label(current),
                destination == current,
                n,
                n * PIXEL_AREA_HA,
            ])

    # =========================================================================
    # OUTPUT 2 — all-year OD summary
    # =========================================================================

    out_od = (
        OUTPUT_DIR
        / "06b_confirmed_transition_OD_summary.csv"
    )

    total_validated = sum(od_counts.values())

    with out_od.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "origin_lulc_code",
            "origin_lulc_label",
            "destination_lulc_code",
            "destination_lulc_label",
            "pixels",
            "area_ha",
            "pct_of_validated_confirmed_transitions",
        ])

        for (origin, destination), n in sorted(
            od_counts.items(),
            key=lambda kv: kv[1],
            reverse=True,
        ):

            pct = (
                100.0 * n / total_validated
                if total_validated
                else np.nan
            )

            w.writerow([
                origin,
                lulc_label(origin),
                destination,
                lulc_label(destination),
                n,
                n * PIXEL_AREA_HA,
                pct,
            ])

    # =========================================================================
    # OUTPUT 3 — confirmed transition area by current economic LULC
    # =========================================================================

    out_current = (
        OUTPUT_DIR
        / "06b_confirmed_transition_by_current_lulc.csv"
    )

    with out_current.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "current_lulc_code",
            "current_lulc_label",
            "pixels",
            "area_ha",
            "pct_of_validated_confirmed_transitions",
        ])

        for current, n in sorted(
            current_counts.items(),
            key=lambda kv: kv[1],
            reverse=True,
        ):

            pct = (
                100.0 * n / total_validated
                if total_validated
                else np.nan
            )

            w.writerow([
                current,
                lulc_label(current),
                n,
                n * PIXEL_AREA_HA,
                pct,
            ])

    # =========================================================================
    # OUTPUT 4 — internal validation summary
    # =========================================================================

    out_audit = (
        OUTPUT_DIR
        / "06b_transition_audit_summary.csv"
    )

    audit_rows = [
        (
            "status2_confirmed_transition_pixels",
            total_status2,
            "Pixels classified status=2 by Script 06.",
        ),
        (
            "validated_origin_destination_pixels",
            status2_validated,
            "Status=2 pixels independently reproducing the recorded first persistent transition.",
        ),
        (
            "missing_first_transition_year",
            status2_missing_first_year,
            "Status=2 pixels with first-transition-year raster equal to zero.",
        ),
        (
            "invalid_first_transition_year",
            status2_invalid_first_year,
            "Recorded year absent from manifest or too late to satisfy persistence rule.",
        ),
        (
            "origin_equals_destination",
            status2_origin_equals_destination,
            "Recorded transition year does not actually change class.",
        ),
        (
            "failed_persistence_recheck",
            status2_failed_persistence_check,
            "Recorded destination does not persist for the required consecutive observations.",
        ),
        (
            "recorded_year_not_earliest_confirmed",
            status2_firstyear_not_earliest,
            "An earlier persistent transition was independently detected.",
        ),
        (
            "current_lulc_not_selected",
            status2_current_not_selected,
            "Status=2 pixel whose end-year LULC is not 1,4,5,6.",
        ),
        (
            "first_destination_differs_from_current",
            status2_destination_not_current,
            "Valid pixels with at least one later change after their first confirmed transition.",
        ),
    ]

    with out_audit.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.writer(f)
        w.writerow([
            "audit_item",
            "pixels",
            "area_ha",
            "interpretation",
        ])

        for item, n, interpretation in audit_rows:
            w.writerow([
                item,
                n,
                n * PIXEL_AREA_HA,
                interpretation,
            ])

    # =========================================================================
    # FINAL CONSOLE SUMMARY
    # =========================================================================

    critical_failures = (
        status2_missing_first_year
        + status2_invalid_first_year
        + status2_origin_equals_destination
        + status2_failed_persistence_check
        + status2_firstyear_not_earliest
        + status2_current_not_selected
    )

    print()
    print("=" * 94)
    print("06b TRANSITION AUDIT COMPLETE")
    print("=" * 94)
    print(
        f"Script-06 status=2 pixels:        "
        f"{total_status2:,}"
    )
    print(
        f"Validated OD pixels:              "
        f"{status2_validated:,}"
    )
    print(
        f"Critical validation failures:     "
        f"{critical_failures:,}"
    )
    print(
        f"First destination != current:     "
        f"{status2_destination_not_current:,}"
    )
    print()
    print(f"Detailed OD:  {out_detail}")
    print(f"OD summary:   {out_od}")
    print(f"By current:   {out_current}")
    print(f"Audit:        {out_audit}")
    print()

    if critical_failures == 0 and status2_validated == total_status2:
        print("STATUS: PASS")
        print(
            "Interpretation: the persistent-transition screen is "
            "internally reproducible and ready to be used as a "
            "static exclusion mask in Script 07."
        )
    else:
        print("STATUS: REVIEW REQUIRED")
        print(
            "Do not proceed to economic cost assignment until the "
            "validation differences above are understood."
        )


if __name__ == "__main__":
    main()

# %%
