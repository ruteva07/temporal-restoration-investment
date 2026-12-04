#!/usr/bin/env python3
"""
06_build_persistent_lulc_screen.py

Build the static land-system feasibility screen used by Q04 economics.

Question-led role
-----------------
Step 1 decision rule already fixed:
  - Main economic analysis is restricted to current LULCs:
      1 Cropland
      4 Tree cover
      5 Shrubland
      6 Grassland
  - A persistent LULC transition is a change to a NEW class that remains
    unchanged for >= 3 consecutive annual observations.
  - Any change in the final two annual transitions that cannot yet meet the
    3-year confirmation rule is treated conservatively as "unresolved recent
    change".
  - Main economic portfolio includes only "stable selected LULC" pixels.

This avoids assigning a restoration-management cost to pixels undergoing a
confirmed recent land-cover transition, and avoids treating 1-2 year
classification flicker in the middle of the decade as a structural transition.

IMPORTANT:
This is a screening convention for the economic scenario, not a claim that
3 years is a universal ecological threshold.

Outputs
-------
06_lulc_transition_status.tif
    0 = invalid in >=1 annual LULC observation
    1 = stable selected economic LULC (eligible static land-system screen)
    2 = selected current LULC but >=1 confirmed persistent transition
    3 = selected current LULC with unresolved recent change
    4 = valid 10-year history but current LULC outside selected economic classes

06_stable_economic_lulc.tif
    0 = not eligible
    1,4,5,6 = current LULC class where status == 1

06_first_confirmed_transition_year.tif
    0 = none/not applicable
    YYYY = first year in which a new class begins a >=3-year persistent run

06_lulc_stability_summary.csv
    Pixel/area summary by current LULC and status.

No resampling is performed.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio

SELECTED = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}
VALID_CODES = set(range(1, 12))
PIXEL_AREA_HA = 6.25

STATUS_LABEL = {
    0: "Invalid annual history",
    1: "Stable selected LULC",
    2: "Confirmed persistent transition",
    3: "Unresolved recent change",
    4: "Valid but non-selected current LULC",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--manifest",
        default=workspace_path('analysis/outputs/economic/05_lulc_manifest.csv'),
    )
    p.add_argument(
        "--output-dir",
        default=workspace_path('analysis/outputs/economic'),
    )
    p.add_argument(
        "--persistence-years",
        type=int,
        default=3,
        help="Consecutive observations required to confirm a new LULC state.",
    )

    # Jupyter/IPython kernels inject arguments such as:
    #   --f=C:\\Users\\...\\kernel-....json
    # These are unrelated to this script. parse_known_args() keeps the
    # scientific configuration unchanged while safely ignoring those
    # environment-generated arguments.
    args, unknown = p.parse_known_args()

    if unknown:
        print("[INFO] Ignoring unrecognised runtime arguments:")
        for item in unknown:
            print(f"  {item}")

    return args


def read_manifest(path: Path):
    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["year"]), Path(r["path"])))
    rows.sort(key=lambda x: x[0])
    if len(rows) < 3:
        raise ValueError("At least 3 annual rasters are required.")
    for y,p in rows:
        if not p.exists():
            raise FileNotFoundError(f"Manifest raster not found for {y}: {p}")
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


def valid_mask(arr, nodata):
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    # Full categorical validation happens separately.
    return valid


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_manifest(manifest)
    years = [y for y,_ in records]
    k = int(args.persistence_years)

    if k < 2:
        raise ValueError("--persistence-years must be >=2")
    if len(years) < k:
        raise ValueError("Time series shorter than persistence threshold.")

    # Require consecutive annual observations.
    expected = list(range(years[0], years[-1] + 1))
    if years != expected:
        raise ValueError(
            f"Manifest years are not consecutive: {years}. Expected {expected}."
        )

    out_status = output_dir / "06_lulc_transition_status.tif"
    out_stable = output_dir / "06_stable_economic_lulc.tif"
    out_year = output_dir / "06_first_confirmed_transition_year.tif"
    out_summary = output_dir / "06_lulc_stability_summary.csv"

    with ExitStack() as stack:
        srcs = [stack.enter_context(rasterio.open(p)) for _,p in records]
        ref = srcs[-1]

        for (y,_), ds in zip(records, srcs):
            if not same_grid(ref, ds):
                raise ValueError(f"Grid mismatch for LULC year {y}")

        profile_status = ref.profile.copy()
        profile_status.update(
            dtype="uint8", count=1, nodata=0, compress="DEFLATE",
            predictor=2, BIGTIFF="IF_SAFER"
        )
        profile_year = ref.profile.copy()
        profile_year.update(
            dtype="uint16", count=1, nodata=0, compress="DEFLATE",
            predictor=2, BIGTIFF="IF_SAFER"
        )

        dst_status = stack.enter_context(rasterio.open(out_status, "w", **profile_status))
        dst_stable = stack.enter_context(rasterio.open(out_stable, "w", **profile_status))
        dst_year = stack.enter_context(rasterio.open(out_year, "w", **profile_year))

        counts = {}
        bad_code_counts = {}
        nblocks = 0

        for _, window in ref.block_windows(1):
            nblocks += 1
            arrays = []
            all_valid = None

            for (yr,_), ds in zip(records, srcs):
                a = ds.read(1, window=window)
                v = valid_mask(a, ds.nodata)
                code_valid = np.isin(a, list(VALID_CODES))
                bad = v & ~code_valid
                bad_code_counts[yr] = bad_code_counts.get(yr, 0) + int(bad.sum())

                v &= code_valid
                all_valid = v if all_valid is None else (all_valid & v)
                arrays.append(a.astype(np.int16, copy=False))

            stack_arr = np.stack(arrays, axis=0)  # [time, row, col]
            current = stack_arr[-1]
            selected_current = np.isin(current, list(SELECTED))

            confirmed = np.zeros(current.shape, dtype=bool)
            first_year = np.zeros(current.shape, dtype=np.uint16)

            # Direct implementation of:
            # "a new class must persist for >=k consecutive annual observations
            # before the change counts as a persistent transition."
            #
            # A candidate transition starts at t when class[t] != class[t-1].
            # It is confirmed if class[t:t+k] are identical.
            last_confirmable_t = len(years) - k
            for t in range(1, last_confirmable_t + 1):
                changed = stack_arr[t] != stack_arr[t-1]
                persists = np.ones(current.shape, dtype=bool)
                for j in range(1, k):
                    persists &= stack_arr[t] == stack_arr[t+j]
                hit = all_valid & changed & persists
                new_first = hit & (first_year == 0)
                first_year[new_first] = years[t]
                confirmed |= hit

            # A change starting after the last confirmable time cannot accumulate
            # k annual observations before the time series ends. Treat it as
            # unresolved if any of the final (k-1) annual transitions changes class.
            unresolved = np.zeros(current.shape, dtype=bool)
            first_unconfirmable_t = len(years) - k + 1
            for t in range(max(1, first_unconfirmable_t), len(years)):
                unresolved |= all_valid & (stack_arr[t] != stack_arr[t-1])

            status = np.zeros(current.shape, dtype=np.uint8)

            valid_nonselected = all_valid & ~selected_current
            status[valid_nonselected] = 4

            selected_valid = all_valid & selected_current
            stable = selected_valid & ~confirmed & ~unresolved
            transition = selected_valid & confirmed
            unresolved_only = selected_valid & ~confirmed & unresolved

            status[stable] = 1
            status[transition] = 2
            status[unresolved_only] = 3

            stable_class = np.zeros(current.shape, dtype=np.uint8)
            stable_class[stable] = current[stable].astype(np.uint8)

            dst_status.write(status, 1, window=window)
            dst_stable.write(stable_class, 1, window=window)
            dst_year.write(first_year, 1, window=window)

            # Summary by status + current class.
            for st in range(0, 5):
                mask_st = status == st
                if not mask_st.any():
                    continue
                if st in {1,2,3,4}:
                    vals, freqs = np.unique(current[mask_st], return_counts=True)
                    for val, freq in zip(vals.tolist(), freqs.tolist()):
                        key = (st, int(val))
                        counts[key] = counts.get(key, 0) + int(freq)
                else:
                    key = (0, 0)
                    counts[key] = counts.get(key, 0) + int(mask_st.sum())

            if nblocks % 250 == 0:
                print(f"Processed {nblocks:,} blocks")

    if any(v > 0 for v in bad_code_counts.values()):
        details = ", ".join(f"{y}:{n:,}" for y,n in bad_code_counts.items() if n > 0)
        raise ValueError(
            "Unexpected valid LULC codes were found. Outputs were written for diagnosis "
            f"but should not be used until resolved. Counts by year: {details}"
        )

    summary_rows = []
    total = sum(counts.values())
    for (st, code), n in sorted(counts.items()):
        label = STATUS_LABEL[st]
        lulc_label = SELECTED.get(code, f"LULC {code}" if code else "")
        summary_rows.append([
            st, label, code if code else "", lulc_label,
            n, n * PIXEL_AREA_HA,
            (100.0 * n / total) if total else np.nan
        ])

    with out_summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "status_code", "status_label", "current_lulc_code", "current_lulc_label",
            "pixels", "area_ha", "pct_of_all_grid_cells_summarised"
        ])
        w.writerows(summary_rows)

    print("=" * 86)
    print("PERSISTENT LULC SCREEN COMPLETE")
    print("=" * 86)
    print(f"Years: {years[0]}-{years[-1]}")
    print(f"Persistence rule: >= {k} consecutive observations")
    print(f"Selected LULCs: {SELECTED}")
    print(f"Status raster: {out_status}")
    print(f"Stable selected LULC raster: {out_stable}")
    print(f"First transition year raster: {out_year}")
    print(f"Summary: {out_summary}")
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
# %%
