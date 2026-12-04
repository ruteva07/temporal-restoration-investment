#!/usr/bin/env python3
"""
05_economic_input_audit.py

Robust Q04 annual-LULC input audit.


-------
Annual rasters are identified by the literal four-digit year in each filename.
This avoids regular-expression interpretation of filesystem paths.

Conceptual role
---------------
This remains an implementation audit, not a conceptual Step in the
Question-led Framework.

Conceptual framework:
  Step 1 = define claim / condition space / decision rules
  Step 2 = interrogate the claim empirically
  Step 3 = qualify the claim from the evidence.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import csv
import sys
from pathlib import Path

import rasterio

ECON_LULC = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--lulc-dir",
        default=workspace_path('Produc_metrics/MajorLULC'),
        help="Directory recursively containing annual LULC GeoTIFFs.",
    )
    p.add_argument("--start-year", type=int, default=2013)
    p.add_argument("--end-year", type=int, default=2022)

    p.add_argument(
        "--name-contains",
        default="",
        help=(
            "Optional case-insensitive filename token used to narrow candidates. "
            "Example: --name-contains annual"
        ),
    )

    p.add_argument(
        "--output-dir",
        default=workspace_path('analysis/outputs/economic'),
    )

    # parse_known_args is intentional for Spyder/Jupyter friendliness:
    # any environment-injected arguments are reported and ignored.
    args, unknown = p.parse_known_args()

    if unknown:
        print("[INFO] Ignoring unrecognised runtime arguments:")
        for item in unknown:
            print(f"  {item}")

    return args


def raster_signature(path: Path):
    with rasterio.open(path) as ds:
        return {
            "width": ds.width,
            "height": ds.height,
            "count": ds.count,
            "dtype": ds.dtypes[0],
            "crs": str(ds.crs),
            "transform": tuple(ds.transform),
            "nodata": ds.nodata,
            "block_shapes": str(ds.block_shapes),
        }


def filename_contains_year(path: Path, year: int) -> bool:
    """
    Literal year matching only.

    Example:
      'MajorLULC_2018.tif' -> True for 2018

    No regular expression is used, so Windows paths containing '\\U'
    cannot trigger regex escape errors.
    """
    return str(year) in path.name


def main():
    args = parse_args()

    lulc_dir = Path(args.lulc_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not lulc_dir.exists():
        raise FileNotFoundError(
            f"LULC directory not found:\n{lulc_dir}"
        )

    years = list(range(args.start_year, args.end_year + 1))

    if len(years) != 10:
        print(
            f"[WARNING] Requested period contains {len(years)} annual observations, "
            "not 10. Confirm this matches the intended economic design."
        )

    token = args.name_contains.lower().strip()

    all_tifs = sorted(
        p for p in lulc_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )

    if not all_tifs:
        raise FileNotFoundError(
            f"No .tif/.tiff files were found recursively under:\n{lulc_dir}"
        )

    print("=" * 88)
    print("Q04 ECONOMIC INPUT AUDIT — ANNUAL LULC STACK")
    print("=" * 88)
    print(f"LULC_DIR: {lulc_dir}")
    print(f"TIFF files discovered recursively: {len(all_tifs):,}")
    print(f"Requested years: {years[0]}-{years[-1]}")
    print(f"Economic LULCs for later screening: {ECON_LULC}")
    print(f"Optional filename filter: {token if token else '[none]'}")

    by_year = {year: [] for year in years}

    for path in all_tifs:
        if token and token not in path.name.lower():
            continue

        for year in years:
            if filename_contains_year(path, year):
                by_year[year].append(path)

    # Write all candidates before any stop so ambiguity can be diagnosed.
    candidate_path = output_dir / "05_lulc_candidate_files.csv"

    with candidate_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "candidate_count", "candidate_path"])

        for year in years:
            candidates = by_year[year]

            if candidates:
                for path in candidates:
                    w.writerow([year, len(candidates), str(path)])
            else:
                w.writerow([year, 0, ""])

    print("\nCandidate discovery:")
    problems = []
    selected = {}

    for year in years:
        candidates = by_year[year]
        print(f"  {year}: {len(candidates)} candidate(s)")

        if len(candidates) == 1:
            selected[year] = candidates[0]

        elif len(candidates) == 0:
            problems.append(f"{year}: no candidate")

        else:
            problems.append(f"{year}: {len(candidates)} candidates")

            # Print candidates immediately for diagnosis.
            for path in candidates:
                print(f"      {path}")

    print(f"\nCandidate registry: {candidate_path}")

    if problems:
        print("\n[STOP] Annual LULC discovery is ambiguous or incomplete:")

        for problem in problems:
            print(f"  - {problem}")

        print(
            "\nNothing has been guessed. "
            "If several files are found per year, rerun with --name-contains "
            "using a filename token common only to the intended annual LULC rasters."
        )

        print(
            "\nExample:\n"
            '  --name-contains "MajorLULC"\n'
        )

        sys.exit(2)

    # ------------------------------------------------------------
    # Grid audit
    # ------------------------------------------------------------
    ref_year = years[-1]
    ref_path = selected[ref_year]
    ref_sig = raster_signature(ref_path)

    audit_rows = []
    grid_ok = True

    print("\nExact-grid validation:")

    for year in years:
        path = selected[year]
        sig = raster_signature(path)

        same_grid = (
            sig["width"] == ref_sig["width"]
            and sig["height"] == ref_sig["height"]
            and sig["crs"] == ref_sig["crs"]
            and sig["transform"] == ref_sig["transform"]
            and sig["count"] == 1
        )

        grid_ok &= same_grid

        audit_rows.append([
            year,
            str(path),
            same_grid,
            sig["width"],
            sig["height"],
            sig["count"],
            sig["dtype"],
            sig["crs"],
            sig["nodata"],
            sig["transform"],
            sig["block_shapes"],
        ])

        print(
            f"  {year}: {'PASS' if same_grid else 'FAIL'} | "
            f"{path.name}"
        )

    audit_path = output_dir / "05_lulc_grid_audit.csv"

    with audit_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        w.writerow([
            "year",
            "path",
            "same_grid_as_end_year",
            "width",
            "height",
            "band_count",
            "dtype",
            "crs",
            "nodata",
            "transform",
            "block_shapes",
        ])

        w.writerows(audit_rows)

    # Manifest used by Script 06.
    manifest_path = output_dir / "05_lulc_manifest.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "path"])

        for year in years:
            w.writerow([year, str(selected[year])])

    print(f"\nGrid audit: {audit_path}")
    print(f"Resolved manifest: {manifest_path}")

    if not grid_ok:
        print(
            "\n[FAIL] One or more annual LULC rasters do not match "
            f"the {ref_year} reference grid."
        )
        print("No resampling is performed by this pipeline.")
        sys.exit(3)

    print("\nSTATUS: PASS")
    print(
        "Next: run 06_build_persistent_lulc_screen.py using "
        "05_lulc_manifest.csv."
    )


if __name__ == "__main__":
    main()
# %%
