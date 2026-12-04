#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_apply_patch_feasibility.py

Q04 ECONOMIC EXTENSION — COUNTRY-BOUNDED CONNECTED-PATCH FEASIBILITY
===================================================================

QUESTION-LED ROLE
-----------------
Script 07 established the PRE-PATCH economic eligibility footprint:

    convergent degradation STP
      ∩ {Cropland, Tree cover, Shrubland, Grassland}
      ∩ stable 10-year land-system history.

Q04a.2 asks:

    How much of that eligible footprint remains when prospective restoration
    projects must satisfy a minimum contiguous implementation area?

PRIMARY / SENSITIVITY THRESHOLDS
--------------------------------
    Pmin = 1 pixel   =   6.25 ha   (PRIMARY; no minimum-patch exclusion)
    Pmin = 10 pixels = 62.5 ha   (sensitivity)
    Pmin = 25 pixels = 156.25 ha   (upper sensitivity)

CONNECTIVITY RULE
-----------------
    4-neighbour (rook) connectivity:
      north, south, east, west.

Different eligible LULC classes ARE allowed to form one connected landscape
project patch. Each pixel keeps its own LULC code for later cost assignment.

Patches are NOT allowed to connect across national borders. A single,
deterministic country-ID raster is first built from:
    Africa_49States_Undisputed.gpkg
and then used as the authoritative country partition for all windows.

IMPORTANT INTERPRETATION BOUNDARY
---------------------------------
The minimum-patch rule is an implementation-feasibility scenario, not a claim
that small restoration sites are ecologically invalid or economically useless.

THIS SCRIPT DOES NOT:
  • assign restoration costs;
  • change the STP diagnosis;
  • change the 10-year LULC stability screen;
  • run Trend-only sensitivity;
  • call isolated pixels "edge effects".

OUTPUTS
-------
Tables:
  08_patch_feasibility_summary.csv
  08_patch_feasibility_by_lulc.csv
  08_patch_feasibility_by_country.csv
  08_patch_country_coverage_audit.csv

Rasters:
  08_eligible_STP_{window}_Pmin1.tif
  08_eligible_STP_{window}_Pmin10.tif
  08_eligible_STP_{window}_Pmin25.tif

Pmin=1 retains every eligible pixel with an assigned country jurisdiction.

Raster values remain:
    0 = not retained
    1 = Cropland
    4 = Tree cover
    5 = Shrubland
    6 = Grassland

Designed for direct execution in Spyder / standard Python.
No argparse is used.

Country jurisdiction:
The country layer is rasterized ONCE to a deterministic country-ID partition.
If a very small number of Script-07 eligible cells receive no country ID,
they are NOT imputed to a neighbouring country. Instead they are transparently
recorded as a jurisdiction-unassigned feasibility exclusion and removed before
country-bounded connected-component analysis.

This preserves a strict distinction between:
  (a) ecological/economic eligibility from Script 07, and
  (b) project-feasibility eligibility requiring deterministic country
      jurisdiction for country-bounded patch analysis.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_window, rasterize
from rasterio.errors import WindowError
from shapely.geometry import mapping
from scipy import ndimage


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

PRODUCTION_ROOT = Path(
    workspace_path('Produc_metrics')
)

COUNTRY_GPKG = PRODUCTION_ROOT / "Africa_49States_Undisputed.gpkg"

ECONOMIC_OUTPUT_DIR = Path(
    workspace_path('analysis/outputs/economic')
)

COUNTRY_ID_RASTER = ECONOMIC_OUTPUT_DIR / "08_country_id_EA250m.tif"
COUNTRY_LOOKUP_CSV = ECONOMIC_OUTPUT_DIR / "08_country_id_lookup.csv"

WINDOWS = ["Annual", "Jan_Mar", "Apr_Jun", "Jul_Sep", "Oct_Dec"]

ELIGIBLE_RASTERS = {
    w: ECONOMIC_OUTPUT_DIR / f"07_eligible_STP_{w}.tif"
    for w in WINDOWS
}

# Set to an exact field name if you know it.
# Leave None to auto-detect a plausible country identifier field.
COUNTRY_NAME_FIELD = None

PMIN_VALUES = [1, 10, 25]

# Conservative policy for cells not assigned by the country boundary layer:
# True = exclude transparently from patch analysis and report them.
# False = stop instead.
ALLOW_UNASSIGNED_COUNTRY_EXCLUSION = True

PIXEL_AREA_HA = 6.25

SELECTED_LULC = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}

# 4-neighbour / rook connectivity
STRUCTURE_4 = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.uint8,
)


# =============================================================================
# HELPERS
# =============================================================================

def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def pct(num, den):
    if den == 0:
        return np.nan
    return 100.0 * num / den


def select_country_field(gdf):
    if COUNTRY_NAME_FIELD is not None:
        if COUNTRY_NAME_FIELD not in gdf.columns:
            raise KeyError(
                f"Configured COUNTRY_NAME_FIELD={COUNTRY_NAME_FIELD!r} "
                f"not found.\nAvailable columns: {list(gdf.columns)}"
            )
        return COUNTRY_NAME_FIELD

    preferred = [
        "country",
        "country_name",
        "country_na",
        "cntry_name",
        "name_0",
        "name",
        "admin",
        "sovereignt",
        "wb_name",
        "iso3",
        "iso_a3",
    ]

    lower_map = {str(c).lower(): c for c in gdf.columns}

    for candidate in preferred:
        if candidate in lower_map:
            col = lower_map[candidate]
            nunique = gdf[col].dropna().astype(str).nunique()
            if 35 <= nunique <= 60:
                return col

    # Fallback: string/object-like field with roughly country-scale uniqueness.
    candidates = []
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue
        vals = gdf[col].dropna()
        if len(vals) == 0:
            continue
        nunique = vals.astype(str).nunique()
        if 35 <= nunique <= 60:
            candidates.append((abs(nunique - 49), str(col), col, nunique))

    if candidates:
        candidates.sort()
        return candidates[0][2]

    print("Available country-vector columns and unique counts:")
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue
        try:
            nunique = gdf[col].dropna().astype(str).nunique()
        except Exception:
            nunique = "?"
        print(f"  {col}: {nunique}")

    raise RuntimeError(
        "Could not auto-detect a country identifier field. "
        "Set COUNTRY_NAME_FIELD explicitly in CONFIG."
    )


def load_countries(reference_crs):
    if not COUNTRY_GPKG.exists():
        raise FileNotFoundError(
            f"Country GPKG not found:\n{COUNTRY_GPKG}"
        )

    gdf = gpd.read_file(COUNTRY_GPKG)

    if gdf.empty:
        raise ValueError("Country GPKG contains no features.")

    if gdf.crs is None:
        raise ValueError("Country GPKG has no CRS.")

    field = select_country_field(gdf)

    gdf = gdf[[field, gdf.geometry.name]].copy()
    gdf = gdf[gdf.geometry.notnull()].copy()

    # Dissolve to one record per country identifier. This prevents multipart
    # countries/islands from being treated as separate jurisdictions.
    gdf[field] = gdf[field].astype(str)
    gdf = gdf.dissolve(by=field, as_index=False)

    if gdf.crs != reference_crs:
        gdf = gdf.to_crs(reference_crs)

    # Conservative geometry repair only when required.
    repaired = 0
    fixed_geoms = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            fixed_geoms.append(geom)
            continue
        if not geom.is_valid:
            repaired += 1
            geom = geom.buffer(0)
        fixed_geoms.append(geom)

    gdf.geometry = fixed_geoms
    gdf = gdf[
        gdf.geometry.notnull()
        & ~gdf.geometry.is_empty
    ].copy()

    print()
    print("Country boundary input:")
    print(f"  Path: {COUNTRY_GPKG}")
    print(f"  Identifier field: {field}")
    print(f"  Countries after dissolve: {len(gdf)}")
    print(f"  Invalid geometries repaired with buffer(0): {repaired}")

    if not (45 <= len(gdf) <= 55):
        print(
            "[WARNING] Expected roughly 49 African country units, "
            f"but found {len(gdf)}."
        )

    return gdf, field


def build_country_id_raster(reference, countries, country_field):
    """
    Build one deterministic country-ID raster on the exact Script-07 grid.

    Why this exists
    ---------------
    Rasterizing each country independently inside its own geometry_window can
    lose a tiny number of shared-boundary pixels because of window rounding.
    For connected-patch analysis, we instead create ONE country partition first
    and reuse it for every observation window.

    Country IDs are deterministic: countries are sorted by the selected
    identifier field, then assigned IDs 1..N.

    The raster is built blockwise to avoid holding the Africa-wide array in RAM.
    """
    countries = countries.sort_values(country_field).reset_index(drop=True).copy()
    countries["__country_id"] = np.arange(1, len(countries) + 1, dtype=np.uint16)

    # Lookup table.
    with COUNTRY_LOOKUP_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country_id", "country"])
        for _, row in countries.iterrows():
            w.writerow([int(row["__country_id"]), str(row[country_field])])

    profile = reference.profile.copy()
    profile.update(
        dtype="uint16",
        count=1,
        nodata=0,
        compress="DEFLATE",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )

    print()
    print("Building deterministic country-ID raster:")
    print(f"  Output: {COUNTRY_ID_RASTER}")
    print(f"  Lookup: {COUNTRY_LOOKUP_CSV}")
    print("  Rasterization: pixel-center rule (all_touched=False)")
    print("  Boundary tie resolution: deterministic ISO/name order")

    sindex = countries.sindex

    with rasterio.open(COUNTRY_ID_RASTER, "w", **profile) as dst:
        nblocks = 0

        for _, window in reference.block_windows(1):
            nblocks += 1

            bounds = rasterio.windows.bounds(window, reference.transform)

            candidate_idx = list(sindex.intersection(bounds))

            if candidate_idx:
                subset = countries.iloc[candidate_idx]

                shapes = [
                    (mapping(row.geometry), int(row["__country_id"]))
                    for _, row in subset.iterrows()
                    if row.geometry is not None and not row.geometry.is_empty
                ]

                if shapes:
                    arr = rasterize(
                        shapes=shapes,
                        out_shape=(int(window.height), int(window.width)),
                        transform=reference.window_transform(window),
                        fill=0,
                        all_touched=False,
                        dtype="uint16",
                    )
                else:
                    arr = np.zeros(
                        (int(window.height), int(window.width)),
                        dtype=np.uint16,
                    )
            else:
                arr = np.zeros(
                    (int(window.height), int(window.width)),
                    dtype=np.uint16,
                )

            dst.write(arr, 1, window=window)

            if nblocks % 500 == 0:
                print(f"  Country-ID raster: processed {nblocks:,} blocks")

    print("  Country-ID raster complete.")

    return countries


def audit_country_id_coverage(source_ds, country_id_ds):
    """
    Require every Script-07 eligible pixel to have exactly one country ID.

    Because country_id_ds is a single-valued raster, duplicate assignment is
    impossible by construction. The only possible failure is ID==0.
    """
    source_pixels = 0
    assigned_pixels = 0
    unassigned_pixels = 0
    by_lulc_source = defaultdict(int)
    by_lulc_assigned = defaultdict(int)

    for _, window in source_ds.block_windows(1):
        arr = source_ds.read(1, window=window)
        cid = country_id_ds.read(1, window=window)

        eligible = np.isin(arr, list(SELECTED_LULC))
        assigned = eligible & (cid > 0)

        source_pixels += int(eligible.sum())
        assigned_pixels += int(assigned.sum())
        unassigned_pixels += int((eligible & (cid == 0)).sum())

        for code in SELECTED_LULC:
            m = arr == code
            by_lulc_source[code] += int(m.sum())
            by_lulc_assigned[code] += int((m & (cid > 0)).sum())

    return {
        "source_pixels": source_pixels,
        "assigned_pixels": assigned_pixels,
        "unassigned_pixels": unassigned_pixels,
        "by_lulc_source": by_lulc_source,
        "by_lulc_assigned": by_lulc_assigned,
    }


def append_unassigned_pixels(
    csv_path,
    window_name,
    source_ds,
    country_id_ds,
    write_header=False,
):
    """
    Append per-pixel diagnostics for eligible cells with country_id == 0.

    These rows are small by design and allow later inspection of where the
    country layer does not deterministically cover the Script-07 footprint.
    """
    mode = "w" if write_header else "a"

    with csv_path.open(mode, newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        if write_header:
            w.writerow([
                "window",
                "row",
                "col",
                "x_center",
                "y_center",
                "lulc_code",
                "lulc_label",
            ])

        for _, window in source_ds.block_windows(1):
            arr = source_ds.read(1, window=window)
            cid = country_id_ds.read(1, window=window)

            mask = (
                np.isin(arr, list(SELECTED_LULC))
                & (cid == 0)
            )

            if not mask.any():
                continue

            rr, cc = np.where(mask)

            global_rows = rr + int(window.row_off)
            global_cols = cc + int(window.col_off)

            xs, ys = rasterio.transform.xy(
                source_ds.transform,
                global_rows,
                global_cols,
                offset="center",
            )

            for r0, c0, x, y, local_r, local_c in zip(
                global_rows.tolist(),
                global_cols.tolist(),
                xs,
                ys,
                rr.tolist(),
                cc.tolist(),
            ):
                code = int(arr[local_r, local_c])
                w.writerow([
                    window_name,
                    int(r0),
                    int(c0),
                    float(x),
                    float(y),
                    code,
                    SELECTED_LULC.get(code, f"LULC {code}"),
                ])


def count_source_pixels(ds):
    total = 0
    by_lulc = defaultdict(int)

    for _, window in ds.block_windows(1):
        arr = ds.read(1, window=window)
        mask = np.isin(arr, list(SELECTED_LULC))
        total += int(mask.sum())
        for code in SELECTED_LULC:
            by_lulc[code] += int((arr == code).sum())

    return total, by_lulc


def initialize_zero_raster(path: Path, reference):
    profile = reference.profile.copy()
    profile.update(
        dtype="uint8",
        count=1,
        nodata=0,
        compress="DEFLATE",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )

    with rasterio.open(path, "w", **profile) as dst:
        for _, window in reference.block_windows(1):
            shape = (
                int(window.height),
                int(window.width),
            )
            dst.write(
                np.zeros(shape, dtype=np.uint8),
                1,
                window=window,
            )


# =============================================================================
# MAIN
# =============================================================================

def main():

    ECONOMIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Q04a.2 — COUNTRY-BOUNDED CONNECTED-PATCH FEASIBILITY")
    print("=" * 100)
    print(f"Pmin values: {PMIN_VALUES}")
    print(f"Primary Pmin: {PRIMARY_PMIN} pixels = {PRIMARY_PMIN * PIXEL_AREA_HA:.2f} ha")
    print("Connectivity: 4-neighbour (rook)")
    print("Cross-LULC connection: allowed")
    print("Cross-country connection: prohibited")
    print("Costs: NOT YET APPLIED")

    # -------------------------------------------------------------------------
    # Validate the five Script-07 rasters and use Annual as reference.
    # -------------------------------------------------------------------------
    for w, p in ELIGIBLE_RASTERS.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Script-07 eligible raster not found for {w}:\n{p}"
            )

    with rasterio.open(ELIGIBLE_RASTERS["Annual"]) as annual_ref:
        ref_crs = annual_ref.crs

    countries, country_field = load_countries(ref_crs)

    # Build a single authoritative country partition on the exact analysis grid.
    with rasterio.open(ELIGIBLE_RASTERS["Annual"]) as annual_ref:
        countries = build_country_id_raster(
            annual_ref,
            countries,
            country_field,
        )

    summary_rows = []
    lulc_rows = []
    country_rows = []
    coverage_rows = []

    unassigned_csv = (
        ECONOMIC_OUTPUT_DIR
        / "08_country_unassigned_eligible_pixels.csv"
    )
    unassigned_header_written = False

    # =========================================================================
    # WINDOW LOOP
    # =========================================================================
    for window_name in WINDOWS:

        src_path = ELIGIBLE_RASTERS[window_name]

        print()
        print("-" * 100)
        print(f"WINDOW: {window_name}")
        print("-" * 100)
        print(f"Source: {src_path}")

        out_paths = {
            pmin: (
                ECONOMIC_OUTPUT_DIR
                / f"08_eligible_STP_{window_name}_Pmin{pmin}.tif"
            )
            for pmin in PMIN_VALUES
        }

        with rasterio.open(src_path) as src, rasterio.open(COUNTRY_ID_RASTER) as country_id_ds:

            # Exact-grid cross-window validation.
            with rasterio.open(ELIGIBLE_RASTERS["Annual"]) as annual_ref:
                if not same_grid(src, annual_ref):
                    raise ValueError(
                        f"{window_name}: Script-07 raster does not match Annual grid."
                    )
                if not same_grid(country_id_ds, annual_ref):
                    raise ValueError(
                        "Country-ID raster does not match the Script-07 grid."
                    )

            coverage = audit_country_id_coverage(src, country_id_ds)

            source_pixels = coverage["source_pixels"]
            source_by_lulc = coverage["by_lulc_source"]
            source_area_ha = source_pixels * PIXEL_AREA_HA

            print()
            print("Country-ID coverage audit:")
            print(f"  Source eligible pixels:  {source_pixels:,}")
            print(f"  Assigned country ID:     {coverage['assigned_pixels']:,}")
            print(f"  Unassigned (ID=0):       {coverage['unassigned_pixels']:,}")

            if coverage["unassigned_pixels"] != 0:
                if not ALLOW_UNASSIGNED_COUNTRY_EXCLUSION:
                    raise RuntimeError(
                        f"{window_name}: {coverage['unassigned_pixels']:,} eligible "
                        "pixels have no country ID after single-raster partitioning."
                    )

                print(
                    "  [NOTE] These cells will be excluded ONLY from the "
                    "country-bounded patch-feasibility stage; they are not "
                    "reassigned to a neighbouring country."
                )

                append_unassigned_pixels(
                    unassigned_csv,
                    window_name,
                    src,
                    country_id_ds,
                    write_header=not unassigned_header_written,
                )
                unassigned_header_written = True

            print(
                f"Pre-patch eligible footprint: {source_pixels:,} px | "
                f"{source_area_ha:,.2f} ha"
            )

            # Create zeroed country-bounded retained rasters for Pmin 1, 10 and 25.
            # Pmin=1 now differs slightly from Script 07 only if the country
            # boundary layer leaves some otherwise eligible cells unassigned.
            for pmin, out_path in out_paths.items():
                print(f"Initializing Pmin={pmin} output: {out_path.name}")
                initialize_zero_raster(out_path, src)

            # Global accumulators for this window.
            total_patch_count = 0
            max_patch_pixels = 0

            retained_pixels_global = {
                pmin: 0 for pmin in PMIN_VALUES
            }
            retained_patches_global = {
                pmin: 0 for pmin in PMIN_VALUES
            }
            retained_by_lulc_global = {
                pmin: defaultdict(int)
                for pmin in PMIN_VALUES
            }

            # Open output rasters in update mode.
            with ExitStack() as stack:
                dsts = {
                    pmin: stack.enter_context(
                        rasterio.open(path, "r+")
                    )
                    for pmin, path in out_paths.items()
                }

                # =============================================================
                # COUNTRY LOOP
                # =============================================================
                for country_index, row in countries.iterrows():

                    country_name = str(row[country_field])
                    country_id = int(row["__country_id"])
                    geom = row.geometry

                    if geom is None or geom.is_empty:
                        continue

                    try:
                        # One-pixel pad ensures all cells assigned to this
                        # country ID near polygon boundaries are included.
                        win = geometry_window(
                            src,
                            [mapping(geom)],
                            pad_x=1,
                            pad_y=1,
                        )
                    except WindowError:
                        continue

                    arr = src.read(1, window=win)
                    cid = country_id_ds.read(1, window=win)

                    eligible = (
                        (cid == country_id)
                        & np.isin(arr, list(SELECTED_LULC))
                    )

                    n_country = int(eligible.sum())

                    if n_country == 0:
                        # Still write explicit zeros in country summary.
                        for pmin in PMIN_VALUES:
                            country_rows.append([
                                window_name,
                                country_name,
                                pmin,
                                0,
                                0.0,
                                0,
                                0,
                                0.0,
                                np.nan,
                                0,
                                0.0,
                            ])
                        continue

                    # 4-neighbour connected components inside this country only.
                    labels, nlabels = ndimage.label(
                        eligible,
                        structure=STRUCTURE_4,
                    )

                    sizes = np.bincount(labels.ravel())
                    if sizes.size > 0:
                        sizes[0] = 0

                    component_sizes = sizes[1:]

                    total_patch_count += int(nlabels)

                    if component_sizes.size:
                        max_patch_pixels = max(
                            max_patch_pixels,
                            int(component_sizes.max()),
                        )

                    # ---------------------------------------------------------
                    # Threshold loop
                    # ---------------------------------------------------------
                    for pmin in PMIN_VALUES:

                        if pmin == 1:
                            keep = eligible
                        else:
                            keep_lut = sizes >= pmin
                            keep = (
                                (labels > 0)
                                & keep_lut[labels]
                            )

                        retained_pixels = int(keep.sum())

                        if component_sizes.size:
                            retained_patch_count = int(
                                (component_sizes >= pmin).sum()
                            )
                        else:
                            retained_patch_count = 0

                        retained_pixels_global[pmin] += retained_pixels
                        retained_patches_global[pmin] += retained_patch_count

                        for code in SELECTED_LULC:
                            n_code = int(
                                (keep & (arr == code)).sum()
                            )
                            retained_by_lulc_global[pmin][code] += n_code

                        # Write all Pmin scenarios, including Pmin=1 after
                        # deterministic country assignment.
                        if retained_pixels > 0:
                            dst = dsts[pmin]
                            out_arr = dst.read(1, window=win)

                            # Do not erase anything already written by another
                            # country's overlapping bounding box.
                            out_arr[keep] = arr[keep].astype(np.uint8)

                            dst.write(
                                out_arr,
                                1,
                                window=win,
                            )

                        country_rows.append([
                            window_name,
                            country_name,
                            pmin,
                            n_country,
                            n_country * PIXEL_AREA_HA,
                            int(nlabels),
                            retained_pixels,
                            retained_pixels * PIXEL_AREA_HA,
                            pct(retained_pixels, n_country),
                            retained_patch_count,
                            (
                                retained_pixels / retained_patch_count
                                if retained_patch_count > 0
                                else np.nan
                            ),
                        ])

                    print(
                        f"  {country_index + 1:02d}/{len(countries):02d} "
                        f"{country_name}: "
                        f"{n_country:,} eligible px | "
                        f"{nlabels:,} patch(es)"
                    )

            # -----------------------------------------------------------------
            # COUNTRY-ID COVERAGE AUDIT
            # -----------------------------------------------------------------
            coverage_rows.append([
                window_name,
                source_pixels,
                coverage["assigned_pixels"],
                coverage["unassigned_pixels"],
                coverage["unassigned_pixels"] * PIXEL_AREA_HA,
                pct(coverage["assigned_pixels"], source_pixels),
                pct(coverage["unassigned_pixels"], source_pixels),
            ])

            print()
            print("Country-ID coverage after patch processing:")
            print(f"  Source eligible pixels:      {source_pixels:,}")
            print(f"  Assigned exactly once:       {coverage['assigned_pixels']:,}")
            print(f"  Unassigned:                  {coverage['unassigned_pixels']:,}")

            # By-LULC differences are expected only to the extent that some
            # Script-07 eligible cells are jurisdiction-unassigned.
            by_lulc_gap_total = 0
            for code in SELECTED_LULC:
                gap = (
                    source_by_lulc[code]
                    - coverage["by_lulc_assigned"][code]
                )
                if gap < 0:
                    raise RuntimeError(
                        f"{window_name}: country-ID assignment exceeds source "
                        f"count for LULC {code}."
                    )
                by_lulc_gap_total += gap

            if by_lulc_gap_total != coverage["unassigned_pixels"]:
                raise RuntimeError(
                    f"{window_name}: LULC-specific jurisdiction gaps do not "
                    "sum to the total unassigned-pixel count."
                )

            # -----------------------------------------------------------------
            # GLOBAL SUMMARY ROWS
            # -----------------------------------------------------------------
            for pmin in PMIN_VALUES:

                retained_pixels = retained_pixels_global[pmin]
                retained_area = retained_pixels * PIXEL_AREA_HA

                patch_base_pixels = coverage["assigned_pixels"]
                patch_base_area_ha = patch_base_pixels * PIXEL_AREA_HA

                removed_by_patch_pixels = patch_base_pixels - retained_pixels
                total_removed_from_script07 = source_pixels - retained_pixels

                summary_rows.append([
                    window_name,
                    pmin,
                    pmin * PIXEL_AREA_HA,
                    pmin == PRIMARY_PMIN,
                    source_pixels,
                    source_area_ha,
                    coverage["unassigned_pixels"],
                    coverage["unassigned_pixels"] * PIXEL_AREA_HA,
                    patch_base_pixels,
                    patch_base_area_ha,
                    total_patch_count,
                    retained_patches_global[pmin],
                    retained_pixels,
                    retained_area,
                    pct(retained_pixels, patch_base_pixels),
                    pct(retained_pixels, source_pixels),
                    removed_by_patch_pixels,
                    removed_by_patch_pixels * PIXEL_AREA_HA,
                    total_removed_from_script07,
                    total_removed_from_script07 * PIXEL_AREA_HA,
                    (
                        retained_pixels / retained_patches_global[pmin]
                        if retained_patches_global[pmin] > 0
                        else np.nan
                    ),
                    max_patch_pixels,
                    max_patch_pixels * PIXEL_AREA_HA,
                    str(out_paths[pmin]),
                ])

                for code, label in SELECTED_LULC.items():
                    n = retained_by_lulc_global[pmin][code]

                    assigned_lulc = coverage["by_lulc_assigned"][code]

                    lulc_rows.append([
                        window_name,
                        pmin,
                        code,
                        label,
                        source_by_lulc[code],
                        source_by_lulc[code] * PIXEL_AREA_HA,
                        source_by_lulc[code] - assigned_lulc,
                        assigned_lulc,
                        assigned_lulc * PIXEL_AREA_HA,
                        n,
                        n * PIXEL_AREA_HA,
                        pct(n, assigned_lulc),
                        pct(n, retained_pixels),
                    ])

                print(
                    f"Pmin={pmin:>2}: "
                    f"{retained_pixels:,} px | "
                    f"{retained_area:,.2f} ha | "
                    f"{pct(retained_pixels, coverage['assigned_pixels']):.3f}% "
                    f"of country-assigned base retained | "
                    f"{retained_patches_global[pmin]:,} retained patches"
                )

    # =========================================================================
    # WRITE TABLES
    # =========================================================================

    out_summary = (
        ECONOMIC_OUTPUT_DIR
        / "08_patch_feasibility_summary.csv"
    )

    with out_summary.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "window",
            "pmin_pixels",
            "pmin_area_ha",
            "is_primary_pmin",
            "script07_prepatch_pixels",
            "script07_prepatch_area_ha",
            "jurisdiction_unassigned_pixels",
            "jurisdiction_unassigned_area_ha",
            "country_assigned_patch_base_pixels",
            "country_assigned_patch_base_area_ha",
            "all_patch_count_pmin1",
            "retained_patch_count",
            "retained_pixels",
            "retained_area_ha",
            "pct_country_assigned_base_retained",
            "pct_script07_prepatch_area_retained",
            "removed_by_patch_threshold_pixels",
            "removed_by_patch_threshold_area_ha",
            "total_removed_from_script07_pixels",
            "total_removed_from_script07_area_ha",
            "mean_retained_patch_pixels",
            "largest_patch_pixels",
            "largest_patch_area_ha",
            "retained_raster",
        ])
        w.writerows(summary_rows)

    out_lulc = (
        ECONOMIC_OUTPUT_DIR
        / "08_patch_feasibility_by_lulc.csv"
    )

    with out_lulc.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "window",
            "pmin_pixels",
            "lulc_code",
            "lulc_label",
            "script07_prepatch_pixels",
            "script07_prepatch_area_ha",
            "jurisdiction_unassigned_pixels",
            "country_assigned_patch_base_pixels",
            "country_assigned_patch_base_area_ha",
            "retained_pixels",
            "retained_area_ha",
            "pct_country_assigned_lulc_base_retained",
            "pct_of_retained_portfolio_area",
        ])
        w.writerows(lulc_rows)

    out_country = (
        ECONOMIC_OUTPUT_DIR
        / "08_patch_feasibility_by_country.csv"
    )

    with out_country.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "window",
            "country",
            "pmin_pixels",
            "prepatch_pixels",
            "prepatch_area_ha",
            "all_patch_count_pmin1",
            "retained_pixels",
            "retained_area_ha",
            "pct_prepatch_area_retained",
            "retained_patch_count",
            "mean_retained_patch_pixels",
        ])
        w.writerows(country_rows)

    out_coverage = (
        ECONOMIC_OUTPUT_DIR
        / "08_patch_country_coverage_audit.csv"
    )

    with out_coverage.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "window",
            "script07_source_eligible_pixels",
            "country_id_assigned_pixels",
            "jurisdiction_unassigned_pixels",
            "jurisdiction_unassigned_area_ha",
            "pct_source_assigned",
            "pct_source_unassigned",
        ])
        w.writerows(coverage_rows)

    print()
    print("=" * 100)
    print("SCRIPT 08 COMPLETE — PATCH FEASIBILITY")
    print("=" * 100)
    print(f"Summary:    {out_summary}")
    print(f"By LULC:    {out_lulc}")
    print(f"By country: {out_country}")
    print(f"Coverage:   {out_coverage}")
    if unassigned_header_written:
        print(f"Unassigned: {unassigned_csv}")
    print()
    print("STATUS: PASS")
    print()
    print(
        "Next: inspect Pmin={1,10,25} attrition before assigning "
        "Verhoeven restoration costs."
    )


if __name__ == "__main__":
    main()
# %%
