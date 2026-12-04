#!/usr/bin/env python3
"""
Africa 3-year STATE consensus, 5 temporal representations × 4 benchmark variants.

Inputs (per season):
    State_<year>_<ecological|policy>_<parametric|quantile>_<Season>_EA250m.tif
    State_class_lookup_<Season>.csv

Analysis windows:
    Baseline: 2001, 2002, 2003
    Recent:   2020, 2021, 2022

Output categorical classes (0 is NoData):
    1 Persistent Poor   : 3/3 Poor
    2 Majority Poor     : 2/3 Poor
    3 Persistent Fair   : 3/3 Fair
    4 Majority Fair     : 2/3 Fair
    5 Persistent Good   : 3/3 Good
    6 Majority Good     : 2/3 Good
    7 Mixed / No majority: 1 Poor + 1 Fair + 1 Good

Runs in raster windows to limit RAM use. Does NOT use LULC.
Requires: numpy, rasterio

Usage:
    python -m foundation.state_consensus

If the source legend cannot be detected from the CSV, edit RAW_CLASS_CODES_OVERRIDE
using the ORIGINAL source raster values, NOT the seven output codes.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import csv
import logging
import math
import re
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
from rasterio.windows import Window
#%%

# ============================================================================
# USER CONFIGURATION
# ============================================================================
ROOT = Path(workspace_path('Codes/Africa'))

SEASON_FOLDERS = {
    "Annual": "STATE_NDVI_Africa_Loop_Annual",
    "Jan_Mar": "STATE_NDVI_Africa_Loop_Jan_Mar",
    "Apr_Jun": "STATE_NDVI_Africa_Loop_Apr_Jun",
    "Jul_Sep": "STATE_NDVI_Africa_Loop_Jul_Sep",
    "Oct_Dec": "STATE_NDVI_Africa_Loop_Oct_Dec",
}

PERIODS = {
    "Baseline": (2001, 2002, 2003),
    "Recent": (2020, 2021, 2022),
}

# Set to ("Annual",) to run a pilot before running all five seasons.
SEASONS_TO_PROCESS = tuple(SEASON_FOLDERS)

REFERENCE_TYPES = ("ecological", "policy")
CLASSIFICATION_METHODS = ("parametric", "quantile")
OUTPUT_ROOT = ROOT / "STATE_3year_Consensus"

# IMPORTANT: Source codes are read from State_class_lookup_<Season>.csv.
# Set an override ONLY after checking the original lookup file.
# Example (ONLY IF YOUR ORIGINAL RASTERS USE THESE CODES):
# RAW_CLASS_CODES_OVERRIDE = {"Poor": 1, "Fair": 2, "Good": 3}
RAW_CLASS_CODES_OVERRIDE = None

# Supplementary NoData sentinel codes, only if NOT mapped to a State class.
# Raster dataset masks and declared NoData are respected as well.
EXTRA_NODATA_VALUES = (0, 255, -9999, -32768)

TILE_SIZE = 1024                  # read/write block size; reduce to 512 if needed
OUTPUT_BLOCK_SIZE = 512          # GTiff internal tiles, multiple of 16
PROGRESS_EVERY_N_TILES = 100     # set 0 to silence per-file progress
OVERWRITE_EXISTING = True       # False: skip previously completed outputs


# ============================================================================
# CATEGORICAL LEGEND
# ============================================================================
CLASS_NAMES = {
    1: "Persistent Poor (3/3)",
    2: "Majority Poor (2/3)",
    3: "Persistent Fair (3/3)",
    4: "Majority Fair (2/3)",
    5: "Persistent Good (3/3)",
    6: "Majority Good (2/3)",
    7: "Mixed / No dominant State (1/1/1)",
}
CLASS_COLORS = {
    0: (0, 0, 0, 0),
    1: (137, 28, 45, 255),
    2: (233, 125, 116, 255),
    3: (184, 137, 60, 255),
    4: (248, 208, 112, 255),
    5: (30, 111, 72, 255),
    6: (139, 194, 142, 255),
    7: (141, 146, 153, 255),
}

LOG = logging.getLogger("state3y")


def configure_logging() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    handler_console = logging.StreamHandler(sys.stdout)
    handler_console.setFormatter(fmt)
    handler_file = logging.FileHandler(OUTPUT_ROOT / "run_log.txt", mode="w", encoding="utf-8")
    handler_file.setFormatter(fmt)
    LOG.addHandler(handler_console)
    LOG.addHandler(handler_file)


def elapsed(start: float) -> str:
    seconds = perf_counter() - start
    return f"{seconds:.1f}s ({seconds / 60:.2f}min)"


def input_folder(season: str) -> Path:
    return ROOT / SEASON_FOLDERS[season] / "DATA_PRODUCTS" / "STATE" / season


def input_path(season: str, year: int, ref: str, method: str) -> Path:
    return input_folder(season) / f"State_{year}_{ref}_{method}_{season}_EA250m.tif"


def output_path(season: str, period: str, ref: str, method: str) -> Path:
    years = PERIODS[period]
    return (OUTPUT_ROOT / season /
            f"State3yr_{period}_{years[0]}_{years[-1]}_{ref}_{method}_{season}_EA250m.tif")


def _integer_or_none(raw: str):
    value = str(raw).strip()
    if re.fullmatch(r"[-+]?\d+(?:\.0+)?", value):
        return int(float(value))
    return None


def parse_lookup_csv(path: Path) -> dict[str, int]:
    """Interpret common (class/code, class/label) CSV structures; reject ambiguity."""
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Lookup has no CSV header: {path}")
        headers = [str(x).strip() for x in reader.fieldnames]
        rows = list(reader)

    code_names = {
        "code", "value", "class_value", "class_code", "classid", "class_id",
        "state_code", "state_value", "pixel_value", "raster_value",
        "raster_code", "id", "state_id", "dn", "grid_code",
    }
    label_names = {
        "class", "state", "label", "name", "class_name", "class_label",
        "state_label", "state_name", "meaning", "description", "category",
        "state_class", "class_description", "state_description",
    }
    codes = [h for h in headers if h.lower().replace(" ", "_") in code_names]
    labels = [h for h in headers if h.lower().replace(" ", "_") in label_names]

    # Permit an unconventional label column, but avoid classifying a text-heavy row
    # ambiguously (e.g. multiple mentions of Poor, Fair and Good).
    if not labels:
        labels = [h for h in headers if h not in codes]

    mapping: dict[str, int] = {}
    for row in rows:
        tokens = set()
        for label_col in labels:
            value = str(row.get(label_col, "") or "")
            tokens.update(re.findall(r"\b(poor|fair|good)\b", value.lower()))
        if len(tokens) != 1:
            continue
        category = next(iter(tokens)).capitalize()

        candidates = [_integer_or_none(row.get(k, "")) for k in codes]
        candidates = [c for c in candidates if c is not None]
        if not codes:
            # Fallback only if exactly one integer cell in the row.
            candidates = [_integer_or_none(v) for v in row.values()]
            candidates = [c for c in candidates if c is not None]
        distinct = set(candidates)
        if len(distinct) != 1:
            continue
        code = next(iter(distinct))
        if category in mapping and mapping[category] != code:
            raise ValueError(f"Conflicting {category} source codes in {path}: "
                             f"{mapping[category]} versus {code}")
        mapping[category] = code

    if set(mapping) != {"Poor", "Fair", "Good"} or len(set(mapping.values())) != 3:
        preview = "\n".join(path.read_text(encoding="utf-8-sig").splitlines()[:8])
        raise ValueError(
            f"Could not reliably extract all three raw class codes from:\n{path}\n"
            f"Found: {mapping}\nCSV preview:\n{preview}\n"
            "Please inspect the original State_class_lookup CSV, then explicitly set "
            'RAW_CLASS_CODES_OVERRIDE = {"Poor": <code>, "Fair": <code>, "Good": <code>} '
            "at the top of this script. The output codes 1..7 are different."
        )
    return mapping


def source_codes_for_season(season: str) -> dict[str, int]:
    if RAW_CLASS_CODES_OVERRIDE is not None:
        mapping = dict(RAW_CLASS_CODES_OVERRIDE)
        if set(mapping) != {"Poor", "Fair", "Good"} or len(set(mapping.values())) != 3:
            raise ValueError("RAW_CLASS_CODES_OVERRIDE must specify three unique integer codes.")
        return mapping
    path = input_folder(season) / f"State_class_lookup_{season}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Source-class lookup not found: {path}. "
                                "Set RAW_CLASS_CODES_OVERRIDE only if you have verified the source codes.")
    return parse_lookup_csv(path)


def check_inventory() -> None:
    missing = []
    for season in SEASONS_TO_PROCESS:
        for period, years in PERIODS.items():
            for ref in REFERENCE_TYPES:
                for method in CLASSIFICATION_METHODS:
                    missing.extend(str(path) for year in years
                                   if not (path := input_path(season, year, ref, method)).is_file())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} expected input raster(s) not found. First 25:\n" +
            "\n".join(missing[:25]) +
            "\nCheck folder and filename conventions before running."
        )


def check_matching_grids(readers: list, paths: list[Path]) -> None:
    ref = readers[0]
    if ref.count != 1:
        raise ValueError(f"Expected one band: {paths[0]}")
    for other, path in zip(readers[1:], paths[1:]):
        if other.count != 1 or (
            other.crs != ref.crs or other.width != ref.width or
            other.height != ref.height or other.transform != ref.transform
        ):
            raise ValueError(
                "Input grids differ (CRS, dimensions, transform or band count). "
                f"Refusing silent resampling: {paths[0]} versus {path}"
            )


def compute_pixel_area_m2(reader) -> float:
    """Planar area if projected with metre-convertible axes; NaN otherwise."""
    if reader.crs is None or not reader.crs.is_projected:
        return math.nan
    try:
        # rasterio CRS.linear_units_factor returns (unit-name, metres-per-unit)
        _, metres_per_unit = reader.crs.linear_units_factor
        det = abs(reader.transform.a * reader.transform.e -
                  reader.transform.b * reader.transform.d)
        return det * metres_per_unit**2
    except (AttributeError, TypeError, ValueError):
        return math.nan


def iter_windows(width: int, height: int, tile_size: int):
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            yield Window(x, y, min(tile_size, width - x), min(tile_size, height - y))


def classify_three(a, b, c, valid, codes: dict[str, int]) -> np.ndarray:
    """Vectorised 3-year consensus, exact votes (3, 2, or 1+1+1)."""
    poor = (a == codes["Poor"]).astype(np.uint8)
    poor += (b == codes["Poor"])
    poor += (c == codes["Poor"])
    fair = (a == codes["Fair"]).astype(np.uint8)
    fair += (b == codes["Fair"])
    fair += (c == codes["Fair"])
    good = (a == codes["Good"]).astype(np.uint8)
    good += (b == codes["Good"])
    good += (c == codes["Good"])

    out = np.zeros(a.shape, dtype=np.uint8)
    out[valid & (poor == 3)] = 1
    out[valid & (poor == 2)] = 2
    out[valid & (fair == 3)] = 3
    out[valid & (fair == 2)] = 4
    out[valid & (good == 3)] = 5
    out[valid & (good == 2)] = 6
    out[valid & (poor == 1) & (fair == 1) & (good == 1)] = 7

    if np.any(valid & (out == 0)):
        raise AssertionError("A fully valid three-year combination was left unclassified.")
    return out


def make_valid_mask(data: np.ndarray, reader, window: Window,
                    allowed_codes: frozenset[int], path: Path) -> np.ndarray:
    is_valid = reader.read_masks(1, window=window) > 0
    if np.issubdtype(data.dtype, np.floating):
        is_valid &= np.isfinite(data)
    # Missing values without declared GDAL nodata/mask are handled explicitly,
    # but source classes may legitimately include 0; never remove mapped codes.
    for nodata in EXTRA_NODATA_VALUES:
        if nodata not in allowed_codes:
            is_valid &= data != nodata

    unknown = is_valid & ~np.isin(data, list(allowed_codes))
    if np.any(unknown):
        unknown_values = np.unique(data[unknown])[:20].tolist()
        raise ValueError(
            f"Unexpected raster codes in {path}: {unknown_values}. "
            f"Recognised State codes: {sorted(allowed_codes)}. "
            "Inspect the source lookup and raster NoData metadata."
        )
    return is_valid


def save_legend():
    path = OUTPUT_ROOT / "state_3year_class_lookup.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("code", "label", "vote_pattern", "hex_color"))
        writer.writeheader()
        patterns = {1: "PPP", 2: "PPF / PPG", 3: "FFF", 4: "FFP / FFG",
                    5: "GGG", 6: "GGP / GGF", 7: "PFG (any order)"}
        for code, label in CLASS_NAMES.items():
            red, green, blue, _ = CLASS_COLORS[code]
            writer.writerow({"code": code, "label": label, "vote_pattern": patterns[code],
                             "hex_color": f"#{red:02X}{green:02X}{blue:02X}"})


def process_one(season: str, period: str, ref: str, method: str,
                codes: dict[str, int]) -> tuple[list[dict], dict]:
    paths = [input_path(season, year, ref, method) for year in PERIODS[period]]
    dest = output_path(season, period, ref, method)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary_dest = dest.with_suffix(".partial.tif")
    if temporary_dest.exists():
        temporary_dest.unlink()  # stale output from an interrupted attempt
    if dest.exists() and not OVERWRITE_EXISTING:
        raise RuntimeError(
            "OVERWRITE_EXISTING=False with an existing output is unsupported for summaries, "
            f"since summaries must reflect the actual output: {dest}. "
            "Set OVERWRITE_EXISTING=True or delete the previous output."
        )

    timer = perf_counter()
    LOG.info("START  %-8s %-8s %-10s %-11s", season, period, ref, method)
    allowed = frozenset(codes.values())
    totals = np.zeros(8, dtype=np.int64)

    with ExitStack() as stack:
        readers = [stack.enter_context(rasterio.open(p)) for p in paths]
        check_matching_grids(readers, paths)
        for reader, path in zip(readers, paths):
            if reader.nodata is not None and reader.nodata in allowed:
                raise ValueError(
                    f"Source class code collides with declared NoData ({reader.nodata}): {path}. "
                    "The input raster metadata must be corrected before classifying."
                )
        src = readers[0]
        px_area = compute_pixel_area_m2(src)
        if not math.isfinite(px_area):
            LOG.warning("Grid is not a metre-based projected CRS; area columns will be blank: %s", paths[0])
        elif not math.isclose(px_area, 62500.0, rel_tol=0.01):
            LOG.warning("Pixel area = %.3f m2 (not nominal 250 m x 250 m). Using actual grid.", px_area)

        profile = src.profile.copy()
        profile.update(
            driver="GTiff", count=1, dtype="uint8", nodata=0,
            tiled=True, blockxsize=OUTPUT_BLOCK_SIZE, blockysize=OUTPUT_BLOCK_SIZE,
            compress="deflate", zlevel=4, predictor=2, BIGTIFF="IF_SAFER",
            interleave="band",
        )
        # No intermediate full-Africa arrays; only one tile is held at a time.
        with rasterio.open(temporary_dest, "w", **profile) as target:
            target.set_band_description(1, f"{period} State consensus 3-year")
            target.update_tags(
                season=season, period=period, input_years=",".join(map(str, PERIODS[period])),
                reference=ref, method=method, code_1=CLASS_NAMES[1], code_2=CLASS_NAMES[2],
                code_3=CLASS_NAMES[3], code_4=CLASS_NAMES[4], code_5=CLASS_NAMES[5],
                code_6=CLASS_NAMES[6], code_7=CLASS_NAMES[7],
                source_class_codes=",".join(f"{k}:{v}" for k, v in codes.items()),
                interpretation="3-year State vote; not a land-cover or degradation-trend classification",
            )
            target.write_colormap(1, CLASS_COLORS)
            ncols = math.ceil(src.width / TILE_SIZE)
            nrows = math.ceil(src.height / TILE_SIZE)
            ntiles = ncols * nrows
            for tile_idx, window in enumerate(iter_windows(src.width, src.height, TILE_SIZE), 1):
                arrays = [r.read(1, window=window) for r in readers]
                valid = np.ones(arrays[0].shape, dtype=bool)
                for array, reader, path in zip(arrays, readers, paths):
                    valid &= make_valid_mask(array, reader, window, allowed, path)
                out = classify_three(arrays[0], arrays[1], arrays[2], valid, codes)
                target.write(out, 1, window=window)
                totals += np.bincount(out.ravel(), minlength=8)[:8]
                if PROGRESS_EVERY_N_TILES and (
                    tile_idx % PROGRESS_EVERY_N_TILES == 0 or tile_idx == ntiles
                ):
                    LOG.info("  %s %s %s %s: %d/%d tiles (%.1f%%), elapsed %s",
                             season, period, ref, method, tile_idx, ntiles,
                             100.0 * tile_idx / ntiles, elapsed(timer))

    # Completed outputs replace existing files only when all tiles succeed.
    temporary_dest.replace(dest)
    valid_count = int(totals[1:].sum())
    all_count = int(totals.sum())
    hectares_per_pixel = px_area / 10000.0 if math.isfinite(px_area) else math.nan
    long_rows = []
    wide_row = {
        "season": season, "period": period,
        "start_year": PERIODS[period][0], "end_year": PERIODS[period][-1],
        "reference": ref, "method": method,
        "valid_pixels": valid_count, "nodata_pixels": int(totals[0]),
        "total_pixels": all_count,
        "valid_coverage_pct": round(100.0 * valid_count / all_count, 4) if all_count else math.nan,
        "pixel_area_m2": px_area,
        "valid_area_mha": valid_count * hectares_per_pixel / 1_000_000,
        "source_poor_code": codes["Poor"],
        "source_fair_code": codes["Fair"],
        "source_good_code": codes["Good"],
        "output_raster": str(dest),
    }
    for class_code, class_label in CLASS_NAMES.items():
        n = int(totals[class_code])
        area_mha = n * hectares_per_pixel / 1_000_000
        percent = 100.0 * n / valid_count if valid_count else math.nan
        long_rows.append({
            "season": season, "period": period,
            "start_year": PERIODS[period][0], "end_year": PERIODS[period][-1],
            "reference": ref, "method": method,
            "class_code": class_code, "class_label": class_label,
            "pixel_count": n, "area_ha": n * hectares_per_pixel,
            "area_mha": area_mha, "percent_of_valid_area": percent,
            "valid_pixels": valid_count, "nodata_pixels": int(totals[0]),
            "total_valid_area_mha": valid_count * hectares_per_pixel / 1_000_000,
            "output_raster": str(dest),
        })
        wide_row[f"class{class_code}_pixels"] = n
        wide_row[f"class{class_code}_mha"] = area_mha
        wide_row[f"class{class_code}_pct"] = percent

    wide_row["all_persistent_pixels"] = int(totals[1] + totals[3] + totals[5])
    wide_row["all_majority_pixels"] = int(totals[2] + totals[4] + totals[6])
    wide_row["mixed_pixels"] = int(totals[7])
    wide_row["elapsed_seconds"] = round(perf_counter() - timer, 2)
    LOG.info("DONE   %-8s %-8s %-10s %-11s | valid=%s | %.3f Mha | runtime %s",
             season, period, ref, method, f"{valid_count:,}",
             wide_row["valid_area_mha"], elapsed(timer))
    return long_rows, wide_row


def write_dict_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    headers = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure_logging()
    start = perf_counter()
    LOG.info("Africa three-year STATE consensus started at %s", datetime.now().isoformat(timespec="seconds"))
    LOG.info("Input root: %s", ROOT)
    LOG.info("Output root: %s", OUTPUT_ROOT)
    LOG.info("Source rasters are READ ONLY. No LULC is consulted.")

    step_start = perf_counter()
    check_inventory()
    code_maps = {season: source_codes_for_season(season) for season in SEASONS_TO_PROCESS}
    for season, mapping in code_maps.items():
        LOG.info("Raw source class codes (%s): %s", season, mapping)
    save_legend()
    LOG.info("STAGE 1 (inventory, lookup, legend): %s", elapsed(step_start))

    all_long = []
    all_wide = []
    for season, codes in code_maps.items():
        stage_start = perf_counter()
        season_long = []
        season_wide = []
        for period in PERIODS:
            period_start = perf_counter()
            for ref in REFERENCE_TYPES:
                for method in CLASSIFICATION_METHODS:
                    long_rows, wide_row = process_one(season, period, ref, method, codes)
                    season_long.extend(long_rows)
                    season_wide.append(wide_row)
            LOG.info("STAGE %-8s %-8s finished: %s", season, period, elapsed(period_start))
        write_dict_csv(OUTPUT_ROOT / season / f"summary_long_{season}.csv", season_long)
        write_dict_csv(OUTPUT_ROOT / season / f"summary_wide_{season}.csv", season_wide)
        all_long.extend(season_long)
        all_wide.extend(season_wide)
        # Flush combined summaries after each season: retained if a subsequent job fails.
        write_dict_csv(OUTPUT_ROOT / "summary_all_seasons_long.csv", all_long)
        write_dict_csv(OUTPUT_ROOT / "summary_all_seasons_wide.csv", all_wide)
        LOG.info("SEASON %-8s finished, including CSV writing: %s", season, elapsed(stage_start))

    LOG.info("COMPLETE: %d rasters, %d class-statistic rows, total %s",
             len(all_wide), len(all_long), elapsed(start))
    LOG.info("Final CSV files: %s", OUTPUT_ROOT)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG.exception("PROCESSING FAILED. Inspect the log and input-class lookup; no resampling was attempted.")
        raise

# %%



