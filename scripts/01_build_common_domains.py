#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
01_build_common_domains.py

Build common analysis-domain masks for seasonal robustness analysis.

Outputs
-------
1. State common domain:
   valid in Annual + Jan_Mar + Apr_Jun + Jul_Sep + Oct_Dec.
2. Trend common domain:
   valid in all five 3-class Trend-direction rasters.
3. Performance common domain:
   valid in all five 5-bin Performance rasters.
4. Joint common domain:
   State common ∩ Trend common ∩ Performance common ∩ valid 2022 LULC
   ∩ valid Country ID ∩ valid Ecoregion ID.

The script is read-only with respect to source rasters, never resamples, and is
safe to run from Jupyter/IPython because it uses parse_known_args() with
allow_abbrev=False.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import json
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Tuple
import sys

# Running a script by its full path puts scripts/ (not the project root) on
# sys.path. Make the sibling src/ package importable in CMD, Spyder, and
# independent stage execution, irrespective of the working directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


# =============================================================================
# 0. DEFAULT SETTINGS
# =============================================================================

DEFAULT_PROJECT_ROOT = Path(
    repository_path()
)

DEFAULT_CONFIG = DEFAULT_PROJECT_ROOT / "config" / "seasonal_analysis.yaml"

DEFAULT_INPUT_ROOT = Path(
    workspace_path('Produc_metrics')
)

DEFAULT_OUTPUT_ROOT = Path(
    workspace_path('analysis')
)

WINDOWS = [
    "Annual",
    "Jan_Mar",
    "Apr_Jun",
    "Jul_Sep",
    "Oct_Dec",
]

REFERENCE_WINDOW = "Annual"
BLOCK_SIZE = 512
UINT8_NODATA = 0
COMPRESS = "ZSTD"
ZSTD_LEVEL = 12

STATE_CLASSES = set(range(1,8))
TREND_CLASSES = {1, 2, 3}
PERFORMANCE_CLASSES = {1, 2, 3, 4, 5}
LULC_CLASSES = set(range(1, 12))


# =============================================================================
# 1. JUPYTER-SAFE ARGUMENT PARSING
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Build seasonal-robustness common analysis domains.",
        allow_abbrev=False,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="Optional seasonal_analysis.yaml path.",
    )

    parser.add_argument(
        "--input-root",
        type=str,
        default=None,
        help="Override input root containing STATE, TREND, PEFORM and MajorLULC.",
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override SeasonalRobustness output root.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing common-domain outputs.",
    )

    # IMPORTANT: Jupyter/IPython supplies its own kernel arguments.
    args, unknown = parser.parse_known_args()

    if unknown:
        print("[info] Ignoring environment arguments:")
        print("       " + " ".join(str(x) for x in unknown))

    return args


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(df: pd.DataFrame, path: Path) -> None:
    mkdir(path.parent)
    df.to_csv(path, index=False)
    print(f"[write] {path}")


def save_json(data: dict, path: Path) -> None:
    mkdir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"[write] {path}")


def exists_and_nonempty(path: Path) -> bool:
    try:
        return path.exists() and path.stat().st_size > 0
    except OSError:
        return False


def iter_windows(width: int, height: int, block_size: int = BLOCK_SIZE):
    for row_off in range(0, height, block_size):
        h = min(block_size, height - row_off)

        for col_off in range(0, width, block_size):
            w = min(block_size, width - col_off)

            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=w,
                height=h,
            )


# =============================================================================
# 3. OPTIONAL YAML CONFIG
# =============================================================================

def _walk_mapping_for_key(obj, candidate_keys):
    keys = {str(k).lower() for k in candidate_keys}

    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in keys:
                return value

        for value in obj.values():
            found = _walk_mapping_for_key(value, candidate_keys)
            if found is not None:
                return found

    elif isinstance(obj, list):
        for value in obj:
            found = _walk_mapping_for_key(value, candidate_keys)
            if found is not None:
                return found

    return None


def read_optional_yaml(config_path: Path) -> dict:
    if not config_path.exists():
        print(f"[config] YAML not found; using defaults: {config_path}")
        return {}

    try:
        import yaml
    except ImportError:
        print("[config] PyYAML not installed; using defaults/path overrides.")
        return {}

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    print(f"[config] Loaded: {config_path}")
    return data


def resolve_roots(args) -> Tuple[Path, Path, Path]:
    config_path = Path(args.config).expanduser()
    cfg = read_optional_yaml(config_path)

    cfg_input = _walk_mapping_for_key(
        cfg,
        [
            "input_root",
            "inputs_root",
            "produc_metrics",
            "product_metrics_root",
            "metrics_root",
        ],
    )

    cfg_output = _walk_mapping_for_key(
        cfg,
        [
            "output_root",
            "outputs_root",
            "seasonal_robustness_output_root",
            "analysis_output_root",
        ],
    )

    input_root = Path(
        args.input_root
        if args.input_root is not None
        else cfg_input
        if cfg_input is not None
        else DEFAULT_INPUT_ROOT
    )

    output_root = Path(
        args.output_root
        if args.output_root is not None
        else cfg_output
        if cfg_output is not None
        else DEFAULT_OUTPUT_ROOT
    )

    return config_path, input_root, output_root


# =============================================================================
# 4. INPUT PATHS
# =============================================================================

def state_path(input_root: Path, window: str) -> Path:
    # Three-year consensus Recent, ecological-parametric; the input_root is for Trend/Performance.
    from src.state3yr_config import state_path as _state3yr_path
    return _state3yr_path(window, "Recent")

def trend_primary_path(input_root: Path, window: str) -> Path:
    return (
        input_root
        / "TREND"
        / window
        / (
            "TrendNDVI_Trend_2001_2022_"
            f"TrendDirection3Class_PMKNW_{window}_EA250m.tif"
        )
    )


def performance_primary_path(input_root: Path, window: str) -> Path:
    return (
        input_root
        / "PEFORM"
        / window
        / (
            "PerfNDVI_Performance_2022_vs_Baseline_"
            f"Performance_class_5bin_{window}_EA250m.tif"
        )
    )


def lulc_2022_path(input_root: Path) -> Path:
    return input_root / "MajorLULC" / "LULC_major_reporting_2022_EA250m.tif"


def country_id_path(input_root: Path) -> Path:
    return input_root / "MajorLULC" / "Country_ID_EA250m.tif"


def ecoregion_id_path(input_root: Path) -> Path:
    return input_root / "MajorLULC" / "Ecoregion_ID_EA250m.tif"


def build_registry(input_root: Path) -> Dict[str, Dict[str, Path]]:
    return {
        "State": {w: state_path(input_root, w) for w in WINDOWS},
        "StateBaseline": {w: __import__("src.state3yr_config", fromlist=["state_path"]).state_path(w,"Baseline") for w in WINDOWS},
        "Trend": {w: trend_primary_path(input_root, w) for w in WINDOWS},
        "Performance": {w: performance_primary_path(input_root, w) for w in WINDOWS},
        "Context": {
            "lulc_2022": lulc_2022_path(input_root),
            "country_id": country_id_path(input_root),
            "ecoregion_id": ecoregion_id_path(input_root),
        },
    }


# =============================================================================
# 5. GRID VALIDATION
# =============================================================================

def raster_grid_signature(path: Path) -> dict:
    with rasterio.open(path) as src:
        return {
            "width": src.width,
            "height": src.height,
            "crs": src.crs,
            "transform": src.transform,
            "res": src.res,
        }


def validate_exact_grid(reference_path: Path, paths: Iterable[Path]) -> dict:
    ref = raster_grid_signature(reference_path)
    failures = []

    for path in paths:
        with rasterio.open(path) as src:
            errors = []

            if src.width != ref["width"]:
                errors.append(f"width {src.width} != {ref['width']}")

            if src.height != ref["height"]:
                errors.append(f"height {src.height} != {ref['height']}")

            if src.crs != ref["crs"]:
                errors.append(f"CRS {src.crs} != {ref['crs']}")

            if src.transform != ref["transform"]:
                errors.append("affine transform differs")

            if errors:
                failures.append({"path": str(path), "errors": "; ".join(errors)})

    if failures:
        msg = "\n".join(f"{r['path']}: {r['errors']}" for r in failures)
        raise ValueError(
            "One or more rasters do not match the reference grid:\n" + msg
        )

    return ref


# =============================================================================
# 6. VALIDITY LOGIC
# =============================================================================

def categorical_valid_mask(arr: np.ndarray, allowed_classes: set) -> np.ndarray:
    classes = np.asarray(sorted(allowed_classes), dtype=arr.dtype)
    return np.isin(arr, classes)


def positive_id_mask(arr: np.ndarray) -> np.ndarray:
    return arr > 0


# =============================================================================
# 7. OUTPUT PROFILE + VALIDATION
# =============================================================================

def common_domain_profile(reference_path: Path) -> dict:
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()

    profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=UINT8_NODATA,
        compress=COMPRESS,
        zstd_level=ZSTD_LEVEL,
        tiled=True,
        blockxsize=BLOCK_SIZE,
        blockysize=BLOCK_SIZE,
        BIGTIFF="IF_SAFER",
    )

    return profile


def validate_written_mask(path: Path, expected_ones: int) -> dict:
    value_counts = {0: 0, 1: 0}
    unexpected = {}
    block_failures = []

    with rasterio.open(path) as src:
        for block_index, window in src.block_windows(1):
            try:
                arr = src.read(1, window=window)
            except Exception as exc:
                block_failures.append(
                    {
                        "block": str(block_index),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            values, counts = np.unique(arr, return_counts=True)

            for value, n in zip(values, counts):
                value = int(value)
                n = int(n)

                if value in value_counts:
                    value_counts[value] += n
                else:
                    unexpected[value] = unexpected.get(value, 0) + n

    return {
        "path": str(path),
        "readable": len(block_failures) == 0,
        "block_failures": len(block_failures),
        "zero_pixels": value_counts[0],
        "one_pixels": value_counts[1],
        "unexpected_values": unexpected,
        "expected_one_pixels": int(expected_ones),
        "count_match": value_counts[1] == int(expected_ones),
    }


# =============================================================================
# 8. COMMON-DOMAIN BUILDER
# =============================================================================

def build_common_domains(
    input_root: Path,
    output_root: Path,
    force: bool = False,
):
    registry = build_registry(input_root)
    reference_path = registry["State"][REFERENCE_WINDOW]

    common_dir = mkdir(output_root / "outputs" / "common_domains")
    diagnostics_dir = mkdir(output_root / "outputs" / "diagnostics")

    outputs = {
        "State": common_dir / "01_common_domain_state_EA250m.tif",
        "StateBaseline": common_dir / "01_common_domain_state_baseline_EA250m.tif",
        "Trend": common_dir / "01_common_domain_trend_EA250m.tif",
        "Performance": common_dir / "01_common_domain_performance_EA250m.tif",
        "Joint": common_dir / "01_common_domain_joint_EA250m.tif",
    }

    # -------------------------------------------------------------------------
    # Required inputs
    # -------------------------------------------------------------------------
    all_required = []

    for metric in ["State", "StateBaseline", "Trend", "Performance"]:
        all_required.extend(registry[metric][w] for w in WINDOWS)

    all_required.extend(registry["Context"].values())

    missing = [p for p in all_required if not exists_and_nonempty(p)]

    if missing:
        raise FileNotFoundError(
            "Missing required common-domain input(s):\n"
            + "\n".join(str(p) for p in missing)
        )

    # -------------------------------------------------------------------------
    # Exact grid validation
    # -------------------------------------------------------------------------
    print("\n[grid] validating all inputs...")

    ref = validate_exact_grid(reference_path, all_required)
    width = ref["width"]
    height = ref["height"]

    with rasterio.open(reference_path) as src:
        xres, yres = src.res

    pixel_ha = abs(xres * yres) / 10000.0
    total_grid_pixels = width * height

    print(
        f"[grid] PASS | {width:,} x {height:,} | "
        f"pixel area={pixel_ha:.6f} ha"
    )

    # -------------------------------------------------------------------------
    # Existing output protection
    # -------------------------------------------------------------------------
    if not force:
        existing = [p for p in outputs.values() if exists_and_nonempty(p)]

        if existing:
            raise FileExistsError(
                "One or more common-domain outputs already exist.\n"
                "Run with --force to rebuild them:\n"
                + "\n".join(str(p) for p in existing)
            )

    profile = common_domain_profile(reference_path)

    metric_window_valid_counts = {
        metric: {w: 0 for w in WINDOWS}
        for metric in ["State", "StateBaseline", "Trend", "Performance"]
    }

    common_counts = {
        "State": 0,
        "StateBaseline": 0,
        "Trend": 0,
        "Performance": 0,
        "Joint": 0,
    }

    context_valid_counts = {
        "lulc_2022": 0,
        "country_id": 0,
        "ecoregion_id": 0,
    }

    blocks = list(iter_windows(width, height, BLOCK_SIZE))
    n_blocks = len(blocks)
    t0 = time.perf_counter()

    print("\n" + "=" * 100)
    print("BUILDING COMMON ANALYSIS DOMAINS")
    print("=" * 100)
    print(f"Blocks : {n_blocks:,}")
    print(f"Force  : {force}")

    # =========================================================================
    # OPEN ALL INPUTS / OUTPUTS
    # =========================================================================
    with ExitStack() as stack:
        srcs = {
            metric: {
                w: stack.enter_context(rasterio.open(registry[metric][w]))
                for w in WINDOWS
            }
            for metric in ["State", "StateBaseline", "Trend", "Performance"]
        }

        src_lulc = stack.enter_context(
            rasterio.open(registry["Context"]["lulc_2022"])
        )
        src_country = stack.enter_context(
            rasterio.open(registry["Context"]["country_id"])
        )
        src_ecoregion = stack.enter_context(
            rasterio.open(registry["Context"]["ecoregion_id"])
        )

        # Exactly one writer per common-domain raster.
        dsts = {
            name: stack.enter_context(
                rasterio.open(path, "w", **profile)
            )
            for name, path in outputs.items()
        }

        # =====================================================================
        # BLOCK LOOP
        # =====================================================================
        for i, win in enumerate(blocks, start=1):
            # -----------------------------------------------------------------
            # State common domain
            # -----------------------------------------------------------------
            state_valid = []

            for w in WINDOWS:
                arr = srcs["State"][w].read(1, window=win)
                valid = categorical_valid_mask(arr, STATE_CLASSES)
                state_valid.append(valid)
                metric_window_valid_counts["State"][w] += int(valid.sum())

            state_common = np.logical_and.reduce(state_valid)
            historical_valid = []
            for w in WINDOWS:
                arr = srcs["StateBaseline"][w].read(1, window=win)
                valid = categorical_valid_mask(arr, STATE_CLASSES)
                historical_valid.append(valid)
                metric_window_valid_counts["StateBaseline"][w] += int(valid.sum())
            state_historical_common = np.logical_and.reduce(historical_valid)

            # -----------------------------------------------------------------
            # Trend common domain
            # -----------------------------------------------------------------
            trend_valid = []

            for w in WINDOWS:
                arr = srcs["Trend"][w].read(1, window=win)
                valid = categorical_valid_mask(arr, TREND_CLASSES)
                trend_valid.append(valid)
                metric_window_valid_counts["Trend"][w] += int(valid.sum())

            trend_common = np.logical_and.reduce(trend_valid)

            # -----------------------------------------------------------------
            # Performance common domain
            # -----------------------------------------------------------------
            performance_valid = []

            for w in WINDOWS:
                arr = srcs["Performance"][w].read(1, window=win)
                valid = categorical_valid_mask(arr, PERFORMANCE_CLASSES)
                performance_valid.append(valid)
                metric_window_valid_counts["Performance"][w] += int(valid.sum())

            performance_common = np.logical_and.reduce(performance_valid)

            # -----------------------------------------------------------------
            # Context validity
            # -----------------------------------------------------------------
            lulc = src_lulc.read(1, window=win)
            country = src_country.read(1, window=win)
            ecoregion = src_ecoregion.read(1, window=win)

            valid_lulc = categorical_valid_mask(lulc, LULC_CLASSES)
            valid_country = positive_id_mask(country)
            valid_ecoregion = positive_id_mask(ecoregion)

            context_valid_counts["lulc_2022"] += int(valid_lulc.sum())
            context_valid_counts["country_id"] += int(valid_country.sum())
            context_valid_counts["ecoregion_id"] += int(valid_ecoregion.sum())

            # -----------------------------------------------------------------
            # Joint common domain
            # -----------------------------------------------------------------
            joint_common = (
                state_common
                & state_historical_common
                & trend_common
                & performance_common
                & valid_lulc
                & valid_country
                & valid_ecoregion
            )

            masks = {
                "State": state_common,
                "StateBaseline": state_historical_common,
                "Trend": trend_common,
                "Performance": performance_common,
                "Joint": joint_common,
            }

            # -----------------------------------------------------------------
            # Write each output once
            # -----------------------------------------------------------------
            for name, mask in masks.items():
                common_counts[name] += int(mask.sum())
                dsts[name].write(mask.astype(np.uint8), 1, window=win)

            if i % 50 == 0 or i == n_blocks:
                print(
                    f"[common domains] {i:,}/{n_blocks:,} blocks | "
                    f"State={common_counts['State']:,} | "
                    f"Trend={common_counts['Trend']:,} | "
                    f"Performance={common_counts['Performance']:,} | "
                    f"Joint={common_counts['Joint']:,} | "
                    f"elapsed={fmt_seconds(time.perf_counter() - t0)}"
                )

    # =========================================================================
    # ALL WRITERS CLOSED HERE
    # =========================================================================
    print("\n[post-close validation]")

    validation_rows = []

    for name, path in outputs.items():
        result = validate_written_mask(path, common_counts[name])

        validation_rows.append({"domain": name, **result})

        passed = (
            result["readable"]
            and result["count_match"]
            and not result["unexpected_values"]
        )

        print(
            f"  {'PASS' if passed else 'FAIL'} | "
            f"{name:<12} | ones={result['one_pixels']:,} | {path.name}"
        )

    validation_df = pd.DataFrame(validation_rows)
    validation_csv = diagnostics_dir / "01_common_domain_output_validation.csv"
    save_csv(validation_df, validation_csv)

    failed = validation_df[
        (~validation_df["readable"])
        | (~validation_df["count_match"])
        | (validation_df["unexpected_values"].astype(str) != "{}")
    ]

    if not failed.empty:
        raise RuntimeError(
            "One or more common-domain rasters failed post-close validation.\n"
            f"Inspect: {validation_csv}"
        )

    # =========================================================================
    # SUMMARY TABLE
    # =========================================================================
    rows = []

    for metric in ["State", "StateBaseline", "Trend", "Performance"]:
        common_pixels = common_counts[metric]

        for w in WINDOWS:
            original_valid = metric_window_valid_counts[metric][w]
            excluded = original_valid - common_pixels

            rows.append(
                {
                    "domain_type": "metric_common_domain",
                    "metric": metric,
                    "window": w,
                    "original_valid_pixels": original_valid,
                    "common_domain_pixels": common_pixels,
                    "pixels_excluded_by_common_domain": excluded,
                    "retained_pct": (
                        common_pixels / original_valid * 100.0
                        if original_valid > 0
                        else np.nan
                    ),
                    "original_valid_area_ha": original_valid * pixel_ha,
                    "common_domain_area_ha": common_pixels * pixel_ha,
                    "pixel_area_ha": pixel_ha,
                }
            )

    rows.append(
        {
            "domain_type": "joint_common_domain",
            "metric": "Joint",
            "window": "All metrics + context",
            "original_valid_pixels": total_grid_pixels,
            "common_domain_pixels": common_counts["Joint"],
            "pixels_excluded_by_common_domain": (
                total_grid_pixels - common_counts["Joint"]
            ),
            "retained_pct": (
                common_counts["Joint"] / total_grid_pixels * 100.0
            ),
            "original_valid_area_ha": total_grid_pixels * pixel_ha,
            "common_domain_area_ha": common_counts["Joint"] * pixel_ha,
            "pixel_area_ha": pixel_ha,
        }
    )

    for context_name, valid_pixels in context_valid_counts.items():
        rows.append(
            {
                "domain_type": "context_validity",
                "metric": context_name,
                "window": "Fixed",
                "original_valid_pixels": valid_pixels,
                "common_domain_pixels": np.nan,
                "pixels_excluded_by_common_domain": total_grid_pixels - valid_pixels,
                "retained_pct": valid_pixels / total_grid_pixels * 100.0,
                "original_valid_area_ha": valid_pixels * pixel_ha,
                "common_domain_area_ha": np.nan,
                "pixel_area_ha": pixel_ha,
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_csv = diagnostics_dir / "01_common_domain_summary.csv"
    save_csv(summary_df, summary_csv)

    metadata = {
        "script": "01_build_common_domains.py",
        "timestamp": now(),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "reference_raster": str(reference_path),
        "windows": WINDOWS,
        "width": width,
        "height": height,
        "crs": str(ref["crs"]),
        "resolution": [float(ref["res"][0]), float(ref["res"][1])],
        "pixel_area_ha": pixel_ha,
        "total_grid_pixels": total_grid_pixels,
        "common_domain_pixels": {k: int(v) for k, v in common_counts.items()},
        "outputs": {k: str(v) for k, v in outputs.items()},
        "summary_csv": str(summary_csv),
        "validation_csv": str(validation_csv),
    }

    save_json(
        metadata,
        diagnostics_dir / "01_common_domain_run_metadata.json",
    )

    print("\n" + "=" * 100)
    print("COMMON-DOMAIN SUMMARY")
    print("=" * 100)

    for name in ["State", "Trend", "Performance", "Joint"]:
        pixels = common_counts[name]
        print(
            f"{name:<12}: {pixels:>15,} pixels | "
            f"{pixels * pixel_ha:>18,.2f} ha"
        )

    print("\nOutputs:")
    for name, path in outputs.items():
        print(f"  {name:<12}: {path}")

    print(f"  Summary     : {summary_csv}")
    print(f"  Validation  : {validation_csv}")

    return summary_df, validation_df


# =============================================================================
# 9. MAIN
# =============================================================================

def main():
    args = parse_args()
    config_path, input_root, output_root = resolve_roots(args)

    print("\n" + "=" * 100)
    print("SEASONAL ROBUSTNESS — BUILD COMMON DOMAINS")
    print("=" * 100)
    print(f"Start       : {now()}")
    print(f"Config      : {config_path}")
    print(f"Input root  : {input_root}")
    print(f"Output root : {output_root}")
    print(f"Force       : {args.force}")

    build_common_domains(
        input_root=input_root,
        output_root=output_root,
        force=args.force,
    )

    print("\nSTATUS: PASS")
    print(
        "Metric-specific and joint common analysis domains were built "
        "and validated successfully."
    )


if __name__ == "__main__":
    main()

# %%
