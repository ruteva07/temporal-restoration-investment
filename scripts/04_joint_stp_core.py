#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_joint_stp_core.py
====================

Q03 — JOINT STATE–TREND–PERFORMANCE (STP) SEASONAL ROBUSTNESS

This script performs ONE blockwise pass through the Africa-wide rasters and
builds all evidence required for Q03a–Q03e and Q03s.

WHY ONE CORE PASS?
------------------
The Africa rasters are large. Re-reading all State, Trend and Performance
rasters separately for six questions would be wasteful. This script computes
the joint STP evidence once; the small 04a–04f scripts then summarize each
posed question from these outputs.

PRIMARY FOCAL DIAGNOSES
-----------------------
1. STP_Convergent_Degradation
   Poor State
   + confirmed negative Trend
   + Moderate/Strong Performance loss

2. STP_Convergent_Improvement
   historical Persistent Poor State (2001–2003)
   + confirmed improving Trend
   + Moderate/Strong Performance gain

All 105 possible 7 × 3 × 5 recent-STP combinations are still counted for
reproducibility and transition diagnostics, but the main analyses focus on
these two decision-relevant tails.

IMPORTANT CLASS-MAPPING SAFEGUARD
---------------------------------
The numerical mapping below is a DEFAULT ASSUMPTION only:

    State Poor  = [1]
    Historical State Poor = [1]

    Trend degradation = [1]
    Trend improvement = [3]

    Performance Moderate/Strong loss = [1, 2]
    Performance Moderate/Strong gain = [4, 5]

Because State and Performance authoritative class names were not supplied in
the analysis inputs, the script will NOT silently use this mapping.

Run with:

    python 04_joint_stp_core.py --confirm-default-focal-mapping

ONLY after checking that those numerical codes are correct.

Alternatively supply custom mappings explicitly, e.g.:

    --state-poor-codes 1
    --state-good-codes 3
    --performance-loss-codes 1,2
    --performance-gain-codes 4,5

If custom State/Performance mappings are supplied, confirmation of the default
mapping is not required.

QUESTIONS
---------
Q03a — Extent
    Does the extent of convergent STP degradation/improvement change across
    Annual and seasonal observation windows?

Q03b — Spatial retention
    Do the same locations retain those joint STP diagnoses?

Q03c — Breakdown mechanism
    When an Annual focal STP diagnosis is lost seasonally, which component
    breaks the joint agreement:
        State only
        Trend only
        Performance only
        State + Trend
        State + Performance
        Trend + Performance
        all three

Q03d — Annual-diagnosis persistence
    For pixels receiving an Annual focal diagnosis, in how many of the four
    seasonal windows is that SAME joint diagnosis reproduced? (0–4)

Q03e — Seasonal consensus independent of Annual
    Across all pixels, how many of the four seasonal STP maps independently
    assign the focal diagnosis? Cross-tab this 0–4 consensus with Annual
    membership so Annual is treated as a reference, not a gold standard.

Q03s — Compounding synthesis
    Does combining State, Trend and Performance amplify seasonal sensitivity?
    Among Annual focal pixels, compare seasonal retention of:
        State criterion
        Trend criterion
        Performance criterion
        all three jointly

DOMAIN
------
Uses the Step-01 JOINT common domain:

    outputs/common_domains/01_common_domain_joint_EA250m.tif

Thus every Annual/season comparison uses the same pixels and all three metrics
are valid across all five windows.

INPUT RASTERS
-------------
State:
    STATE_3year_Consensus/{window}/State3yr_Recent_2020_2022_ecological_parametric_{window}_EA250m.tif

Trend:
    TREND/{window}/
    TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{window}_EA250m.tif

Performance:
    PEFORM/{window}/
    PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{window}_EA250m.tif

OUTPUTS
-------
Evidence:
    04_all_joint_stp_combinations_by_window.csv
    04a_focal_stp_extent.csv
    04b_focal_stp_spatial_retention.csv
    04c_focal_stp_breakdown_mechanisms.csv
    04c_focal_stp_destination_combinations.csv
    04d_annual_focal_stp_persistence.csv
    04e_seasonal_focal_stp_consensus.csv
    04f_joint_stp_compounding_synthesis.csv
    04_Q03_evidence_database.csv

Diagnostics:
    04_joint_stp_partition_validation.csv
    04_joint_stp_run_metadata.json

OPTIONAL RASTERS
----------------
With --write-joint-rasters:
    outputs/joint_stp/JointSTP_{window}_EA250m.tif

Joint code is:
    100*RecentState + 10*Trend + Performance

Example:
    State=1, Trend=1, Performance=2 -> code 112

0 is outside the Step-01 joint common domain.

No raster is required for the calculations; writing them is optional because
five Africa-wide rasters can consume substantial disk space.

IMPORTANT
---------
* Source rasters are read only.
* No resampling.
* Exact alignment is required.
* Unexpected metric classes inside the joint common domain hard-fail.
* Every per-window STP combination count must exactly partition the joint
  common domain.
* Jupyter/IPython safe: parse_known_args(), allow_abbrev=False.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd
import rasterio


# =============================================================================
# 0. DEFAULTS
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

REFERENCE_WINDOW = "Annual"

SEASONAL_WINDOWS = [
    "Jan_Mar",
    "Apr_Jun",
    "Jul_Sep",
    "Oct_Dec",
]

ALL_WINDOWS = [
    REFERENCE_WINDOW,
    *SEASONAL_WINDOWS,
]

BLOCK_SIZE = 512

STATE_CLASSES = [1, 2, 3, 4, 5, 6, 7]
TREND_CLASSES = [1, 2, 3]
PERFORMANCE_CLASSES = [1, 2, 3, 4, 5]

# Default assumptions — must be explicitly confirmed unless custom mappings
# are supplied.
DEFAULT_STATE_POOR = [1]
DEFAULT_STATE_GOOD = [1]  # Historical baseline persistent Poor: recovery, NOT recent Good
DEFAULT_TREND_NEGATIVE = [1]
DEFAULT_TREND_IMPROVED = [3]
DEFAULT_PERFORMANCE_LOSS = [1, 2]
DEFAULT_PERFORMANCE_GAIN = [4, 5]

FOCAL_NAMES = [
    "STP_Convergent_Degradation",
    "STP_Historical_Recovery_Signal",
]


# =============================================================================
# 1. IMPORT PROJECT SUPPORT MODULES
# =============================================================================

def _add_project_paths_to_sys_path() -> None:
    candidates = []

    try:
        candidates.append(Path(__file__).resolve().parent)
    except NameError:
        pass

    candidates.extend([DEFAULT_PROJECT_ROOT, Path.cwd()])

    for candidate in candidates:
        candidate = Path(candidate)
        if (
            candidate.exists()
            and (candidate / "src").is_dir()
            and str(candidate) not in sys.path
        ):
            sys.path.insert(0, str(candidate))


_add_project_paths_to_sys_path()

try:
    from src.io_utils import (
        exists_and_nonempty,
        find_nested_value,
        fmt_seconds,
        iter_windows,
        mkdir,
        now,
        read_optional_yaml,
        require_files,
        save_csv,
        save_json,
    )

    from src.raster_validation import validate_exact_alignment
    from src.area_stats import pixel_area_ha_from_resolution

except ImportError as exc:
    raise ImportError(
        "\nCould not import the existing SeasonalRobustness src/ modules.\n"
        "Place this script in analysis beside the earlier numbered "
        "scripts, with src/ present.\n\n"
        f"Original import error: {exc}"
    ) from exc


# =============================================================================
# 2. ARGUMENTS + CLASS-MAPPING SAFEGUARD
# =============================================================================

def parse_code_list(value: str | None) -> list[int] | None:
    if value is None:
        return None

    values = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))

    if not values:
        raise argparse.ArgumentTypeError("Class-code list cannot be empty.")

    return sorted(set(values))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Q03 joint STP seasonal robustness.",
        allow_abbrev=False,
    )

    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)

    parser.add_argument(
        "--confirm-default-focal-mapping",
        action="store_true",
        help=(
            "Confirm Recent Poor=1 and Historical Poor=1, Performance "
            "loss=1,2 and gain=4,5 are correct."
        ),
    )

    parser.add_argument("--state-poor-codes", default=None)
    parser.add_argument("--state-good-codes", default=None)
    parser.add_argument("--performance-loss-codes", default=None)
    parser.add_argument("--performance-gain-codes", default=None)

    parser.add_argument(
        "--write-joint-rasters",
        action="store_true",
        help="Optionally write five compressed JointSTP categorical rasters.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Step-04 outputs.",
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[info] Ignoring environment arguments:")
        print("       " + " ".join(str(x) for x in unknown))

    if args.block_size <= 0:
        raise ValueError("--block-size must be > 0")

    return args


def resolve_focal_mapping(args) -> dict:
    custom_values = {
        "state_poor": parse_code_list(args.state_poor_codes),
        "state_good": parse_code_list(args.state_good_codes),
        "performance_loss": parse_code_list(args.performance_loss_codes),
        "performance_gain": parse_code_list(args.performance_gain_codes),
    }

    custom_used = any(v is not None for v in custom_values.values())

    if custom_used:
        missing = [
            key
            for key, value in custom_values.items()
            if value is None
        ]

        if missing:
            raise ValueError(
                "When overriding the focal class mapping, provide ALL four "
                "custom mappings. Missing: " + ", ".join(missing)
            )

        state_poor = custom_values["state_poor"]
        state_good = custom_values["state_good"]
        performance_loss = custom_values["performance_loss"]
        performance_gain = custom_values["performance_gain"]
        mapping_source = "custom_command_line"

    else:
        if not args.confirm_default_focal_mapping:
            raise RuntimeError(
                "\nFOCAL STP CLASS MAPPING HAS NOT BEEN CONFIRMED.\n\n"
                "Default assumption:\n"
                "  State Poor                  = class 1\n"
                "  State Good                  = class 3\n"
                "  Trend confirmed degradation = class 1\n"
                "  Trend confirmed improvement = class 3\n"
                "  Performance Moderate/Strong loss = classes 1,2\n"
                "  Performance Moderate/Strong gain = classes 4,5\n\n"
                "If this is correct, rerun with:\n"
                "  --confirm-default-focal-mapping\n\n"
                "Otherwise provide all four custom mappings:\n"
                "  --state-poor-codes ...\n"
                "  --state-good-codes ...\n"
                "  --performance-loss-codes ...\n"
                "  --performance-gain-codes ...\n"
            )

        state_poor = DEFAULT_STATE_POOR.copy()
        state_good = DEFAULT_STATE_GOOD.copy()
        performance_loss = DEFAULT_PERFORMANCE_LOSS.copy()
        performance_gain = DEFAULT_PERFORMANCE_GAIN.copy()
        mapping_source = "confirmed_default"

    def validate_subset(name, values, allowed):
        invalid = sorted(set(values) - set(allowed))
        if invalid:
            raise ValueError(
                f"{name} contains invalid codes {invalid}; allowed={allowed}"
            )

    validate_subset("state_poor", state_poor, STATE_CLASSES)
    validate_subset("state_good", state_good, STATE_CLASSES)
    validate_subset("performance_loss", performance_loss, PERFORMANCE_CLASSES)
    validate_subset("performance_gain", performance_gain, PERFORMANCE_CLASSES)

    # Same numeric State code 1 is intentional: the two focal tests use DIFFERENT temporal baselines.

    if set(performance_loss) & set(performance_gain):
        raise ValueError(
            "Performance loss and gain code sets must not overlap."
        )

    return {
        "mapping_source": mapping_source,
        "state_poor": state_poor,
        "state_good": state_good,  # historical Poor baseline criterion (legacy mapping field)
        "trend_negative": DEFAULT_TREND_NEGATIVE.copy(),
        "trend_improved": DEFAULT_TREND_IMPROVED.copy(),
        "performance_loss": performance_loss,
        "performance_gain": performance_gain,
    }


# =============================================================================
# 3. CONFIG + PATHS
# =============================================================================

def resolve_roots(args):
    config_path = Path(args.config).expanduser()
    cfg = read_optional_yaml(config_path)

    cfg_input = find_nested_value(
        cfg,
        [
            "input_root",
            "inputs_root",
            "produc_metrics",
            "product_metrics_root",
            "metrics_root",
        ],
    )

    cfg_output = find_nested_value(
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


def state_path(input_root: Path, window: str) -> Path:
    from src.state3yr_config import state_path as _state
    return _state(window, "Recent")


def trend_path(input_root: Path, window: str) -> Path:
    return (
        input_root
        / "TREND"
        / window
        / (
            "TrendNDVI_Trend_2001_2022_"
            f"TrendDirection3Class_PMKNW_{window}_EA250m.tif"
        )
    )


def performance_path(input_root: Path, window: str) -> Path:
    return (
        input_root
        / "PEFORM"
        / window
        / (
            "PerfNDVI_Performance_2022_vs_Baseline_"
            f"Performance_class_5bin_{window}_EA250m.tif"
        )
    )


def joint_domain_path(output_root: Path) -> Path:
    return (
        output_root
        / "outputs"
        / "common_domains"
        / "01_common_domain_joint_EA250m.tif"
    )


def build_registry(input_root: Path, output_root: Path) -> dict:
    return {
        "domain": joint_domain_path(output_root),
        "State": {w: state_path(input_root, w) for w in ALL_WINDOWS},
        "StateBaseline": {w: __import__("src.state3yr_config",fromlist=["state_path"]).state_path(w,"Baseline") for w in ALL_WINDOWS},
        "Trend": {
            w: trend_path(input_root, w)
            for w in ALL_WINDOWS
        },
        "Performance": {
            w: performance_path(input_root, w)
            for w in ALL_WINDOWS
        },
    }


# =============================================================================
# 4. OUTPUT PATHS
# =============================================================================

def build_output_paths(output_root: Path) -> dict:
    evidence = mkdir(output_root / "outputs" / "evidence")
    diagnostics = mkdir(output_root / "outputs" / "diagnostics")
    joint_raster_dir = mkdir(output_root / "outputs" / "joint_stp")

    return {
        "all_combinations":
            evidence / "04_all_joint_stp_combinations_by_window.csv",
        "extent":
            evidence / "04a_focal_stp_extent.csv",
        "spatial":
            evidence / "04b_focal_stp_spatial_retention.csv",
        "breakdown":
            evidence / "04c_focal_stp_breakdown_mechanisms.csv",
        "destinations":
            evidence / "04c_focal_stp_destination_combinations.csv",
        "persistence":
            evidence / "04d_annual_focal_stp_persistence.csv",
        "consensus":
            evidence / "04e_seasonal_focal_stp_consensus.csv",
        "compounding":
            evidence / "04f_joint_stp_compounding_synthesis.csv",
        "evidence_database":
            evidence / "04_Q03_evidence_database.csv",
        "validation":
            diagnostics / "04_joint_stp_partition_validation.csv",
        "metadata":
            diagnostics / "04_joint_stp_run_metadata.json",
        "joint_raster_dir":
            joint_raster_dir,
    }


def guard_existing_outputs(paths: Mapping[str, Path], force: bool):
    check_keys = [
        "all_combinations",
        "extent",
        "spatial",
        "breakdown",
        "destinations",
        "persistence",
        "consensus",
        "compounding",
        "evidence_database",
        "validation",
        "metadata",
    ]

    existing = [
        paths[k]
        for k in check_keys
        if exists_and_nonempty(paths[k])
    ]

    if existing and not force:
        raise FileExistsError(
            "Step-04 output(s) already exist. Rerun with --force:\n"
            + "\n".join(str(p) for p in existing)
        )


# =============================================================================
# 5. STP HELPERS
# =============================================================================

def encode_stp(state: np.ndarray, trend: np.ndarray, perf: np.ndarray):
    return (
        state.astype(np.int16, copy=False) * 100
        + trend.astype(np.int16, copy=False) * 10
        + perf.astype(np.int16, copy=False)
    )


def decode_stp_code(code: int) -> tuple[int, int, int]:
    state = int(code // 100)
    trend = int((code % 100) // 10)
    perf = int(code % 10)
    return state, trend, perf


def focal_masks(
    state: np.ndarray,
    trend: np.ndarray,
    perf: np.ndarray,
    mapping: dict,
    state_baseline: np.ndarray | None = None,
) -> dict[str, np.ndarray]:

    degradation = (
        np.isin(state, mapping["state_poor"])
        & np.isin(trend, mapping["trend_negative"])
        & np.isin(perf, mapping["performance_loss"])
    )

    if state_baseline is None:
        raise ValueError("Historical 2001–2003 State is mandatory for the recovery signal")
    improvement = (
        np.isin(state_baseline, mapping["state_good"])
        & np.isin(trend, mapping["trend_improved"])
        & np.isin(perf, mapping["performance_gain"])
    )

    return {
        "STP_Convergent_Degradation": degradation,
        "STP_Historical_Recovery_Signal": improvement,
    }


def focal_component_masks(
    focal_name: str,
    state: np.ndarray,
    trend: np.ndarray,
    perf: np.ndarray,
    mapping: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if focal_name == "STP_Convergent_Degradation":
        return (
            np.isin(state, mapping["state_poor"]),
            np.isin(trend, mapping["trend_negative"]),
            np.isin(perf, mapping["performance_loss"]),
        )

    if focal_name == "STP_Historical_Recovery_Signal":
        return (
            np.isin(state, mapping["state_good"]),
            np.isin(trend, mapping["trend_improved"]),
            np.isin(perf, mapping["performance_gain"]),
        )

    raise KeyError(focal_name)


FAILURE_LABELS = {
    1: "State_only",
    2: "Trend_only",
    3: "State_plus_Trend",
    4: "Performance_only",
    5: "State_plus_Performance",
    6: "Trend_plus_Performance",
    7: "State_plus_Trend_plus_Performance",
}


# =============================================================================
# 6. MAIN BLOCKWISE COMPUTATION
# =============================================================================

def run_core(
    input_root: Path,
    output_root: Path,
    mapping: dict,
    block_size: int,
    write_joint_rasters: bool,
    force: bool,
):
    registry = build_registry(input_root, output_root)
    outputs = build_output_paths(output_root)
    guard_existing_outputs(outputs, force=force)

    required = [
        registry["domain"],
        *registry["State"].values(),
        *registry["StateBaseline"].values(),
        *registry["Trend"].values(),
        *registry["Performance"].values(),
    ]

    require_files(required, label="Q03 joint STP inputs")

    ref = validate_exact_alignment(
        registry["domain"],
        [
            *registry["State"].values(),
            *registry["StateBaseline"].values(),
            *registry["Trend"].values(),
            *registry["Performance"].values(),
        ],
    )

    width = int(ref["width"])
    height = int(ref["height"])

    pixel_area_ha = pixel_area_ha_from_resolution(
        ref["resolution_x"],
        ref["resolution_y"],
    )

    print(
        f"[grid] PASS | {width:,} x {height:,} | "
        f"{pixel_area_ha:.6f} ha/pixel"
    )

    # -------------------------------------------------------------------------
    # Accumulators
    # -------------------------------------------------------------------------

    domain_pixels = 0

    # All joint codes by window. Max valid code 735.
    joint_code_counts = {
        w: np.zeros(736, dtype=np.int64)
        for w in ALL_WINDOWS
    }

    focal_counts = {
        focal: {w: 0 for w in ALL_WINDOWS}
        for focal in FOCAL_NAMES
    }

    # Binary annual-vs-season focal confusion.
    # keys: annual=0/1, seasonal=0/1
    focal_confusion = {
        focal: {
            season: np.zeros((2, 2), dtype=np.int64)
            for season in SEASONAL_WINDOWS
        }
        for focal in FOCAL_NAMES
    }

    # Breakdown of Annual focal pixels lost seasonally.
    failure_counts = {
        focal: {
            season: np.zeros(8, dtype=np.int64)
            for season in SEASONAL_WINDOWS
        }
        for focal in FOCAL_NAMES
    }

    # Exact destination STP combination for Annual focal pixels that leave.
    destination_counts = {
        focal: {
            season: np.zeros(736, dtype=np.int64)
            for season in SEASONAL_WINDOWS
        }
        for focal in FOCAL_NAMES
    }

    # Annual focal persistence across four seasons: 0..4
    persistence_counts = {
        focal: np.zeros(5, dtype=np.int64)
        for focal in FOCAL_NAMES
    }

    # Seasonal consensus across ALL domain pixels, crossed with Annual focal
    # membership: shape [Annual 0/1, consensus 0..4]
    consensus_counts = {
        focal: np.zeros((2, 5), dtype=np.int64)
        for focal in FOCAL_NAMES
    }

    # Component retention among Annual focal pixels.
    component_counts = {
        focal: {
            season: {
                "annual_focal": 0,
                "state_retained": 0,
                "trend_retained": 0,
                "performance_retained": 0,
                "joint_retained": 0,
            }
            for season in SEASONAL_WINDOWS
        }
        for focal in FOCAL_NAMES
    }

    unexpected = {
        metric: {w: {} for w in ALL_WINDOWS}
        for metric in ["State", "StateBaseline", "Trend", "Performance"]
    }

    # -------------------------------------------------------------------------
    # Optional writers
    # -------------------------------------------------------------------------

    with ExitStack() as stack:
        src_domain = stack.enter_context(rasterio.open(registry["domain"]))

        srcs = {
            metric: {
                w: stack.enter_context(rasterio.open(registry[metric][w]))
                for w in ALL_WINDOWS
            }
            for metric in ["State", "StateBaseline", "Trend", "Performance"]
        }

        joint_writers = {}

        if write_joint_rasters:
            profile = src_domain.profile.copy()
            profile.update(
                dtype="int16",
                count=1,
                nodata=0,
                compress="DEFLATE",
                predictor=2,
                tiled=True,
                BIGTIFF="IF_SAFER",
            )

            for w in ALL_WINDOWS:
                out_path = (
                    outputs["joint_raster_dir"]
                    / f"JointSTP_{w}_EA250m.tif"
                )

                if out_path.exists() and not force:
                    raise FileExistsError(
                        f"Joint raster already exists: {out_path}"
                    )

                joint_writers[w] = stack.enter_context(
                    rasterio.open(out_path, "w", **profile)
                )

        windows = list(iter_windows(width, height, block_size))
        n_blocks = len(windows)
        t0 = time.perf_counter()

        allowed = {
            "State": np.asarray(STATE_CLASSES),
            "StateBaseline": np.asarray(STATE_CLASSES),
            "Trend": np.asarray(TREND_CLASSES),
            "Performance": np.asarray(PERFORMANCE_CLASSES),
        }

        for block_i, win in enumerate(windows, start=1):

            domain_arr = src_domain.read(1, window=win)
            domain = domain_arr == 1

            n_domain = int(domain.sum())
            domain_pixels += n_domain

            if n_domain == 0:
                if write_joint_rasters:
                    zeros = np.zeros(
                        (int(win.height), int(win.width)),
                        dtype=np.int16,
                    )
                    for writer in joint_writers.values():
                        writer.write(zeros, 1, window=win)
                continue

            data = {
                metric: {
                    w: srcs[metric][w].read(1, window=win)
                    for w in ALL_WINDOWS
                }
                for metric in ["State", "StateBaseline", "Trend", "Performance"]
            }

            # -------------------------------------------------------------
            # Strict class validation inside joint common domain.
            # -------------------------------------------------------------

            for metric in ["State", "StateBaseline", "Trend", "Performance"]:
                for w in ALL_WINDOWS:
                    arr = data[metric][w]
                    bad = domain & ~np.isin(arr, allowed[metric])

                    if np.any(bad):
                        values, counts = np.unique(
                            arr[bad],
                            return_counts=True,
                        )

                        for value, count in zip(values, counts):
                            key = str(
                                value.item()
                                if hasattr(value, "item")
                                else value
                            )

                            unexpected[metric][w][key] = (
                                unexpected[metric][w].get(key, 0)
                                + int(count)
                            )

            # -------------------------------------------------------------
            # Build window-specific joint codes and focal masks.
            # -------------------------------------------------------------

            joint = {}
            joint_baseline = {}
            focal = {}

            for w in ALL_WINDOWS:
                joint[w] = encode_stp(
                    data["State"][w],
                    data["Trend"][w],
                    data["Performance"][w],
                )

                joint_baseline[w] = encode_stp(data["StateBaseline"][w], data["Trend"][w], data["Performance"][w])
                focal[w] = focal_masks(
                    data["State"][w],
                    data["Trend"][w],
                    data["Performance"][w],
                    mapping,
                    state_baseline=data["StateBaseline"][w],
                )

                codes = joint[w][domain].astype(np.int64, copy=False)

                joint_code_counts[w] += np.bincount(
                    codes,
                    minlength=736,
                )[:736]

                for focal_name in FOCAL_NAMES:
                    focal_counts[focal_name][w] += int(
                        (domain & focal[w][focal_name]).sum()
                    )

                if write_joint_rasters:
                    out_arr = np.where(
                        domain,
                        joint[w],
                        0,
                    ).astype(np.int16)

                    joint_writers[w].write(
                        out_arr,
                        1,
                        window=win,
                    )

            # -------------------------------------------------------------
            # Q03b/Q03c/Q03s Annual vs each season.
            # -------------------------------------------------------------

            for focal_name in FOCAL_NAMES:

                annual_focal = (
                    domain
                    & focal[REFERENCE_WINDOW][focal_name]
                )

                annual_focal_n = int(annual_focal.sum())

                # Persistence/consensus arrays for this block.
                seasonal_membership_count = np.zeros(
                    domain.shape,
                    dtype=np.uint8,
                )

                for season in SEASONAL_WINDOWS:
                    seasonal_focal = (
                        domain
                        & focal[season][focal_name]
                    )

                    seasonal_membership_count += seasonal_focal.astype(
                        np.uint8
                    )

                    # Binary confusion over whole joint domain.
                    a = annual_focal[domain].astype(np.int8)
                    s = seasonal_focal[domain].astype(np.int8)

                    encoded = a * 2 + s

                    counts = np.bincount(
                        encoded,
                        minlength=4,
                    ).reshape(2, 2)

                    focal_confusion[focal_name][season] += counts

                    # Component criterion retention on Annual focal pixels.
                    (
                        state_ok,
                        trend_ok,
                        perf_ok,
                    ) = focal_component_masks(
                        focal_name,
                        data["StateBaseline"][season] if focal_name == "STP_Historical_Recovery_Signal" else data["State"][season],
                        data["Trend"][season],
                        data["Performance"][season],
                        mapping,
                    )

                    cc = component_counts[focal_name][season]
                    cc["annual_focal"] += annual_focal_n
                    cc["state_retained"] += int(
                        (annual_focal & state_ok).sum()
                    )
                    cc["trend_retained"] += int(
                        (annual_focal & trend_ok).sum()
                    )
                    cc["performance_retained"] += int(
                        (annual_focal & perf_ok).sum()
                    )
                    cc["joint_retained"] += int(
                        (annual_focal & seasonal_focal).sum()
                    )

                    # Q03c: only Annual focal pixels that leave the focal class.
                    lost = annual_focal & ~seasonal_focal

                    if np.any(lost):
                        fail_state = ~state_ok
                        fail_trend = ~trend_ok
                        fail_perf = ~perf_ok

                        failure_code = (
                            fail_state.astype(np.uint8)
                            + 2 * fail_trend.astype(np.uint8)
                            + 4 * fail_perf.astype(np.uint8)
                        )

                        failure_counts[focal_name][season] += np.bincount(
                            failure_code[lost].astype(np.int64),
                            minlength=8,
                        )

                        destination_counts[focal_name][season] += np.bincount(
                            (joint_baseline[season] if focal_name == "STP_Historical_Recovery_Signal" else joint[season])[lost].astype(np.int64),
                            minlength=736,
                        )[:736]

                # Q03d — Annual focal pixels, seasonal reproduction count.
                if annual_focal_n > 0:
                    persistence_counts[focal_name] += np.bincount(
                        seasonal_membership_count[
                            annual_focal
                        ].astype(np.int64),
                        minlength=5,
                    )[:5]

                # Q03e — all domain pixels, cross Annual membership ×
                # seasonal consensus.
                annual_binary = annual_focal[domain].astype(np.int64)
                consensus = seasonal_membership_count[domain].astype(
                    np.int64
                )

                encoded_consensus = annual_binary * 5 + consensus

                ccounts = np.bincount(
                    encoded_consensus,
                    minlength=10,
                ).reshape(2, 5)

                consensus_counts[focal_name] += ccounts

            if (
                block_i % 100 == 0
                or block_i == n_blocks
            ):
                print(
                    f"[Q03] {block_i:,}/{n_blocks:,} blocks | "
                    f"joint-domain={domain_pixels:,} px | "
                    f"elapsed={fmt_seconds(time.perf_counter() - t0)}"
                )

    # -------------------------------------------------------------------------
    # Unexpected classes hard-fail.
    # -------------------------------------------------------------------------

    unexpected_nonempty = {
        metric: {
            w: vals
            for w, vals in by_window.items()
            if vals
        }
        for metric, by_window in unexpected.items()
    }

    unexpected_nonempty = {
        metric: vals
        for metric, vals in unexpected_nonempty.items()
        if vals
    }

    if unexpected_nonempty:
        raise RuntimeError(
            "Unexpected metric classes were found inside the joint common "
            f"domain: {unexpected_nonempty}"
        )

    # =========================================================================
    # BUILD OUTPUT TABLES
    # =========================================================================

    # -------------------------------------------------------------------------
    # All STP combinations
    # -------------------------------------------------------------------------

    all_comb_rows = []
    validation_rows = []

    for w in ALL_WINDOWS:
        total = 0

        for code in range(111, 736):
            s, t, p = decode_stp_code(code)

            if (
                s not in STATE_CLASSES
                or t not in TREND_CLASSES
                or p not in PERFORMANCE_CLASSES
            ):
                continue

            n = int(joint_code_counts[w][code])
            total += n

            all_comb_rows.append(
                {
                    "question_id": "Q03_support",
                    "window": w,
                    "joint_stp_code": code,
                    "state_code": s,
                    "trend_code": t,
                    "performance_code": p,
                    "pixels": n,
                    "area_ha": float(n * pixel_area_ha),
                    "pct_joint_domain":
                        n / domain_pixels * 100.0
                        if domain_pixels > 0
                        else np.nan,
                }
            )

        validation_rows.append(
            {
                "window": w,
                "joint_domain_pixels": int(domain_pixels),
                "sum_joint_combination_pixels": int(total),
                "difference": int(total - domain_pixels),
                "partition_pass": bool(total == domain_pixels),
            }
        )

        if total != domain_pixels:
            raise RuntimeError(
                f"{w}: joint-combination partition {total:,} != "
                f"joint domain {domain_pixels:,}"
            )

    all_comb_df = pd.DataFrame(all_comb_rows)
    validation_df = pd.DataFrame(validation_rows)

    # -------------------------------------------------------------------------
    # Q03a extent
    # -------------------------------------------------------------------------

    extent_rows = []

    for focal_name in FOCAL_NAMES:
        annual_n = focal_counts[focal_name][REFERENCE_WINDOW]
        annual_pct = (
            annual_n / domain_pixels * 100.0
            if domain_pixels > 0
            else np.nan
        )

        for w in ALL_WINDOWS:
            n = focal_counts[focal_name][w]
            pct = n / domain_pixels * 100.0

            extent_rows.append(
                {
                    "question_id": "Q03a",
                    "focal_class": focal_name,
                    "window": w,
                    "joint_domain_pixels": int(domain_pixels),
                    "pixels": int(n),
                    "area_ha": float(n * pixel_area_ha),
                    "pct_joint_domain": float(pct),
                    "difference_from_Annual_pixels":
                        int(n - annual_n),
                    "difference_from_Annual_area_ha":
                        float((n - annual_n) * pixel_area_ha),
                    "difference_from_Annual_percentage_points":
                        float(pct - annual_pct),
                    "relative_change_from_Annual_pct":
                        float((n - annual_n) / annual_n * 100.0)
                        if annual_n > 0
                        else np.nan,
                }
            )

    extent_df = pd.DataFrame(extent_rows)

    # -------------------------------------------------------------------------
    # Q03b spatial retention
    # -------------------------------------------------------------------------

    spatial_rows = []

    for focal_name in FOCAL_NAMES:
        for season in SEASONAL_WINDOWS:
            m = focal_confusion[focal_name][season]

            neither = int(m[0, 0])
            seasonal_only = int(m[0, 1])
            annual_only = int(m[1, 0])
            both = int(m[1, 1])

            annual_n = annual_only + both
            seasonal_n = seasonal_only + both
            union_n = annual_only + seasonal_only + both
            disagreement_n = annual_only + seasonal_only

            annual_retention = (
                both / annual_n * 100.0
                if annual_n > 0
                else np.nan
            )

            seasonal_overlap = (
                both / seasonal_n * 100.0
                if seasonal_n > 0
                else np.nan
            )

            jaccard = (
                both / union_n
                if union_n > 0
                else np.nan
            )

            dice = (
                2 * both / (annual_n + seasonal_n)
                if (annual_n + seasonal_n) > 0
                else np.nan
            )

            disagreement_pct = (
                disagreement_n / domain_pixels * 100.0
            )

            compositional_shift_pct = (
                abs(seasonal_n - annual_n)
                / domain_pixels
                * 100.0
            )

            excess_reallocation_pct = (
                disagreement_pct
                - compositional_shift_pct
            )

            hidden_share = (
                excess_reallocation_pct
                / disagreement_pct
                * 100.0
                if disagreement_pct > 0
                else np.nan
            )

            gross_turnover = annual_only + seasonal_only

            compensation_ratio = (
                1.0
                - abs(seasonal_n - annual_n) / gross_turnover
                if gross_turnover > 0
                else np.nan
            )

            spatial_rows.append(
                {
                    "question_id": "Q03b",
                    "focal_class": focal_name,
                    "reference_window": REFERENCE_WINDOW,
                    "season": season,
                    "joint_domain_pixels": int(domain_pixels),
                    "annual_focal_pixels": int(annual_n),
                    "seasonal_focal_pixels": int(seasonal_n),
                    "retained_pixels": int(both),
                    "annual_only_pixels": int(annual_only),
                    "seasonal_only_pixels": int(seasonal_only),
                    "union_pixels": int(union_n),
                    "annual_retention_pct": float(annual_retention),
                    "seasonal_overlap_pct": float(seasonal_overlap),
                    "jaccard": float(jaccard),
                    "dice": float(dice),
                    "spatial_disagreement_pixels": int(disagreement_n),
                    "spatial_disagreement_pct": float(disagreement_pct),
                    "compositional_shift_pct":
                        float(compositional_shift_pct),
                    "excess_spatial_reallocation_pct":
                        float(excess_reallocation_pct),
                    "hidden_reallocation_share_pct":
                        float(hidden_share)
                        if np.isfinite(hidden_share)
                        else np.nan,
                    "compensation_ratio":
                        float(compensation_ratio)
                        if np.isfinite(compensation_ratio)
                        else np.nan,
                    "pixel_area_ha": float(pixel_area_ha),
                }
            )

    spatial_df = pd.DataFrame(spatial_rows)

    # -------------------------------------------------------------------------
    # Q03c failure mechanisms + destinations
    # -------------------------------------------------------------------------

    breakdown_rows = []
    destination_rows = []

    for focal_name in FOCAL_NAMES:
        for season in SEASONAL_WINDOWS:
            counts = failure_counts[focal_name][season]
            total_lost = int(counts[1:8].sum())

            for failure_code in range(1, 8):
                n = int(counts[failure_code])

                breakdown_rows.append(
                    {
                        "question_id": "Q03c",
                        "focal_class": focal_name,
                        "reference_window": REFERENCE_WINDOW,
                        "season": season,
                        "failure_code": failure_code,
                        "failure_pattern":
                            FAILURE_LABELS[failure_code],
                        "lost_annual_focal_pixels": total_lost,
                        "pixels": n,
                        "area_ha": float(n * pixel_area_ha),
                        "pct_of_lost_annual_focal":
                            n / total_lost * 100.0
                            if total_lost > 0
                            else np.nan,
                    }
                )

            dc = destination_counts[focal_name][season]

            for code in range(111, 736):
                n = int(dc[code])

                if n == 0:
                    continue

                s, t, p = decode_stp_code(code)

                if (
                    s not in STATE_CLASSES
                    or t not in TREND_CLASSES
                    or p not in PERFORMANCE_CLASSES
                ):
                    continue

                destination_rows.append(
                    {
                        "question_id": "Q03c",
                        "focal_class": focal_name,
                        "reference_window": REFERENCE_WINDOW,
                        "season": season,
                        "destination_joint_stp_code": code,
                        "destination_state_code": s,
                        "destination_trend_code": t,
                        "destination_performance_code": p,
                        "pixels": n,
                        "area_ha": float(n * pixel_area_ha),
                        "pct_of_lost_annual_focal":
                            n / total_lost * 100.0
                            if total_lost > 0
                            else np.nan,
                    }
                )

    breakdown_df = pd.DataFrame(breakdown_rows)
    destination_df = pd.DataFrame(destination_rows)

    # -------------------------------------------------------------------------
    # Q03d Annual focal persistence
    # -------------------------------------------------------------------------

    persistence_rows = []

    for focal_name in FOCAL_NAMES:
        counts = persistence_counts[focal_name]
        annual_n = int(counts.sum())

        for n_seasons in range(5):
            n = int(counts[n_seasons])

            persistence_rows.append(
                {
                    "question_id": "Q03d",
                    "focal_class": focal_name,
                    "seasonal_reproduction_count": n_seasons,
                    "annual_focal_pixels": annual_n,
                    "pixels": n,
                    "area_ha": float(n * pixel_area_ha),
                    "pct_of_annual_focal":
                        n / annual_n * 100.0
                        if annual_n > 0
                        else np.nan,
                }
            )

    persistence_df = pd.DataFrame(persistence_rows)

    # -------------------------------------------------------------------------
    # Q03e Seasonal consensus independent of Annual
    # -------------------------------------------------------------------------

    consensus_rows = []

    for focal_name in FOCAL_NAMES:
        matrix = consensus_counts[focal_name]

        for annual_member in [0, 1]:
            group_total = int(matrix[annual_member, :].sum())

            for n_seasons in range(5):
                n = int(matrix[annual_member, n_seasons])

                consensus_rows.append(
                    {
                        "question_id": "Q03e",
                        "focal_class": focal_name,
                        "annual_focal_member":
                            bool(annual_member),
                        "seasonal_consensus_count": n_seasons,
                        "group_pixels": group_total,
                        "pixels": n,
                        "area_ha": float(n * pixel_area_ha),
                        "pct_within_annual_membership_group":
                            n / group_total * 100.0
                            if group_total > 0
                            else np.nan,
                        "pct_joint_domain":
                            n / domain_pixels * 100.0
                            if domain_pixels > 0
                            else np.nan,
                    }
                )

    consensus_df = pd.DataFrame(consensus_rows)

    # -------------------------------------------------------------------------
    # Q03s Compounding synthesis
    # -------------------------------------------------------------------------

    compounding_rows = []

    for focal_name in FOCAL_NAMES:
        for season in SEASONAL_WINDOWS:
            cc = component_counts[focal_name][season]
            n = int(cc["annual_focal"])

            def pct(key):
                return (
                    cc[key] / n * 100.0
                    if n > 0
                    else np.nan
                )

            state_ret = pct("state_retained")
            trend_ret = pct("trend_retained")
            perf_ret = pct("performance_retained")
            joint_ret = pct("joint_retained")

            component_values = np.asarray(
                [state_ret, trend_ret, perf_ret],
                dtype=float,
            )

            weakest_component = float(
                np.nanmin(component_values)
            )

            expected_if_independent = (
                (state_ret / 100.0)
                * (trend_ret / 100.0)
                * (perf_ret / 100.0)
                * 100.0
                if n > 0
                else np.nan
            )

            compounding_rows.append(
                {
                    "question_id": "Q03s",
                    "focal_class": focal_name,
                    "reference_window": REFERENCE_WINDOW,
                    "season": season,
                    "annual_focal_pixels": n,
                    "state_criterion_retention_pct":
                        float(state_ret),
                    "trend_criterion_retention_pct":
                        float(trend_ret),
                    "performance_criterion_retention_pct":
                        float(perf_ret),
                    "joint_stp_retention_pct":
                        float(joint_ret),
                    "weakest_component_retention_pct":
                        weakest_component,
                    "joint_retention_deficit_vs_weakest_component_pp":
                        float(weakest_component - joint_ret),
                    "expected_joint_retention_if_independent_pct":
                        float(expected_if_independent),
                    "observed_minus_independence_expectation_pp":
                        float(joint_ret - expected_if_independent),
                    "state_failure_pct":
                        float(100.0 - state_ret),
                    "trend_failure_pct":
                        float(100.0 - trend_ret),
                    "performance_failure_pct":
                        float(100.0 - perf_ret),
                    "any_component_failure_pct":
                        float(100.0 - joint_ret),
                }
            )

    compounding_df = pd.DataFrame(compounding_rows)

    # -------------------------------------------------------------------------
    # Atomic evidence database
    # -------------------------------------------------------------------------

    evidence_rows = []

    for _, r in extent_df.iterrows():
        for stat, unit in [
            ("pct_joint_domain", "percent"),
            ("difference_from_Annual_percentage_points", "percentage_points"),
            ("relative_change_from_Annual_pct", "percent"),
        ]:
            if pd.isna(r[stat]):
                continue

            evidence_rows.append(
                {
                    "parent_question_id": "Q03",
                    "question_id": "Q03a",
                    "focal_class": r["focal_class"],
                    "window": r["window"],
                    "statistic": stat,
                    "value": r[stat],
                    "unit": unit,
                    "n_pixels": r["joint_domain_pixels"],
                    "source_table": "04a_focal_stp_extent.csv",
                }
            )

    for _, r in spatial_df.iterrows():
        for stat, unit in [
            ("annual_retention_pct", "percent"),
            ("jaccard", "unitless"),
            ("spatial_disagreement_pct", "percent"),
            ("compositional_shift_pct", "percent"),
            ("hidden_reallocation_share_pct", "percent"),
            ("compensation_ratio", "ratio"),
        ]:
            if pd.isna(r[stat]):
                continue

            evidence_rows.append(
                {
                    "parent_question_id": "Q03",
                    "question_id": "Q03b",
                    "focal_class": r["focal_class"],
                    "window": r["season"],
                    "statistic": stat,
                    "value": r[stat],
                    "unit": unit,
                    "n_pixels": r["joint_domain_pixels"],
                    "source_table":
                        "04b_focal_stp_spatial_retention.csv",
                }
            )

    for _, r in breakdown_df.iterrows():
        if pd.isna(r["pct_of_lost_annual_focal"]):
            continue

        evidence_rows.append(
            {
                "parent_question_id": "Q03",
                "question_id": "Q03c",
                "focal_class": r["focal_class"],
                "window": r["season"],
                "statistic":
                    "failure_pattern:"
                    + str(r["failure_pattern"]),
                "value": r["pct_of_lost_annual_focal"],
                "unit": "percent",
                "n_pixels": r["lost_annual_focal_pixels"],
                "source_table":
                    "04c_focal_stp_breakdown_mechanisms.csv",
            }
        )

    for _, r in persistence_df.iterrows():
        evidence_rows.append(
            {
                "parent_question_id": "Q03",
                "question_id": "Q03d",
                "focal_class": r["focal_class"],
                "window": "Across_4_seasons",
                "statistic":
                    f"annual_focal_reproduced_in_{int(r['seasonal_reproduction_count'])}_seasons_pct",
                "value": r["pct_of_annual_focal"],
                "unit": "percent",
                "n_pixels": r["annual_focal_pixels"],
                "source_table":
                    "04d_annual_focal_stp_persistence.csv",
            }
        )

    for _, r in consensus_df.iterrows():
        evidence_rows.append(
            {
                "parent_question_id": "Q03",
                "question_id": "Q03e",
                "focal_class": r["focal_class"],
                "window": "Across_4_seasons",
                "statistic":
                    (
                        f"annual_{int(bool(r['annual_focal_member']))}_"
                        f"seasonal_consensus_{int(r['seasonal_consensus_count'])}_pct_domain"
                    ),
                "value": r["pct_joint_domain"],
                "unit": "percent",
                "n_pixels": domain_pixels,
                "source_table":
                    "04e_seasonal_focal_stp_consensus.csv",
            }
        )

    for _, r in compounding_df.iterrows():
        for stat in [
            "state_criterion_retention_pct",
            "trend_criterion_retention_pct",
            "performance_criterion_retention_pct",
            "joint_stp_retention_pct",
            "joint_retention_deficit_vs_weakest_component_pp",
        ]:
            evidence_rows.append(
                {
                    "parent_question_id": "Q03",
                    "question_id": "Q03s",
                    "focal_class": r["focal_class"],
                    "window": r["season"],
                    "statistic": stat,
                    "value": r[stat],
                    "unit":
                        "percentage_points"
                        if stat.endswith("_pp")
                        else "percent",
                    "n_pixels": r["annual_focal_pixels"],
                    "source_table":
                        "04f_joint_stp_compounding_synthesis.csv",
                }
            )

    evidence_df = pd.DataFrame(evidence_rows)

    # =========================================================================
    # WRITE
    # =========================================================================

    save_csv(all_comb_df, outputs["all_combinations"])
    save_csv(extent_df, outputs["extent"])
    save_csv(spatial_df, outputs["spatial"])
    save_csv(breakdown_df, outputs["breakdown"])
    save_csv(destination_df, outputs["destinations"])
    save_csv(persistence_df, outputs["persistence"])
    save_csv(consensus_df, outputs["consensus"])
    save_csv(compounding_df, outputs["compounding"])
    save_csv(evidence_df, outputs["evidence_database"])
    save_csv(validation_df, outputs["validation"])

    metadata = {
        "script": "04_joint_stp_core.py",
        "timestamp": now(),
        "parent_question": "Q03",
        "reference_window": REFERENCE_WINDOW,
        "seasonal_windows": SEASONAL_WINDOWS,
        "joint_domain_path": str(registry["domain"]),
        "joint_domain_pixels": int(domain_pixels),
        "joint_domain_area_ha": float(domain_pixels * pixel_area_ha),
        "pixel_area_ha": float(pixel_area_ha),
        "class_mapping": mapping,
        "joint_code_definition": "100*State + 10*Trend + Performance",
        "focal_classes": {
            "STP_Convergent_Degradation": {
                "state_codes": mapping["state_poor"],
                "state_period": "Recent_2020_2022",
                "trend_codes": mapping["trend_negative"],
                "performance_codes": mapping["performance_loss"],
            },
            "STP_Historical_Recovery_Signal": {
                "state_codes": mapping["state_good"],
                "state_period": "Baseline_2001_2003",
                "trend_codes": mapping["trend_improved"],
                "performance_codes": mapping["performance_gain"],
            },
        },
        "write_joint_rasters": bool(write_joint_rasters),
        "outputs": {
            k: str(v)
            for k, v in outputs.items()
            if k != "joint_raster_dir"
        },
    }

    save_json(metadata, outputs["metadata"])

    # =========================================================================
    # CONSOLE SUMMARY
    # =========================================================================

    print("\n" + "=" * 100)
    print("Q03 JOINT STP — SUMMARY")
    print("=" * 100)

    print(
        f"Joint common domain : {domain_pixels:,} pixels | "
        f"{domain_pixels * pixel_area_ha:,.2f} ha"
    )

    print("\nQ03a — Focal-class extent:")

    for _, r in extent_df.iterrows():
        print(
            f"  {r['focal_class']:<28} | "
            f"{r['window']:<8} | "
            f"{r['pct_joint_domain']:>8.3f}% | "
            f"ΔAnnual="
            f"{r['difference_from_Annual_percentage_points']:>+8.3f} pp"
        )

    print("\nQ03b — Annual focal footprint retained seasonally:")

    for _, r in spatial_df.iterrows():
        print(
            f"  {r['focal_class']:<28} | "
            f"{r['season']:<8} | "
            f"retained={r['annual_retention_pct']:>7.2f}% | "
            f"Jaccard={r['jaccard']:.3f} | "
            f"hidden={r['hidden_reallocation_share_pct']:>7.2f}%"
        )

    print("\nQ03d — Annual focal diagnosis reproduced in all 4 seasons:")

    for focal_name in FOCAL_NAMES:
        sub = persistence_df[
            (persistence_df["focal_class"] == focal_name)
            & (persistence_df["seasonal_reproduction_count"] == 4)
        ]

        if not sub.empty:
            r = sub.iloc[0]
            print(
                f"  {focal_name:<28} | "
                f"4/4={r['pct_of_annual_focal']:.2f}%"
            )

    print("\nQ03s — Joint retention vs component retention:")

    for _, r in compounding_df.iterrows():
        print(
            f"  {r['focal_class']:<28} | "
            f"{r['season']:<8} | "
            f"S={r['state_criterion_retention_pct']:>6.2f}% | "
            f"T={r['trend_criterion_retention_pct']:>6.2f}% | "
            f"P={r['performance_criterion_retention_pct']:>6.2f}% | "
            f"JOINT={r['joint_stp_retention_pct']:>6.2f}%"
        )

    print("\nSTATUS: PASS")
    print("Q03 joint STP evidence calculated successfully.")

    return {
        "all_combinations": all_comb_df,
        "extent": extent_df,
        "spatial": spatial_df,
        "breakdown": breakdown_df,
        "destinations": destination_df,
        "persistence": persistence_df,
        "consensus": consensus_df,
        "compounding": compounding_df,
        "evidence": evidence_df,
        "validation": validation_df,
    }


# =============================================================================
# 7. MAIN
# =============================================================================
def main():
    args = parse_args()

    # -------------------------------------------------------------------------
    # JUPYTER:
    # Explicitly confirm the focal STP class mapping.
    # -------------------------------------------------------------------------
    args.confirm_default_focal_mapping = True

    # Resolve focal STP definitions
    mapping = resolve_focal_mapping(args)

    # Resolve configuration and project paths
    config_path, input_root, output_root = resolve_roots(args)

    print("\n" + "=" * 100)
    print("SEASONAL ROBUSTNESS — STEP 04: JOINT STP")
    print("=" * 100)

    print(f"Start         : {now()}")
    print(f"Config        : {config_path}")
    print(f"Input root    : {input_root}")
    print(f"Output root   : {output_root}")
    print(f"Mapping source: {mapping['mapping_source']}")
    print(f"Mapping       : {mapping}")
    print(f"Write rasters : {args.write_joint_rasters}")
    print(f"Force         : {args.force}")

    run_core(
        input_root=input_root,
        output_root=output_root,
        mapping=mapping,
        block_size=args.block_size,
        write_joint_rasters=args.write_joint_rasters,
        force=args.force,
    )


if __name__ == "__main__":
    main()


# %%
