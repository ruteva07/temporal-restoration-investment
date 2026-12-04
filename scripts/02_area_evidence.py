#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02_area_evidence.py
===================

Seasonal robustness analysis — Step 02 / Q01.

Question
--------
Q01: Does the estimated area assigned to each metric class change when the
observation window changes from Annual to seasonal quarters?

Metrics
-------
State
Trend
Performance

Windows
-------
Annual
Jan_Mar
Apr_Jun
Jul_Sep
Oct_Dec

Analysis-domain rule
--------------------
Each metric is analysed ONLY on its own Step-01 common domain:

    State       -> 01_common_domain_state_EA250m.tif
    Trend       -> 01_common_domain_trend_EA250m.tif
    Performance -> 01_common_domain_performance_EA250m.tif

The joint State-Trend-Performance common domain is NOT used for Q01.

Outputs
-------
02_area_evidence_long.csv
    One row per metric × window × class, including:
      pixels
      area_ha
      area_km2
      pct_of_common_domain
      difference_from_Annual_pixels
      difference_from_Annual_ha
      difference_from_Annual_percentage_points
      relative_change_from_Annual_pct

02_area_seasonal_variability_summary.csv
    One row per metric × class, including:
      seasonal minimum/maximum/mean/SD percentage
      seasonal range in percentage points
      seasonal area range

02_Q01_evidence_database.csv
    Atomic long-form evidence records suitable for later Q01-Q13 combination.

02_area_partition_validation.csv
    Confirms that every metric × window class partition exactly equals its
    metric-specific common domain.

02_area_run_metadata.json
    Reproducibility metadata.

Important
---------
* Source rasters are READ ONLY.
* Step-01 common-domain rasters must already exist.
* No resampling is performed.
* Every raster must match its common-domain grid exactly.
* The script is safe in Jupyter/IPython:
      allow_abbrev=False
      parse_known_args()
* The support modules in src/ are imported automatically; you do NOT execute
  them separately.
"""
#%%
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd
import rasterio
#%%

# =============================================================================
# 0. PROJECT DEFAULTS
# =============================================================================

DEFAULT_PROJECT_ROOT = Path(
    repository_path()
)

DEFAULT_CONFIG = (
    DEFAULT_PROJECT_ROOT
    / "config"
    / "seasonal_analysis.yaml"
)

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

SEASONAL_WINDOWS = [
    "Jan_Mar",
    "Apr_Jun",
    "Jul_Sep",
    "Oct_Dec",
]

REFERENCE_WINDOW = "Annual"
QUESTION_ID = "Q01"
BLOCK_SIZE = 512


# =============================================================================
# 1. MAKE THE PROJECT'S src/ PACKAGE IMPORTABLE
# =============================================================================

def _add_project_paths_to_sys_path() -> None:
    """
    Add plausible project roots to sys.path before importing src.*.

    This supports:
      - normal command-line execution
      - %run from Jupyter
      - execution from another working directory
      - copying the script into a Jupyter cell
    """
    candidates = []

    try:
        candidates.append(
            Path(__file__).resolve().parent
        )
    except NameError:
        pass

    candidates.extend(
        [
            DEFAULT_PROJECT_ROOT,
            Path.cwd(),
        ]
    )

    seen = set()

    for candidate in candidates:
        candidate = Path(candidate)

        try:
            key = str(candidate.resolve()).lower()
        except Exception:
            key = str(candidate).lower()

        if key in seen:
            continue

        seen.add(key)

        if (
            candidate.exists()
            and (candidate / "src").is_dir()
            and str(candidate) not in sys.path
        ):
            sys.path.insert(
                0,
                str(candidate),
            )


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

    from src.raster_validation import (
        validate_exact_alignment,
    )

    from src.area_stats import (
        add_annual_differences,
        check_class_partition,
        class_area_rows,
        pixel_area_ha_from_resolution,
        seasonal_variability_summary,
    )

    from src.evidence_builder import (
        area_table_to_evidence,
    )

except ImportError as exc:
    raise ImportError(
        "\nCould not import the reusable SeasonalRobustness src/ modules.\n\n"
        "Expected structure:\n"
        "  analysis/\n"
        "      02_area_evidence.py\n"
        "      src/\n"
        "          __init__.py\n"
        "          io_utils.py\n"
        "          raster_validation.py\n"
        "          area_stats.py\n"
        "          evidence_builder.py\n\n"
        f"Default project root:\n  {DEFAULT_PROJECT_ROOT}\n\n"
        "Place the supplied src/ folder in the project root and rerun.\n"
        f"Original import error: {exc}"
    ) from exc


# =============================================================================
# 2. CLASS DEFINITIONS
# =============================================================================
#
# For State and Performance, the production class codes are retained exactly
# but labels are deliberately conservative/generic here. This avoids assigning
# ecological meaning that should instead come from the metric's authoritative
# production lookup.
#
# Trend labels can be named explicitly because the 3-class direction product
# is defined as:
#   1 = strict confirmed degradation
#   2 = neutral / no strict confirmed directional Trend
#   3 = strict confirmed improvement
# =============================================================================

METRIC_CLASSES: Dict[str, list[int]] = {
    "State": [1, 2, 3, 4, 5, 6, 7],
    "Trend": [1, 2, 3],
    "Performance": [1, 2, 3, 4, 5],
}

CLASS_LABELS: Dict[str, Dict[int, str]] = {
    "State": {
        1: "Persistent Poor",
        2: "Majority Poor",
        3: "Persistent Fair",
        4: "Majority Fair",
        5: "Persistent Good",
        6: "Majority Good",
        7: "Mixed",
    },
    "Trend": {
        1: "Strict confirmed degradation",
        2: "Neutral / no strict confirmed directional Trend",
        3: "Strict confirmed improvement",
    },
    "Performance": {
        1: "Performance class 1",
        2: "Performance class 2",
        3: "Performance class 3",
        4: "Performance class 4",
        5: "Performance class 5",
    },
}


# =============================================================================
# 3. ARGUMENT PARSING
# =============================================================================

def parse_args():
    """
    Parse user arguments while ignoring Jupyter/IPython kernel arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Q01 seasonal robustness: compare class extent across "
            "Annual and seasonal observation windows."
        ),
        allow_abbrev=False,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="Path to seasonal_analysis.yaml",
    )

    parser.add_argument(
        "--input-root",
        type=str,
        default=None,
        help="Override Produc_metrics input root.",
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
        help="Overwrite existing Step-02 outputs.",
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[info] Ignoring environment arguments:")
        print(
            "       "
            + " ".join(str(x) for x in unknown)
        )

    return args


# =============================================================================
# 4. CONFIG / ROOT RESOLUTION
# =============================================================================

def resolve_roots(args):
    config_path = Path(
        args.config
    ).expanduser()

    cfg = read_optional_yaml(
        config_path
    )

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

    return (
        config_path,
        input_root,
        output_root,
    )


# =============================================================================
# 5. INPUT PATHS
# =============================================================================

def state_path(input_root: Path, window: str) -> Path:
    # Three-year consensus Recent, ecological-parametric; the input_root is for Trend/Performance.
    from src.state3yr_config import state_path as _state3yr_path
    return _state3yr_path(window, "Recent")

def trend_path(
    input_root: Path,
    window: str,
) -> Path:
    return (
        input_root
        / "TREND"
        / window
        / (
            "TrendNDVI_Trend_2001_2022_"
            "TrendDirection3Class_PMKNW_"
            f"{window}_EA250m.tif"
        )
    )


def performance_path(
    input_root: Path,
    window: str,
) -> Path:
    return (
        input_root
        / "PEFORM"
        / window
        / (
            "PerfNDVI_Performance_2022_vs_Baseline_"
            "Performance_class_5bin_"
            f"{window}_EA250m.tif"
        )
    )


def common_domain_path(
    output_root: Path,
    metric: str,
) -> Path:
    lookup = {
        "State": "01_common_domain_state_EA250m.tif",
        "Trend": "01_common_domain_trend_EA250m.tif",
        "Performance": "01_common_domain_performance_EA250m.tif",
    }

    return (
        output_root
        / "outputs"
        / "common_domains"
        / lookup[metric]
    )


def build_input_registry(
    input_root: Path,
    output_root: Path,
) -> dict:
    return {
        "State": {
            "domain": common_domain_path(
                output_root,
                "State",
            ),
            "rasters": {
                window: state_path(
                    input_root,
                    window,
                )
                for window in WINDOWS
            },
        },
        "Trend": {
            "domain": common_domain_path(
                output_root,
                "Trend",
            ),
            "rasters": {
                window: trend_path(
                    input_root,
                    window,
                )
                for window in WINDOWS
            },
        },
        "Performance": {
            "domain": common_domain_path(
                output_root,
                "Performance",
            ),
            "rasters": {
                window: performance_path(
                    input_root,
                    window,
                )
                for window in WINDOWS
            },
        },
    }


# =============================================================================
# 6. OUTPUT PATHS
# =============================================================================

def build_output_paths(
    output_root: Path,
) -> dict:
    evidence_dir = mkdir(
        output_root
        / "outputs"
        / "evidence"
    )

    diagnostics_dir = mkdir(
        output_root
        / "outputs"
        / "diagnostics"
    )

    return {
        "area_long": (
            evidence_dir
            / "02_area_evidence_long.csv"
        ),
        "seasonal_summary": (
            evidence_dir
            / "02_area_seasonal_variability_summary.csv"
        ),
        "evidence_database": (
            evidence_dir
            / "02_Q01_evidence_database.csv"
        ),
        "partition_validation": (
            diagnostics_dir
            / "02_area_partition_validation.csv"
        ),
        "run_metadata": (
            diagnostics_dir
            / "02_area_run_metadata.json"
        ),
    }


# =============================================================================
# 7. EXISTING-OUTPUT GUARD
# =============================================================================

def guard_existing_outputs(
    output_paths: Mapping[str, Path],
    force: bool,
) -> None:
    existing = [
        path
        for path in output_paths.values()
        if exists_and_nonempty(path)
    ]

    if existing and not force:
        raise FileExistsError(
            "Step-02 output(s) already exist.\n"
            "Rerun with --force to overwrite:\n"
            + "\n".join(str(p) for p in existing)
        )


# =============================================================================
# 8. READ / COUNT ONE METRIC
# =============================================================================

def analyse_metric(
    metric: str,
    domain_path: Path,
    raster_paths: Mapping[str, Path],
    class_codes: list[int],
    class_labels: Mapping[int, str],
) -> tuple[
    list[dict],
    list[dict],
    dict,
]:
    """
    Count every metric class for every observation window on the
    metric-specific common domain.

    Returns
    -------
    area_rows
        Long-form class area rows.

    validation_rows
        Partition-validation rows for each observation window.

    metric_metadata
        Domain size, grid, and processing metadata.
    """

    print("\n" + "=" * 100)
    print(
        f"Q01 AREA EVIDENCE — {metric.upper()}"
    )
    print("=" * 100)

    required = [
        domain_path,
        *raster_paths.values(),
    ]

    require_files(
        required,
        label=f"{metric} Step-02 inputs",
    )

    # -------------------------------------------------------------------------
    # Exact alignment
    # -------------------------------------------------------------------------

    ref = validate_exact_alignment(
        domain_path,
        raster_paths.values(),
    )

    width = int(
        ref["width"]
    )

    height = int(
        ref["height"]
    )

    pixel_area_ha = (
        pixel_area_ha_from_resolution(
            ref["resolution_x"],
            ref["resolution_y"],
        )
    )

    print(
        f"[grid] PASS | "
        f"{width:,} x {height:,} | "
        f"{pixel_area_ha:.6f} ha/pixel"
    )

    # -------------------------------------------------------------------------
    # Running counts
    # -------------------------------------------------------------------------

    class_counts = {
        window: {
            int(code): 0
            for code in class_codes
        }
        for window in WINDOWS
    }

    domain_pixels = 0

    unexpected_counts = {
        window: {}
        for window in WINDOWS
    }

    # -------------------------------------------------------------------------
    # Read blockwise
    # -------------------------------------------------------------------------

    with ExitStack() as stack:

        src_domain = stack.enter_context(
            rasterio.open(
                domain_path
            )
        )

        srcs = {
            window: stack.enter_context(
                rasterio.open(
                    raster_paths[window]
                )
            )
            for window in WINDOWS
        }

        windows = list(
            iter_windows(
                width,
                height,
                BLOCK_SIZE,
            )
        )

        n_windows = len(
            windows
        )

        t0 = time.perf_counter()

        for i, win in enumerate(
            windows,
            start=1,
        ):

            domain_arr = src_domain.read(
                1,
                window=win,
            )

            # Step-01 domains are binary:
            #   1 = included
            #   0 = excluded/NoData
            domain = (
                domain_arr == 1
            )

            n_domain = int(
                domain.sum()
            )

            domain_pixels += (
                n_domain
            )

            if n_domain == 0:
                continue

            for window_name in WINDOWS:

                arr = srcs[
                    window_name
                ].read(
                    1,
                    window=win,
                )

                data = arr[
                    domain
                ]

                # -------------------------------------------------------------
                # Count configured classes
                # -------------------------------------------------------------

                for code in class_codes:
                    class_counts[
                        window_name
                    ][int(code)] += int(
                        np.count_nonzero(
                            data == code
                        )
                    )

                # -------------------------------------------------------------
                # Defensive unexpected-class audit
                # -------------------------------------------------------------

                valid_configured = np.isin(
                    data,
                    np.asarray(
                        class_codes,
                        dtype=data.dtype,
                    ),
                )

                if not np.all(
                    valid_configured
                ):

                    values, counts = np.unique(
                        data[
                            ~valid_configured
                        ],
                        return_counts=True,
                    )

                    for value, count in zip(
                        values,
                        counts,
                    ):

                        key = (
                            value.item()
                            if hasattr(
                                value,
                                "item",
                            )
                            else value
                        )

                        unexpected_counts[
                            window_name
                        ][str(key)] = (
                            unexpected_counts[
                                window_name
                            ].get(
                                str(key),
                                0,
                            )
                            + int(count)
                        )

            if (
                i % 100 == 0
                or i == n_windows
            ):
                print(
                    f"[{metric}] "
                    f"{i:,}/{n_windows:,} blocks | "
                    f"domain={domain_pixels:,} pixels | "
                    f"elapsed="
                    f"{fmt_seconds(time.perf_counter() - t0)}"
                )

    # =========================================================================
    # PARTITION VALIDATION
    # =========================================================================

    validation_rows = []

    for window_name in WINDOWS:

        partition = check_class_partition(
            class_counts[
                window_name
            ],
            expected_domain_pixels=domain_pixels,
        )

        unexpected = (
            unexpected_counts[
                window_name
            ]
        )

        passed = (
            partition["pass"]
            and not unexpected
        )

        validation_rows.append(
            {
                "metric":
                    metric,

                "window":
                    window_name,

                "common_domain_pixels":
                    domain_pixels,

                "counted_class_pixels":
                    partition[
                        "counted_pixels"
                    ],

                "difference":
                    partition[
                        "difference"
                    ],

                "unexpected_values":
                    str(
                        unexpected
                    ),

                "partition_pass":
                    passed,
            }
        )

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"[partition] "
            f"{status} | "
            f"{metric:<11} | "
            f"{window_name:<8} | "
            f"counted="
            f"{partition['counted_pixels']:,} | "
            f"expected="
            f"{domain_pixels:,}"
        )

    failures = [
        row
        for row in validation_rows
        if not row[
            "partition_pass"
        ]
    ]

    if failures:
        raise RuntimeError(
            f"{metric}: one or more windows do not "
            "partition the metric-specific common domain. "
            "The analysis stops rather than propagating "
            "inconsistent class counts."
        )

    # =========================================================================
    # AREA ROWS
    # =========================================================================

    area_rows = []

    for window_name in WINDOWS:

        area_rows.extend(
            class_area_rows(
                metric=metric,
                window=window_name,
                counts=class_counts[
                    window_name
                ],
                class_labels=class_labels,
                domain_pixels=domain_pixels,
                pixel_area_ha=pixel_area_ha,
                question_id=QUESTION_ID,
            )
        )

    metric_metadata = {
        "metric": metric,
        "domain_path": str(
            domain_path
        ),
        "domain_pixels": int(
            domain_pixels
        ),
        "domain_area_ha": float(
            domain_pixels
            * pixel_area_ha
        ),
        "pixel_area_ha": float(
            pixel_area_ha
        ),
        "width": width,
        "height": height,
        "crs": str(
            ref["crs"]
        ),
        "class_codes": [
            int(x)
            for x in class_codes
        ],
        "raster_paths": {
            window: str(path)
            for window, path
            in raster_paths.items()
        },
    }

    return (
        area_rows,
        validation_rows,
        metric_metadata,
    )


# =============================================================================
# 9. MAIN STEP-02 ANALYSIS
# =============================================================================

def run_area_evidence(
    input_root: Path,
    output_root: Path,
    force: bool = False,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Execute Q01 for State, Trend and Performance independently.
    """

    registry = build_input_registry(
        input_root,
        output_root,
    )

    output_paths = build_output_paths(
        output_root
    )

    guard_existing_outputs(
        output_paths,
        force=force,
    )

    all_area_rows = []
    all_validation_rows = []
    metric_metadata = {}

    overall_t0 = time.perf_counter()

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        area_rows, validation_rows, metadata = analyse_metric(
            metric=metric,
            domain_path=registry[
                metric
            ]["domain"],
            raster_paths=registry[
                metric
            ]["rasters"],
            class_codes=METRIC_CLASSES[
                metric
            ],
            class_labels=CLASS_LABELS[
                metric
            ],
        )

        all_area_rows.extend(
            area_rows
        )

        all_validation_rows.extend(
            validation_rows
        )

        metric_metadata[
            metric
        ] = metadata

    # =========================================================================
    # LONG-FORM Q01 AREA TABLE
    # =========================================================================

    area_df = pd.DataFrame(
        all_area_rows
    )

    # Differences from Annual are calculated within the same
    # metric × class and therefore use an identical common-domain denominator.
    area_df = add_annual_differences(
        area_df,
        annual_window=REFERENCE_WINDOW,
    )

    # Stable ordering for human inspection.
    metric_order = {
        "State": 1,
        "Trend": 2,
        "Performance": 3,
    }

    window_order = {
        window: i
        for i, window in enumerate(
            WINDOWS,
            start=1,
        )
    }

    area_df["_metric_order"] = (
        area_df["metric"]
        .map(metric_order)
    )

    area_df["_window_order"] = (
        area_df["window"]
        .map(window_order)
    )

    area_df = (
        area_df
        .sort_values(
            [
                "_metric_order",
                "class_code",
                "_window_order",
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_window_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        area_df,
        output_paths[
            "area_long"
        ],
    )

    # =========================================================================
    # SEASONAL VARIABILITY SUMMARY
    # =========================================================================

    seasonal_df = (
        seasonal_variability_summary(
            area_df,
            seasonal_windows=SEASONAL_WINDOWS,
        )
    )

    # Attach Annual baseline to the seasonal range summary.
    annual_ref = (
        area_df[
            area_df["window"]
            == REFERENCE_WINDOW
        ][
            [
                "metric",
                "class_code",
                "class_label",
                "annual_pixels",
                "annual_area_ha",
                "annual_pct_of_common_domain",
                "common_domain_pixels",
                "pixel_area_ha",
            ]
        ]
        .drop_duplicates(
            [
                "metric",
                "class_code",
            ]
        )
    )

    seasonal_df = seasonal_df.merge(
        annual_ref,
        on=[
            "metric",
            "class_code",
            "class_label",
        ],
        how="left",
        validate="one_to_one",
    )

    seasonal_df[
        "max_absolute_seasonal_deviation_from_Annual_pp"
    ] = seasonal_df.apply(
        lambda row: max(
            abs(
                row[
                    "seasonal_min_pct"
                ]
                - row[
                    "annual_pct_of_common_domain"
                ]
            ),
            abs(
                row[
                    "seasonal_max_pct"
                ]
                - row[
                    "annual_pct_of_common_domain"
                ]
            ),
        ),
        axis=1,
    )

    seasonal_df["_metric_order"] = (
        seasonal_df[
            "metric"
        ].map(
            metric_order
        )
    )

    seasonal_df = (
        seasonal_df
        .sort_values(
            [
                "_metric_order",
                "class_code",
            ]
        )
        .drop(
            columns=[
                "_metric_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        seasonal_df,
        output_paths[
            "seasonal_summary"
        ],
    )

    # =========================================================================
    # ATOMIC Q01 EVIDENCE DATABASE
    # =========================================================================

    evidence_df = (
        area_table_to_evidence(
            area_df,
            question_id=QUESTION_ID,
            source_table=(
                output_paths[
                    "area_long"
                ].name
            ),
        )
    )

    save_csv(
        evidence_df,
        output_paths[
            "evidence_database"
        ],
    )

    # =========================================================================
    # PARTITION VALIDATION
    # =========================================================================

    validation_df = pd.DataFrame(
        all_validation_rows
    )

    save_csv(
        validation_df,
        output_paths[
            "partition_validation"
        ],
    )

    # =========================================================================
    # METADATA
    # =========================================================================

    metadata = {
        "script":
            "02_area_evidence.py",

        "question_id":
            QUESTION_ID,

        "question":
            (
                "Does the estimated area assigned to each "
                "metric class change when the observation "
                "window changes from Annual to seasonal quarters?"
            ),

        "timestamp":
            now(),

        "input_root":
            str(input_root),

        "output_root":
            str(output_root),

        "reference_window":
            REFERENCE_WINDOW,

        "windows":
            WINDOWS,

        "seasonal_windows":
            SEASONAL_WINDOWS,

        "domain_rule":
            (
                "Each metric is analysed on its own "
                "Step-01 common domain. The joint domain "
                "is not used for Q01."
            ),

        "metrics":
            metric_metadata,

        "class_labels":
            {
                metric: {
                    str(code): label
                    for code, label
                    in CLASS_LABELS[
                        metric
                    ].items()
                }
                for metric
                in CLASS_LABELS
            },

        "outputs":
            {
                key: str(path)
                for key, path
                in output_paths.items()
            },

        "elapsed_seconds":
            float(
                time.perf_counter()
                - overall_t0
            ),
    }

    save_json(
        metadata,
        output_paths[
            "run_metadata"
        ],
    )

    # =========================================================================
    # CONSOLE SUMMARY
    # =========================================================================

    print("\n" + "=" * 100)
    print("Q01 AREA EVIDENCE — SUMMARY")
    print("=" * 100)

    print(
        f"Rows in area table      : "
        f"{len(area_df):,}"
    )

    print(
        f"Rows in seasonal summary: "
        f"{len(seasonal_df):,}"
    )

    print(
        f"Evidence records        : "
        f"{len(evidence_df):,}"
    )

    print("\nLargest seasonal percentage-point ranges:")

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        subset = seasonal_df[
            seasonal_df[
                "metric"
            ] == metric
        ]

        if subset.empty:
            continue

        top = subset.sort_values(
            "seasonal_range_pp",
            ascending=False,
        ).iloc[0]

        print(
            f"  {metric:<11}: "
            f"{top['class_label']} | "
            f"range="
            f"{top['seasonal_range_pp']:.4f} pp | "
            f"Annual="
            f"{top['annual_pct_of_common_domain']:.4f}%"
        )

    print("\nOutputs:")

    for key, path in output_paths.items():
        print(
            f"  {key:<22}: {path}"
        )

    return (
        area_df,
        seasonal_df,
        evidence_df,
    )


# =============================================================================
# 10. MAIN
# =============================================================================

def main():
    args = parse_args()

    (
        config_path,
        input_root,
        output_root,
    ) = resolve_roots(
        args
    )

    print("\n" + "=" * 100)
    print("SEASONAL ROBUSTNESS — STEP 02: AREA EVIDENCE")
    print("=" * 100)

    print(
        f"Start       : {now()}"
    )

    print(
        f"Question    : {QUESTION_ID}"
    )

    print(
        f"Config      : {config_path}"
    )

    print(
        f"Input root  : {input_root}"
    )

    print(
        f"Output root : {output_root}"
    )

    print(
        f"Force       : {args.force}"
    )

    run_area_evidence(
        input_root=input_root,
        output_root=output_root,
        force=args.force,
    )

    print("\nSTATUS: PASS")
    print(
        "Q01 class-extent evidence was calculated "
        "successfully on the metric-specific common domains."
    )


if __name__ == "__main__":
    main()

# %%
