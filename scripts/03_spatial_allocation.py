#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_spatial_allocation.py
========================

Seasonal robustness analysis — Q02: SPATIAL ALLOCATION.

PURPOSE
-------
Q01 established whether the AMOUNT / CLASS COMPOSITION changes when the
observation window changes.

Q02 asks the stronger spatial question:

    Are the SAME PLACES receiving the same classifications?

This directly tests the proposition:

    "Stable hectares can hide unstable places."

QUESTIONS
---------
Q02a — Overall spatial consistency
    When Annual and seasonal products are compared on the exact same
    metric-specific common domain, what proportion of pixels retain the same
    class and what proportion change class?

Q02b — Class-specific spatial retention
    For each State, Trend or Performance class, how much of the Annual
    spatial footprint is:
        - retained in the same class,
        - lost to another class,
        - gained from another class?

    Class-specific overlap is summarised using:
        - Annual retention %
        - Seasonal overlap %
        - Jaccard similarity
        - Dice similarity

Q02c — Hidden spatial reallocation
    How much spatial reassignment is concealed by small net changes in class
    extent?

    For each metric × season:

        actual spatial disagreement
            = % of pixels whose class differs from Annual

        compositional shift
            = 0.5 * sum_c |p_season,c - p_annual,c|

    The compositional shift is the MINIMUM class reassignment required by the
    change in class totals alone.

    Therefore:

        excess_spatial_reallocation_pct
            = disagreement_pct - compositional_shift_pct

    This is the part of observed spatial reassignment that is not visible from
    class totals alone because losses and gains cancel in aggregate.

    Also reported:

        hidden_reallocation_share_pct
            = excess_spatial_reallocation_pct / disagreement_pct * 100

    Interpretation example:
        disagreement = 30%
        compositional shift = 5%
        excess reallocation = 25%
        hidden share = 83.3%

    This means that most observed spatial reclassification would be invisible
    if one looked only at net class extent.

Q02s — Cross-metric synthesis
    Which metric/season combinations show the strongest contrast between
    apparently stable extent and unstable spatial allocation?

ANALYSIS-DOMAIN RULE
--------------------
Each metric uses its OWN Step-01 common domain:

    State
      -> 01_common_domain_state_EA250m.tif

    Trend
      -> 01_common_domain_trend_EA250m.tif

    Performance
      -> 01_common_domain_performance_EA250m.tif

Within each metric, Annual is compared separately against:

    Jan_Mar
    Apr_Jun
    Jul_Sep
    Oct_Dec

The denominator is therefore identical for Annual and each seasonal window.

INDEPENDENCE
------------
This script does NOT require Step-02 CSV outputs.

It derives Annual and seasonal class totals directly from the same confusion
matrices used for spatial comparison. Therefore it can be rerun independently
after Step 01.

INPUTS
------
For each metric:
    - Step-01 metric-specific common-domain raster
    - Annual primary categorical raster
    - four seasonal primary categorical rasters

OUTPUTS
-------
Evidence:
    03_spatial_allocation_summary.csv
    03_spatial_class_overlap.csv
    03_spatial_transition_matrix_long.csv
    03_spatial_transition_matrix_wide.csv
    03_Q02_evidence_database.csv

Diagnostics:
    03_spatial_allocation_validation.csv
    03_spatial_allocation_run_metadata.json

IMPORTANT
---------
* Source rasters are READ ONLY.
* No resampling.
* Exact grid alignment is required.
* Unexpected class codes within the common domain cause a hard failure.
* Confusion-matrix totals must exactly equal the common-domain denominator.
* Jupyter/IPython safe:
      allow_abbrev=False
      parse_known_args()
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

QUESTION_PARENT = "Q02"

BLOCK_SIZE = 512


# =============================================================================
# 1. MAKE src/ IMPORTABLE
# =============================================================================

def _add_project_paths_to_sys_path() -> None:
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
        pixel_area_ha_from_resolution,
    )

except ImportError as exc:
    raise ImportError(
        "\nCould not import the SeasonalRobustness src/ modules.\n\n"
        "Expected structure:\n"
        "  analysis/\n"
        "      03_spatial_allocation.py\n"
        "      src/\n"
        "          __init__.py\n"
        "          io_utils.py\n"
        "          raster_validation.py\n"
        "          area_stats.py\n\n"
        f"Default project root:\n  {DEFAULT_PROJECT_ROOT}\n\n"
        f"Original import error: {exc}"
    ) from exc


# =============================================================================
# 2. METRIC CLASS DEFINITIONS
# =============================================================================

METRIC_CLASSES: Dict[str, list[int]] = {
    "State": [1, 2, 3, 4, 5, 6, 7],
    "Trend": [1, 2, 3],
    "Performance": [1, 2, 3, 4, 5],
}

# Conservative generic labels retained where authoritative production labels
# have not yet been inserted. Numerical analysis is unaffected.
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
# 3. ARGUMENTS
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Q02 seasonal robustness: spatial agreement, class overlap, "
            "transition matrices, and hidden spatial reallocation."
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
        help="Overwrite existing Step-03/Q02 outputs.",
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


def build_registry(
    input_root: Path,
    output_root: Path,
) -> dict:

    path_builders = {
        "State": state_path,
        "Trend": trend_path,
        "Performance": performance_path,
    }

    registry = {}

    for metric, builder in path_builders.items():

        registry[
            metric
        ] = {
            "domain": common_domain_path(
                output_root,
                metric,
            ),
            "rasters": {
                window: builder(
                    input_root,
                    window,
                )
                for window in ALL_WINDOWS
            },
        }

    return registry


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
        "summary": (
            evidence_dir
            / "03_spatial_allocation_summary.csv"
        ),
        "class_overlap": (
            evidence_dir
            / "03_spatial_class_overlap.csv"
        ),
        "transition_long": (
            evidence_dir
            / "03_spatial_transition_matrix_long.csv"
        ),
        "transition_wide": (
            evidence_dir
            / "03_spatial_transition_matrix_wide.csv"
        ),
        "evidence_database": (
            evidence_dir
            / "03_Q02_evidence_database.csv"
        ),
        "validation": (
            diagnostics_dir
            / "03_spatial_allocation_validation.csv"
        ),
        "metadata": (
            diagnostics_dir
            / "03_spatial_allocation_run_metadata.json"
        ),
    }


def guard_existing_outputs(
    output_paths: Mapping[str, Path],
    force: bool,
) -> None:

    existing = [
        path
        for path in output_paths.values()
        if exists_and_nonempty(
            path
        )
    ]

    if existing and not force:
        raise FileExistsError(
            "Q02/Step-03 output(s) already exist.\n"
            "Rerun with --force to overwrite:\n"
            + "\n".join(
                str(p)
                for p in existing
            )
        )


# =============================================================================
# 7. CONFUSION-MATRIX HELPERS
# =============================================================================

def empty_confusion(
    max_class_code: int,
) -> np.ndarray:
    """
    Matrix indexed directly by class code.
    Index 0 is unused because 0 is NoData/excluded.
    """
    return np.zeros(
        (
            max_class_code + 1,
            max_class_code + 1,
        ),
        dtype=np.int64,
    )


def accumulate_confusion(
    target: np.ndarray,
    annual: np.ndarray,
    seasonal: np.ndarray,
    domain: np.ndarray,
    max_class_code: int,
) -> None:
    """
    Efficient exact confusion counts using encoded np.bincount.
    """
    if not np.any(
        domain
    ):
        return

    a = annual[
        domain
    ].astype(
        np.int64,
        copy=False,
    )

    s = seasonal[
        domain
    ].astype(
        np.int64,
        copy=False,
    )

    base = (
        max_class_code + 1
    )

    encoded = (
        a * base
        + s
    )

    minlength = (
        base * base
    )

    counts = np.bincount(
        encoded,
        minlength=minlength,
    ).reshape(
        base,
        base,
    )

    target += counts


def cohen_kappa_from_matrix(
    matrix: np.ndarray,
    class_codes: list[int],
) -> float:
    """
    Cohen's kappa from an exact categorical confusion matrix.
    """
    m = matrix[
        np.ix_(
            class_codes,
            class_codes,
        )
    ].astype(
        float
    )

    n = float(
        m.sum()
    )

    if n == 0:
        return np.nan

    observed = float(
        np.trace(
            m
        )
        / n
    )

    row_marginals = m.sum(
        axis=1
    )

    col_marginals = m.sum(
        axis=0
    )

    expected = float(
        (
            row_marginals
            * col_marginals
        ).sum()
        / (
            n * n
        )
    )

    denominator = (
        1.0
        - expected
    )

    if np.isclose(
        denominator,
        0.0,
    ):
        return np.nan

    return float(
        (
            observed
            - expected
        )
        / denominator
    )


# =============================================================================
# 8. PROCESS ONE METRIC
# =============================================================================

def analyse_metric(
    metric: str,
    metric_registry: dict,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    list[dict],
    dict,
]:

    print("\n" + "=" * 100)
    print(
        f"Q02 SPATIAL ALLOCATION — {metric.upper()}"
    )
    print("=" * 100)

    domain_path = metric_registry[
        "domain"
    ]

    raster_paths = metric_registry[
        "rasters"
    ]

    required = [
        domain_path,
        *raster_paths.values(),
    ]

    require_files(
        required,
        label=f"{metric} Q02 inputs",
    )

    # -------------------------------------------------------------------------
    # Exact alignment.
    # -------------------------------------------------------------------------

    ref = validate_exact_alignment(
        domain_path,
        raster_paths.values(),
    )

    width = int(
        ref[
            "width"
        ]
    )

    height = int(
        ref[
            "height"
        ]
    )

    pixel_area_ha = (
        pixel_area_ha_from_resolution(
            ref[
                "resolution_x"
            ],
            ref[
                "resolution_y"
            ],
        )
    )

    print(
        f"[grid] PASS | "
        f"{width:,} x {height:,} | "
        f"{pixel_area_ha:.6f} ha/pixel"
    )

    class_codes = METRIC_CLASSES[
        metric
    ]

    class_labels = CLASS_LABELS[
        metric
    ]

    max_class_code = max(
        class_codes
    )

    # One exact confusion matrix for each Annual-vs-season comparison.
    confusion = {
        season: empty_confusion(
            max_class_code
        )
        for season in SEASONAL_WINDOWS
    }

    domain_pixels = 0

    unexpected = {
        window: {}
        for window in ALL_WINDOWS
    }

    # -------------------------------------------------------------------------
    # Blockwise read.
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
                    raster_paths[
                        window
                    ]
                )
            )
            for window in ALL_WINDOWS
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

        allowed_array = np.asarray(
            class_codes
        )

        for i, win in enumerate(
            windows,
            start=1,
        ):

            domain_arr = src_domain.read(
                1,
                window=win,
            )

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

            # Annual read once.
            annual = srcs[
                REFERENCE_WINDOW
            ].read(
                1,
                window=win,
            )

            annual_values = annual[
                domain
            ]

            annual_allowed = np.isin(
                annual_values,
                allowed_array,
            )

            if not np.all(
                annual_allowed
            ):

                values, counts = np.unique(
                    annual_values[
                        ~annual_allowed
                    ],
                    return_counts=True,
                )

                for value, count in zip(
                    values,
                    counts,
                ):
                    key = str(
                        value.item()
                        if hasattr(
                            value,
                            "item",
                        )
                        else value
                    )

                    unexpected[
                        REFERENCE_WINDOW
                    ][
                        key
                    ] = (
                        unexpected[
                            REFERENCE_WINDOW
                        ].get(
                            key,
                            0,
                        )
                        + int(
                            count
                        )
                    )

            for season in SEASONAL_WINDOWS:

                seasonal = srcs[
                    season
                ].read(
                    1,
                    window=win,
                )

                seasonal_values = seasonal[
                    domain
                ]

                seasonal_allowed = np.isin(
                    seasonal_values,
                    allowed_array,
                )

                if not np.all(
                    seasonal_allowed
                ):

                    values, counts = np.unique(
                        seasonal_values[
                            ~seasonal_allowed
                        ],
                        return_counts=True,
                    )

                    for value, count in zip(
                        values,
                        counts,
                    ):
                        key = str(
                            value.item()
                            if hasattr(
                                value,
                                "item",
                            )
                            else value
                        )

                        unexpected[
                            season
                        ][
                            key
                        ] = (
                            unexpected[
                                season
                            ].get(
                                key,
                                0,
                            )
                            + int(
                                count
                            )
                        )

                # Do not allow unexpected values to enter the matrix.
                valid_pair = (
                    domain
                    & np.isin(
                        annual,
                        allowed_array,
                    )
                    & np.isin(
                        seasonal,
                        allowed_array,
                    )
                )

                accumulate_confusion(
                    target=confusion[
                        season
                    ],
                    annual=annual,
                    seasonal=seasonal,
                    domain=valid_pair,
                    max_class_code=max_class_code,
                )

            if (
                i % 100 == 0
                or i == n_windows
            ):
                print(
                    f"[{metric}] "
                    f"{i:,}/{n_windows:,} blocks | "
                    f"domain={domain_pixels:,} px | "
                    f"elapsed="
                    f"{fmt_seconds(time.perf_counter() - t0)}"
                )

    # -------------------------------------------------------------------------
    # Hard failure on unexpected class codes.
    # -------------------------------------------------------------------------

    unexpected_nonempty = {
        window: values
        for window, values in unexpected.items()
        if values
    }

    if unexpected_nonempty:
        raise RuntimeError(
            f"{metric}: unexpected categorical values were found "
            f"inside the Step-01 common domain: "
            f"{unexpected_nonempty}"
        )

    # =========================================================================
    # BUILD OUTPUT ROWS FROM CONFUSION MATRICES
    # =========================================================================

    summary_rows = []
    class_rows = []
    transition_rows = []
    validation_rows = []

    for season in SEASONAL_WINDOWS:

        matrix = confusion[
            season
        ]

        sub = matrix[
            np.ix_(
                class_codes,
                class_codes,
            )
        ]

        matrix_total = int(
            sub.sum()
        )

        matrix_pass = (
            matrix_total
            == domain_pixels
        )

        validation_rows.append(
            {
                "metric":
                    metric,

                "reference_window":
                    REFERENCE_WINDOW,

                "season":
                    season,

                "common_domain_pixels":
                    int(
                        domain_pixels
                    ),

                "confusion_matrix_pixels":
                    matrix_total,

                "difference":
                    matrix_total
                    - domain_pixels,

                "unexpected_values":
                    "{}",

                "matrix_partition_pass":
                    bool(
                        matrix_pass
                    ),
            }
        )

        if not matrix_pass:
            raise RuntimeError(
                f"{metric} {season}: confusion matrix total "
                f"{matrix_total:,} does not equal common domain "
                f"{domain_pixels:,}."
            )

        # ---------------------------------------------------------------------
        # Marginals / agreement.
        # ---------------------------------------------------------------------

        annual_counts = {
            code: int(
                matrix[
                    code,
                    class_codes
                ].sum()
            )
            for code in class_codes
        }

        seasonal_counts = {
            code: int(
                matrix[
                    class_codes,
                    code
                ].sum()
            )
            for code in class_codes
        }

        agreement_pixels = int(
            sum(
                int(
                    matrix[
                        code,
                        code
                    ]
                )
                for code in class_codes
            )
        )

        disagreement_pixels = (
            domain_pixels
            - agreement_pixels
        )

        agreement_pct = (
            agreement_pixels
            / domain_pixels
            * 100.0
            if domain_pixels > 0
            else np.nan
        )

        disagreement_pct = (
            disagreement_pixels
            / domain_pixels
            * 100.0
            if domain_pixels > 0
            else np.nan
        )

        # ---------------------------------------------------------------------
        # Extent-only class compositional shift.
        # ---------------------------------------------------------------------

        annual_pct = np.asarray(
            [
                annual_counts[
                    code
                ]
                / domain_pixels
                * 100.0
                for code in class_codes
            ],
            dtype=float,
        )

        seasonal_pct = np.asarray(
            [
                seasonal_counts[
                    code
                ]
                / domain_pixels
                * 100.0
                for code in class_codes
            ],
            dtype=float,
        )

        class_extent_diffs_pp = (
            seasonal_pct
            - annual_pct
        )

        compositional_shift_pct = (
            0.5
            * float(
                np.sum(
                    np.abs(
                        class_extent_diffs_pp
                    )
                )
            )
        )

        # Actual disagreement can only be >= the marginal-distribution shift.
        excess_spatial_reallocation_pct = (
            disagreement_pct
            - compositional_shift_pct
        )

        # Numerical safeguard against tiny floating noise.
        if (
            excess_spatial_reallocation_pct
            < 0
            and abs(
                excess_spatial_reallocation_pct
            )
            < 1e-10
        ):
            excess_spatial_reallocation_pct = 0.0

        if (
            excess_spatial_reallocation_pct
            < -1e-8
        ):
            raise RuntimeError(
                f"{metric} {season}: disagreement "
                f"({disagreement_pct}) is unexpectedly below "
                f"compositional shift ({compositional_shift_pct})."
            )

        hidden_reallocation_share_pct = (
            excess_spatial_reallocation_pct
            / disagreement_pct
            * 100.0
            if disagreement_pct > 0
            else np.nan
        )

        # A scale-free ratio can be informative, but is undefined when extent
        # composition is identical.
        disagreement_to_composition_ratio = (
            disagreement_pct
            / compositional_shift_pct
            if compositional_shift_pct > 0
            else np.nan
        )

        kappa = cohen_kappa_from_matrix(
            matrix,
            class_codes,
        )

        largest_extent_change_idx = int(
            np.argmax(
                np.abs(
                    class_extent_diffs_pp
                )
            )
        )

        largest_extent_class = int(
            class_codes[
                largest_extent_change_idx
            ]
        )

        largest_extent_change_signed_pp = float(
            class_extent_diffs_pp[
                largest_extent_change_idx
            ]
        )

        summary_rows.append(
            {
                "parent_question_id":
                    QUESTION_PARENT,

                "question_id":
                    "Q02a/Q02c",

                "metric":
                    metric,

                "reference_window":
                    REFERENCE_WINDOW,

                "season":
                    season,

                "common_domain_pixels":
                    int(
                        domain_pixels
                    ),

                "common_domain_area_ha":
                    float(
                        domain_pixels
                        * pixel_area_ha
                    ),

                "agreement_pixels":
                    agreement_pixels,

                "agreement_area_ha":
                    float(
                        agreement_pixels
                        * pixel_area_ha
                    ),

                "agreement_pct":
                    float(
                        agreement_pct
                    ),

                "disagreement_pixels":
                    int(
                        disagreement_pixels
                    ),

                "disagreement_area_ha":
                    float(
                        disagreement_pixels
                        * pixel_area_ha
                    ),

                "disagreement_pct":
                    float(
                        disagreement_pct
                    ),

                "cohens_kappa":
                    float(
                        kappa
                    )
                    if np.isfinite(
                        kappa
                    )
                    else np.nan,

                "compositional_shift_pct":
                    float(
                        compositional_shift_pct
                    ),

                "excess_spatial_reallocation_pct":
                    float(
                        excess_spatial_reallocation_pct
                    ),

                "hidden_reallocation_share_pct":
                    float(
                        hidden_reallocation_share_pct
                    )
                    if np.isfinite(
                        hidden_reallocation_share_pct
                    )
                    else np.nan,

                "disagreement_to_composition_ratio":
                    float(
                        disagreement_to_composition_ratio
                    )
                    if np.isfinite(
                        disagreement_to_composition_ratio
                    )
                    else np.nan,

                "class_with_largest_net_extent_change":
                    largest_extent_class,

                "class_label_with_largest_net_extent_change":
                    class_labels[
                        largest_extent_class
                    ],

                "largest_net_extent_change_signed_pp":
                    largest_extent_change_signed_pp,

                "largest_net_extent_change_absolute_pp":
                    abs(
                        largest_extent_change_signed_pp
                    ),

                "pixel_area_ha":
                    float(
                        pixel_area_ha
                    ),
            }
        )

        # ---------------------------------------------------------------------
        # Class-specific spatial overlap.
        # ---------------------------------------------------------------------

        for code in class_codes:

            annual_n = int(
                annual_counts[
                    code
                ]
            )

            seasonal_n = int(
                seasonal_counts[
                    code
                ]
            )

            retained = int(
                matrix[
                    code,
                    code
                ]
            )

            lost = (
                annual_n
                - retained
            )

            gained = (
                seasonal_n
                - retained
            )

            union_n = (
                annual_n
                + seasonal_n
                - retained
            )

            net_change = (
                seasonal_n
                - annual_n
            )

            annual_retention_pct = (
                retained
                / annual_n
                * 100.0
                if annual_n > 0
                else np.nan
            )

            seasonal_overlap_pct = (
                retained
                / seasonal_n
                * 100.0
                if seasonal_n > 0
                else np.nan
            )

            lost_pct_of_annual = (
                lost
                / annual_n
                * 100.0
                if annual_n > 0
                else np.nan
            )

            gained_pct_of_seasonal = (
                gained
                / seasonal_n
                * 100.0
                if seasonal_n > 0
                else np.nan
            )

            jaccard = (
                retained
                / union_n
                if union_n > 0
                else np.nan
            )

            dice = (
                2.0
                * retained
                / (
                    annual_n
                    + seasonal_n
                )
                if (
                    annual_n
                    + seasonal_n
                ) > 0
                else np.nan
            )

            annual_pct_class = (
                annual_n
                / domain_pixels
                * 100.0
            )

            seasonal_pct_class = (
                seasonal_n
                / domain_pixels
                * 100.0
            )

            net_change_pp = (
                seasonal_pct_class
                - annual_pct_class
            )

            # Class-level gross turnover counts losses + gains.
            # This is not a unique-pixel count because a changed pixel is a
            # loss from one class and a gain to another.
            gross_class_turnover = (
                lost
                + gained
            )

            gross_class_turnover_pct_domain = (
                gross_class_turnover
                / domain_pixels
                * 100.0
            )

            class_rows.append(
                {
                    "parent_question_id":
                        QUESTION_PARENT,

                    "question_id":
                        "Q02b",

                    "metric":
                        metric,

                    "reference_window":
                        REFERENCE_WINDOW,

                    "season":
                        season,

                    "class_code":
                        int(
                            code
                        ),

                    "class_label":
                        class_labels[
                            code
                        ],

                    "common_domain_pixels":
                        int(
                            domain_pixels
                        ),

                    "annual_pixels":
                        annual_n,

                    "annual_area_ha":
                        float(
                            annual_n
                            * pixel_area_ha
                        ),

                    "annual_pct_of_domain":
                        float(
                            annual_pct_class
                        ),

                    "seasonal_pixels":
                        seasonal_n,

                    "seasonal_area_ha":
                        float(
                            seasonal_n
                            * pixel_area_ha
                        ),

                    "seasonal_pct_of_domain":
                        float(
                            seasonal_pct_class
                        ),

                    "net_extent_change_pixels":
                        int(
                            net_change
                        ),

                    "net_extent_change_ha":
                        float(
                            net_change
                            * pixel_area_ha
                        ),

                    "net_extent_change_pp":
                        float(
                            net_change_pp
                        ),

                    "retained_same_class_pixels":
                        retained,

                    "retained_same_class_area_ha":
                        float(
                            retained
                            * pixel_area_ha
                        ),

                    "annual_retention_pct":
                        float(
                            annual_retention_pct
                        )
                        if np.isfinite(
                            annual_retention_pct
                        )
                        else np.nan,

                    "seasonal_overlap_pct":
                        float(
                            seasonal_overlap_pct
                        )
                        if np.isfinite(
                            seasonal_overlap_pct
                        )
                        else np.nan,

                    "lost_from_annual_class_pixels":
                        int(
                            lost
                        ),

                    "lost_from_annual_class_area_ha":
                        float(
                            lost
                            * pixel_area_ha
                        ),

                    "lost_pct_of_annual_class":
                        float(
                            lost_pct_of_annual
                        )
                        if np.isfinite(
                            lost_pct_of_annual
                        )
                        else np.nan,

                    "gained_into_seasonal_class_pixels":
                        int(
                            gained
                        ),

                    "gained_into_seasonal_class_area_ha":
                        float(
                            gained
                            * pixel_area_ha
                        ),

                    "gained_pct_of_seasonal_class":
                        float(
                            gained_pct_of_seasonal
                        )
                        if np.isfinite(
                            gained_pct_of_seasonal
                        )
                        else np.nan,

                    "union_pixels":
                        int(
                            union_n
                        ),

                    "jaccard":
                        float(
                            jaccard
                        )
                        if np.isfinite(
                            jaccard
                        )
                        else np.nan,

                    "dice":
                        float(
                            dice
                        )
                        if np.isfinite(
                            dice
                        )
                        else np.nan,

                    "gross_class_turnover_pixels":
                        int(
                            gross_class_turnover
                        ),

                    "gross_class_turnover_pct_domain":
                        float(
                            gross_class_turnover_pct_domain
                        ),

                    "pixel_area_ha":
                        float(
                            pixel_area_ha
                        ),
                }
            )

        # ---------------------------------------------------------------------
        # Transition matrix long table.
        # ---------------------------------------------------------------------

        for annual_code in class_codes:

            annual_class_n = int(
                annual_counts[
                    annual_code
                ]
            )

            for seasonal_code in class_codes:

                pixels = int(
                    matrix[
                        annual_code,
                        seasonal_code
                    ]
                )

                seasonal_class_n = int(
                    seasonal_counts[
                        seasonal_code
                    ]
                )

                transition_rows.append(
                    {
                        "parent_question_id":
                            QUESTION_PARENT,

                        "question_id":
                            "Q02b",

                        "metric":
                            metric,

                        "reference_window":
                            REFERENCE_WINDOW,

                        "season":
                            season,

                        "annual_class_code":
                            int(
                                annual_code
                            ),

                        "annual_class_label":
                            class_labels[
                                annual_code
                            ],

                        "seasonal_class_code":
                            int(
                                seasonal_code
                            ),

                        "seasonal_class_label":
                            class_labels[
                                seasonal_code
                            ],

                        "pixels":
                            pixels,

                        "area_ha":
                            float(
                                pixels
                                * pixel_area_ha
                            ),

                        "pct_of_common_domain":
                            (
                                pixels
                                / domain_pixels
                                * 100.0
                                if domain_pixels > 0
                                else np.nan
                            ),

                        "pct_of_annual_class":
                            (
                                pixels
                                / annual_class_n
                                * 100.0
                                if annual_class_n > 0
                                else np.nan
                            ),

                        "pct_of_seasonal_class":
                            (
                                pixels
                                / seasonal_class_n
                                * 100.0
                                if seasonal_class_n > 0
                                else np.nan
                            ),

                        "is_same_class":
                            bool(
                                annual_code
                                == seasonal_code
                            ),
                    }
                )

    metadata = {
        "metric":
            metric,

        "common_domain_path":
            str(
                domain_path
            ),

        "common_domain_pixels":
            int(
                domain_pixels
            ),

        "common_domain_area_ha":
            float(
                domain_pixels
                * pixel_area_ha
            ),

        "pixel_area_ha":
            float(
                pixel_area_ha
            ),

        "classes":
            class_codes,

        "class_labels":
            {
                str(
                    key
                ): value
                for key, value
                in class_labels.items()
            },

        "crs":
            str(
                ref[
                    "crs"
                ]
            ),

        "width":
            width,

        "height":
            height,

        "input_rasters":
            {
                window: str(
                    path
                )
                for window, path
                in raster_paths.items()
            },
    }

    return (
        summary_rows,
        class_rows,
        transition_rows,
        validation_rows,
        metadata,
    )


# =============================================================================
# 9. WIDE TRANSITION TABLE
# =============================================================================

def build_transition_wide(
    transition_df: pd.DataFrame,
) -> pd.DataFrame:

    wide = transition_df.pivot_table(
        index=[
            "metric",
            "reference_window",
            "season",
            "annual_class_code",
            "annual_class_label",
        ],
        columns=[
            "seasonal_class_code"
        ],
        values="pct_of_annual_class",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    # Stable readable column names.
    new_columns = []

    for col in wide.columns:
        if isinstance(
            col,
            tuple,
        ):
            # Pivot tables may return MultiIndex columns.
            parts = [
                str(x)
                for x in col
                if str(x) not in (
                    "",
                    "None",
                )
            ]

            name = "_".join(
                parts
            )
        else:
            name = str(
                col
            )

        if name.isdigit():
            name = (
                "pct_to_seasonal_class_"
                + name
            )

        new_columns.append(
            name
        )

    wide.columns = new_columns

    return wide


# =============================================================================
# 10. ATOMIC EVIDENCE DATABASE
# =============================================================================

def build_evidence_database(
    summary_df: pd.DataFrame,
    class_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    # -------------------------------------------------------------------------
    # Overall metric × season evidence.
    # -------------------------------------------------------------------------

    summary_stats = [
        (
            "agreement_pct",
            "percent",
            "Q02a",
        ),
        (
            "disagreement_pct",
            "percent",
            "Q02a",
        ),
        (
            "cohens_kappa",
            "unitless",
            "Q02a",
        ),
        (
            "compositional_shift_pct",
            "percent",
            "Q02c",
        ),
        (
            "excess_spatial_reallocation_pct",
            "percentage_points",
            "Q02c",
        ),
        (
            "hidden_reallocation_share_pct",
            "percent",
            "Q02c",
        ),
        (
            "disagreement_to_composition_ratio",
            "ratio",
            "Q02c",
        ),
    ]

    for _, row in summary_df.iterrows():

        for statistic, unit, question_id in summary_stats:

            value = row[
                statistic
            ]

            if pd.isna(
                value
            ):
                continue

            rows.append(
                {
                    "parent_question_id":
                        QUESTION_PARENT,

                    "question_id":
                        question_id,

                    "metric":
                        row[
                            "metric"
                        ],

                    "analysis_level":
                        "Africa_common_domain",

                    "reference_window":
                        row[
                            "reference_window"
                        ],

                    "window":
                        row[
                            "season"
                        ],

                    "class_code":
                        np.nan,

                    "class_label":
                        "All classes",

                    "statistic":
                        statistic,

                    "value":
                        value,

                    "unit":
                        unit,

                    "denominator":
                        "metric-specific common domain",

                    "n_pixels":
                        row[
                            "common_domain_pixels"
                        ],

                    "source_table":
                        "03_spatial_allocation_summary.csv",
                }
            )

    # -------------------------------------------------------------------------
    # Class-specific overlap evidence.
    # -------------------------------------------------------------------------

    class_stats = [
        (
            "annual_retention_pct",
            "percent",
        ),
        (
            "seasonal_overlap_pct",
            "percent",
        ),
        (
            "lost_pct_of_annual_class",
            "percent",
        ),
        (
            "gained_pct_of_seasonal_class",
            "percent",
        ),
        (
            "jaccard",
            "unitless",
        ),
        (
            "dice",
            "unitless",
        ),
        (
            "net_extent_change_pp",
            "percentage_points",
        ),
        (
            "gross_class_turnover_pct_domain",
            "percent",
        ),
    ]

    for _, row in class_df.iterrows():

        for statistic, unit in class_stats:

            value = row[
                statistic
            ]

            if pd.isna(
                value
            ):
                continue

            rows.append(
                {
                    "parent_question_id":
                        QUESTION_PARENT,

                    "question_id":
                        "Q02b",

                    "metric":
                        row[
                            "metric"
                        ],

                    "analysis_level":
                        "Africa_common_domain",

                    "reference_window":
                        row[
                            "reference_window"
                        ],

                    "window":
                        row[
                            "season"
                        ],

                    "class_code":
                        row[
                            "class_code"
                        ],

                    "class_label":
                        row[
                            "class_label"
                        ],

                    "statistic":
                        statistic,

                    "value":
                        value,

                    "unit":
                        unit,

                    "denominator":
                        "metric-specific common domain/class",

                    "n_pixels":
                        row[
                            "common_domain_pixels"
                        ],

                    "source_table":
                        "03_spatial_class_overlap.csv",
                }
            )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 11. MAIN ANALYSIS
# =============================================================================

def run_spatial_allocation(
    input_root: Path,
    output_root: Path,
    force: bool = False,
):

    registry = build_registry(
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

    all_summary = []
    all_class = []
    all_transition = []
    all_validation = []
    metric_metadata = {}

    t0 = time.perf_counter()

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        (
            summary_rows,
            class_rows,
            transition_rows,
            validation_rows,
            metadata,
        ) = analyse_metric(
            metric=metric,
            metric_registry=registry[
                metric
            ],
        )

        all_summary.extend(
            summary_rows
        )

        all_class.extend(
            class_rows
        )

        all_transition.extend(
            transition_rows
        )

        all_validation.extend(
            validation_rows
        )

        metric_metadata[
            metric
        ] = metadata

    # =========================================================================
    # TABLES
    # =========================================================================

    summary_df = pd.DataFrame(
        all_summary
    )

    class_df = pd.DataFrame(
        all_class
    )

    transition_df = pd.DataFrame(
        all_transition
    )

    validation_df = pd.DataFrame(
        all_validation
    )

    metric_order = {
        "State": 1,
        "Trend": 2,
        "Performance": 3,
    }

    season_order = {
        season: i
        for i, season in enumerate(
            SEASONAL_WINDOWS,
            start=1,
        )
    }

    # Stable sort.
    for df in [
        summary_df,
        class_df,
        transition_df,
        validation_df,
    ]:
        if "metric" in df.columns:
            df[
                "_metric_order"
            ] = df[
                "metric"
            ].map(
                metric_order
            )

        if "season" in df.columns:
            df[
                "_season_order"
            ] = df[
                "season"
            ].map(
                season_order
            )

    summary_df = (
        summary_df
        .sort_values(
            [
                "_metric_order",
                "_season_order",
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_season_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    class_df = (
        class_df
        .sort_values(
            [
                "_metric_order",
                "class_code",
                "_season_order",
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_season_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    transition_df = (
        transition_df
        .sort_values(
            [
                "_metric_order",
                "_season_order",
                "annual_class_code",
                "seasonal_class_code",
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_season_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    validation_df = (
        validation_df
        .sort_values(
            [
                "_metric_order",
                "_season_order",
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_season_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # -------------------------------------------------------------------------
    # Wide transition table.
    # -------------------------------------------------------------------------

    transition_wide_df = build_transition_wide(
        transition_df
    )

    # -------------------------------------------------------------------------
    # Atomic evidence.
    # -------------------------------------------------------------------------

    evidence_df = build_evidence_database(
        summary_df,
        class_df,
    )

    # =========================================================================
    # WRITE OUTPUTS
    # =========================================================================

    save_csv(
        summary_df,
        output_paths[
            "summary"
        ],
    )

    save_csv(
        class_df,
        output_paths[
            "class_overlap"
        ],
    )

    save_csv(
        transition_df,
        output_paths[
            "transition_long"
        ],
    )

    save_csv(
        transition_wide_df,
        output_paths[
            "transition_wide"
        ],
    )

    save_csv(
        evidence_df,
        output_paths[
            "evidence_database"
        ],
    )

    save_csv(
        validation_df,
        output_paths[
            "validation"
        ],
    )

    # =========================================================================
    # METADATA
    # =========================================================================

    metadata = {
        "script":
            "03_spatial_allocation.py",

        "timestamp":
            now(),

        "parent_question_id":
            QUESTION_PARENT,

        "questions": {
            "Q02a": (
                "When Annual and seasonal products are compared on the exact "
                "same metric-specific common domain, what proportion of pixels "
                "retain the same class and what proportion change class?"
            ),
            "Q02b": (
                "For each class, how much of the Annual spatial footprint is "
                "retained, lost or gained under each seasonal observation "
                "window?"
            ),
            "Q02c": (
                "How much actual pixel reassignment is hidden by small net "
                "changes in class extent?"
            ),
            "Q02s": (
                "Which metric/season combinations show the strongest contrast "
                "between apparently stable class extent and unstable spatial "
                "allocation?"
            ),
        },

        "reference_window":
            REFERENCE_WINDOW,

        "seasonal_windows":
            SEASONAL_WINDOWS,

        "domain_rule": (
            "Each metric uses its own Step-01 common domain; Annual and every "
            "season are compared on exactly the same pixels."
        ),

        "compositional_shift_definition": (
            "0.5 * sum across classes of the absolute percentage-point "
            "difference between seasonal and Annual class proportions."
        ),

        "excess_spatial_reallocation_definition": (
            "disagreement_pct - compositional_shift_pct"
        ),

        "hidden_reallocation_share_definition": (
            "excess_spatial_reallocation_pct / disagreement_pct * 100"
        ),

        "interpretation_warning": (
            "Gross class turnover counts class losses plus gains and therefore "
            "is not a unique-pixel count. Overall disagreement_pixels is the "
            "unique-pixel spatial reclassification count."
        ),

        "input_root":
            str(
                input_root
            ),

        "output_root":
            str(
                output_root
            ),

        "metric_metadata":
            metric_metadata,

        "outputs": {
            key: str(
                value
            )
            for key, value
            in output_paths.items()
        },

        "elapsed_seconds":
            float(
                time.perf_counter()
                - t0
            ),
    }

    save_json(
        metadata,
        output_paths[
            "metadata"
        ],
    )

    # =========================================================================
    # CONSOLE SUMMARY
    # =========================================================================

    print("\n" + "=" * 100)
    print("Q02 SPATIAL ALLOCATION — SUMMARY")
    print("=" * 100)

    print(
        f"Metric × season summaries : "
        f"{len(summary_df):,}"
    )

    print(
        f"Class-overlap rows         : "
        f"{len(class_df):,}"
    )

    print(
        f"Transition rows            : "
        f"{len(transition_df):,}"
    )

    print(
        f"Atomic evidence rows       : "
        f"{len(evidence_df):,}"
    )

    print("\nAnnual-vs-season spatial disagreement:")

    for _, row in summary_df.iterrows():

        print(
            f"  {row['metric']:<11} | "
            f"{row['season']:<8} | "
            f"changed="
            f"{row['disagreement_pct']:>7.3f}% | "
            f"composition="
            f"{row['compositional_shift_pct']:>7.3f}% | "
            f"excess="
            f"{row['excess_spatial_reallocation_pct']:>7.3f}% | "
            f"hidden-share="
            f"{row['hidden_reallocation_share_pct']:>7.2f}% | "
            f"kappa="
            f"{row['cohens_kappa']:.4f}"
        )

    print("\nStrongest 'stable hectares / unstable places' contrast:")

    if not summary_df.empty:

        # Maximum fraction of actual disagreement hidden from class totals.
        candidate = (
            summary_df
            .dropna(
                subset=[
                    "hidden_reallocation_share_pct"
                ]
            )
            .sort_values(
                [
                    "hidden_reallocation_share_pct",
                    "disagreement_pct",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
            .iloc[
                0
            ]
        )

        print(
            f"  {candidate['metric']} | "
            f"{candidate['season']} | "
            f"disagreement="
            f"{candidate['disagreement_pct']:.3f}% | "
            f"compositional shift="
            f"{candidate['compositional_shift_pct']:.3f}% | "
            f"hidden reallocation share="
            f"{candidate['hidden_reallocation_share_pct']:.2f}%"
        )

    print("\nOutputs:")

    for key, path in output_paths.items():
        print(
            f"  {key:<20}: {path}"
        )

    return {
        "summary": summary_df,
        "class_overlap": class_df,
        "transition_long": transition_df,
        "transition_wide": transition_wide_df,
        "evidence": evidence_df,
        "validation": validation_df,
    }


# =============================================================================
# 12. MAIN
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
    print("SEASONAL ROBUSTNESS — STEP 03: Q02 SPATIAL ALLOCATION")
    print("=" * 100)

    print(
        f"Start       : {now()}"
    )

    print(
        f"Question    : Q02"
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

    run_spatial_allocation(
        input_root=input_root,
        output_root=output_root,
        force=args.force,
    )

    print("\nSTATUS: PASS")
    print(
        "Q02 spatial-allocation evidence was calculated successfully."
    )


if __name__ == "__main__":
    main()

# %%
