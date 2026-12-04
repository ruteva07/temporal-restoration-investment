#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02b_contextual_area_evidence.py
===============================

Seasonal robustness analysis — contextual extension of Step 02 / Q01.

PURPOSE
-------
Step 02 established the Africa-wide extent result:

    Q01a — Africa-wide:
    Does the proportion/area assigned to each State, Trend or Performance
    class change when the observation window changes from Annual to a
    seasonal quarter?

This script extends the SAME extent/composition question to the three
PRIMARY contextual scales:

    Q01b — Country:
    Does seasonal sensitivity in class extent vary among countries,
    indicating that an Africa-wide aggregate may mask jurisdiction-specific
    instability?

    Q01c — Ecoregion:
    Does seasonal sensitivity in class extent vary among ecoregions,
    indicating ecological-context dependence?

    Q01d — Africa × LULC:
    Does seasonal sensitivity in class extent differ among major LULC
    classes across Africa, indicating land-system dependence?

SYNTHESIS QUESTION
------------------
    Q01s — Cross-scale synthesis:
    Does the continental result understate heterogeneity that becomes visible
    at policy (country), ecological (ecoregion), or land-system (LULC) scales?

WHAT THIS SCRIPT DOES NOT ANSWER
--------------------------------
This remains an EXTENT / CLASS-COMPOSITION analysis.

It does NOT answer whether the SAME PIXELS are classified in Annual and
seasonal windows. That is the later spatial-allocation question (Q02).

The compositional-shift statistic calculated here is therefore NOT a
pixel-overlap statistic.

ANALYSIS-DOMAIN RULE
--------------------
Every metric uses its own Step-01 common domain:

    State       -> 01_common_domain_state_EA250m.tif
    Trend       -> 01_common_domain_trend_EA250m.tif
    Performance -> 01_common_domain_performance_EA250m.tif

Within each contextual analysis, the metric-specific common domain is further
restricted to pixels having a valid context ID:

    Country    : Country_ID > 0
    Ecoregion  : Ecoregion_ID > 0
    Africa×LULC: LULC code in 1..11

The denominator for a given metric × context is therefore IDENTICAL for
Annual and all four seasonal windows.

COMPOSITIONAL SHIFT
-------------------
For a metric with classes c, and one context unit:

    shift = 0.5 * sum_c |p_season,c - p_annual,c|

where p is percent of the metric/context common domain.

Interpretation:
    The value is the total change in CLASS COMPOSITION needed to transform
    the Annual class distribution into the seasonal class distribution.

Example:
    shift = 8 means the seasonal class composition differs from Annual by
    8% of that contextual domain in distributional terms.

Important:
    This does NOT mean that exactly 8% of pixels changed location/class.
    Actual pixel reallocation is tested later in Q02.

OUTPUTS
-------
Evidence:
  02b_contextual_area_evidence_long.csv
  02b_contextual_class_sensitivity_summary.csv
  02b_contextual_compositional_shift.csv
  02b_context_sensitivity_rankings.csv
  02b_cross_context_distribution_summary.csv
  02b_Q01_context_evidence_database.csv

Diagnostics:
  02b_context_partition_validation.csv
  02b_context_domain_summary.csv
  02b_contextual_area_run_metadata.json

DESIGN PRINCIPLE
----------------
All context units are calculated, but small contextual domains are FLAGGED
rather than silently removed. This permits complete reproducibility while
preventing tiny units from dominating interpretation.

Default small-domain flag:
    < 100 km²

This threshold is an interpretation flag only; it does NOT exclude data.

INDEPENDENT EXECUTION
---------------------
Run this script directly.

You do NOT run src/io_utils.py, src/raster_validation.py, etc. separately.
They are imported automatically.

Jupyter/IPython safe:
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

BLOCK_SIZE = 512

# Interpretation flag only. No context is excluded.
SMALL_DOMAIN_AREA_KM2 = 100.0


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
        "\nCould not import the reusable SeasonalRobustness src/ modules.\n\n"
        "Expected structure:\n"
        "  analysis/\n"
        "      02b_contextual_area_evidence.py\n"
        "      src/\n"
        "          __init__.py\n"
        "          io_utils.py\n"
        "          raster_validation.py\n"
        "          area_stats.py\n\n"
        f"Default project root:\n  {DEFAULT_PROJECT_ROOT}\n\n"
        f"Original import error: {exc}"
    ) from exc


# =============================================================================
# 2. METRIC CLASSES
# =============================================================================

METRIC_CLASSES: Dict[str, list[int]] = {
    "State": [1, 2, 3, 4, 5, 6, 7],
    "Trend": [1, 2, 3],
    "Performance": [1, 2, 3, 4, 5],
}

# Conservative labels retained for State/Performance until authoritative
# production lookups are inserted.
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
# 3. CONTEXT DEFINITIONS
# =============================================================================

# The input audit established these valid ranges.
CONTEXT_DEFINITIONS = {
    "Country": {
        "question_id": "Q01b",
        "analysis_level": "Country",
        "context_type": "country",
        "valid_ids": list(range(1, 50)),
        "generic_label_prefix": "Country ID",
        "question": (
            "Does seasonal sensitivity in class extent vary among countries, "
            "indicating that the Africa-wide aggregate may mask "
            "jurisdiction-specific instability?"
        ),
    },
    "Ecoregion": {
        "question_id": "Q01c",
        "analysis_level": "Ecoregion",
        "context_type": "ecoregion",
        "valid_ids": list(range(1, 119)),
        "generic_label_prefix": "Ecoregion ID",
        "question": (
            "Does seasonal sensitivity in class extent vary among ecoregions, "
            "indicating ecological-context dependence?"
        ),
    },
    "Africa_X_LULC": {
        "question_id": "Q01d",
        "analysis_level": "Africa_X_LULC",
        "context_type": "lulc",
        "valid_ids": list(range(1, 12)),
        "generic_label_prefix": "LULC class",
        "question": (
            "Does seasonal sensitivity in class extent differ among major "
            "LULC classes across Africa, indicating land-system dependence?"
        ),
    },
}


# =============================================================================
# 4. ARGUMENTS
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Contextual extension of Q01 extent robustness: "
            "Country, Ecoregion and Africa × LULC."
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
        "--small-domain-km2",
        type=float,
        default=SMALL_DOMAIN_AREA_KM2,
        help=(
            "Context-domain area below which results are flagged as small. "
            "This does not exclude them."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Step-02b outputs.",
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("[info] Ignoring environment arguments:")
        print(
            "       "
            + " ".join(str(x) for x in unknown)
        )

    if args.small_domain_km2 < 0:
        raise ValueError(
            "--small-domain-km2 must be >= 0"
        )

    return args


# =============================================================================
# 5. CONFIG / ROOT RESOLUTION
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
# 6. INPUT PATHS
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


def country_id_path(
    input_root: Path,
) -> Path:
    return (
        input_root
        / "MajorLULC"
        / "Country_ID_EA250m.tif"
    )


def ecoregion_id_path(
    input_root: Path,
) -> Path:
    return (
        input_root
        / "MajorLULC"
        / "Ecoregion_ID_EA250m.tif"
    )


def lulc_path(
    input_root: Path,
) -> Path:
    return (
        input_root
        / "MajorLULC"
        / "LULC_major_reporting_2022_EA250m.tif"
    )


def build_registry(
    input_root: Path,
    output_root: Path,
) -> dict:
    return {
        "metrics": {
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
        },
        "contexts": {
            "Country": country_id_path(
                input_root
            ),
            "Ecoregion": ecoregion_id_path(
                input_root
            ),
            "Africa_X_LULC": lulc_path(
                input_root
            ),
        },
    }


# =============================================================================
# 7. OPTIONAL LABEL LOOKUPS
# =============================================================================

def _normalise_column_name(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def _read_lookup_csv(
    candidate_paths: list[Path],
    valid_ids: list[int],
    generic_prefix: str,
) -> dict[int, str]:
    """
    Optional convenience only.

    If a lookup CSV is present and contains an obvious integer-ID column plus
    a readable label/name column, use it. Otherwise return generic labels.

    No analysis depends on the labels.
    """
    generic = {
        int(i): f"{generic_prefix} {int(i)}"
        for i in valid_ids
    }

    path = next(
        (
            p
            for p in candidate_paths
            if exists_and_nonempty(p)
        ),
        None,
    )

    if path is None:
        return generic

    try:
        df = pd.read_csv(
            path
        )
    except Exception as exc:
        print(
            f"[labels] Could not read optional lookup {path}: "
            f"{type(exc).__name__}: {exc}"
        )
        return generic

    normalised = {
        _normalise_column_name(c): c
        for c in df.columns
    }

    id_candidates = [
        "id",
        "context_id",
        "country_id",
        "ecoregion_id",
        "lulc_id",
        "class_code",
        "code",
        "value",
    ]

    label_candidates = [
        "label",
        "name",
        "country",
        "country_name",
        "ecoregion",
        "ecoregion_name",
        "lulc",
        "lulc_name",
        "class_label",
        "description",
    ]

    id_col = next(
        (
            normalised[c]
            for c in id_candidates
            if c in normalised
        ),
        None,
    )

    label_col = next(
        (
            normalised[c]
            for c in label_candidates
            if c in normalised
        ),
        None,
    )

    if (
        id_col is None
        or label_col is None
    ):
        return generic

    mapping = generic.copy()

    for _, row in df.iterrows():
        try:
            context_id = int(
                row[id_col]
            )
        except Exception:
            continue

        if context_id not in mapping:
            continue

        label = row[
            label_col
        ]

        if pd.isna(label):
            continue

        mapping[
            context_id
        ] = str(label)

    print(
        f"[labels] Loaded optional lookup: {path}"
    )

    return mapping


def build_context_labels(
    input_root: Path,
    output_root: Path,
) -> dict[str, dict[int, str]]:

    major = (
        input_root
        / "MajorLULC"
    )

    diagnostics = (
        output_root
        / "outputs"
        / "diagnostics"
    )

    labels = {}

    labels["Country"] = _read_lookup_csv(
        candidate_paths=[
            major / "Country_ID_lookup.csv",
            major / "country_id_lookup.csv",
            diagnostics / "Country_ID_lookup.csv",
            diagnostics / "country_id_lookup.csv",
            diagnostics / "00_country_id_lookup.csv",
        ],
        valid_ids=CONTEXT_DEFINITIONS[
            "Country"
        ]["valid_ids"],
        generic_prefix=CONTEXT_DEFINITIONS[
            "Country"
        ]["generic_label_prefix"],
    )

    labels["Ecoregion"] = _read_lookup_csv(
        candidate_paths=[
            major / "Ecoregion_ID_lookup.csv",
            major / "ecoregion_id_lookup.csv",
            diagnostics / "Ecoregion_ID_lookup.csv",
            diagnostics / "ecoregion_id_lookup.csv",
            diagnostics / "00_ecoregion_id_lookup.csv",
        ],
        valid_ids=CONTEXT_DEFINITIONS[
            "Ecoregion"
        ]["valid_ids"],
        generic_prefix=CONTEXT_DEFINITIONS[
            "Ecoregion"
        ]["generic_label_prefix"],
    )

    labels["Africa_X_LULC"] = _read_lookup_csv(
        candidate_paths=[
            major / "LULC_major_reporting_lookup.csv",
            major / "LULC_lookup.csv",
            major / "lulc_lookup.csv",
            diagnostics / "LULC_lookup.csv",
            diagnostics / "00_lulc_lookup.csv",
        ],
        valid_ids=CONTEXT_DEFINITIONS[
            "Africa_X_LULC"
        ]["valid_ids"],
        generic_prefix=CONTEXT_DEFINITIONS[
            "Africa_X_LULC"
        ]["generic_label_prefix"],
    )

    return labels


# =============================================================================
# 8. OUTPUT PATHS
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
            / "02b_contextual_area_evidence_long.csv"
        ),
        "class_sensitivity": (
            evidence_dir
            / "02b_contextual_class_sensitivity_summary.csv"
        ),
        "compositional_shift": (
            evidence_dir
            / "02b_contextual_compositional_shift.csv"
        ),
        "context_rankings": (
            evidence_dir
            / "02b_context_sensitivity_rankings.csv"
        ),
        "distribution_summary": (
            evidence_dir
            / "02b_cross_context_distribution_summary.csv"
        ),
        "evidence_database": (
            evidence_dir
            / "02b_Q01_context_evidence_database.csv"
        ),
        "partition_validation": (
            diagnostics_dir
            / "02b_context_partition_validation.csv"
        ),
        "domain_summary": (
            diagnostics_dir
            / "02b_context_domain_summary.csv"
        ),
        "metadata": (
            diagnostics_dir
            / "02b_contextual_area_run_metadata.json"
        ),
    }


def guard_existing_outputs(
    output_paths: Mapping[str, Path],
    force: bool,
) -> None:
    existing = [
        p
        for p in output_paths.values()
        if exists_and_nonempty(p)
    ]

    if existing and not force:
        raise FileExistsError(
            "Step-02b output(s) already exist.\n"
            "Rerun with --force to overwrite:\n"
            + "\n".join(str(p) for p in existing)
        )


# =============================================================================
# 9. ARRAY AGGREGATION HELPERS
# =============================================================================

def _initial_count_cube(
    max_context_id: int,
    max_class_code: int,
) -> dict[str, np.ndarray]:
    """
    One count matrix per observation window.

    Shape:
        (max_context_id + 1, max_class_code + 1)

    Index 0 is retained but not used as a valid context/class.
    """
    return {
        window: np.zeros(
            (
                max_context_id + 1,
                max_class_code + 1,
            ),
            dtype=np.int64,
        )
        for window in WINDOWS
    }


def _accumulate_context_class_counts(
    target: np.ndarray,
    context: np.ndarray,
    classes: np.ndarray,
    valid: np.ndarray,
    max_context_id: int,
    max_class_code: int,
) -> None:
    """
    Efficient exact counts via encoded np.bincount.
    """
    if not np.any(
        valid
    ):
        return

    ctx = context[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    cls = classes[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    base = (
        max_class_code + 1
    )

    encoded = (
        ctx * base
        + cls
    )

    minlength = (
        (max_context_id + 1)
        * base
    )

    counts = np.bincount(
        encoded,
        minlength=minlength,
    ).reshape(
        max_context_id + 1,
        base,
    )

    target += counts


def _accumulate_context_domain_counts(
    target: np.ndarray,
    context: np.ndarray,
    valid: np.ndarray,
    max_context_id: int,
) -> None:
    if not np.any(
        valid
    ):
        return

    ctx = context[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    target += np.bincount(
        ctx,
        minlength=max_context_id + 1,
    )


# =============================================================================
# 10. PROCESS ONE METRIC
# =============================================================================

def analyse_metric_contexts(
    metric: str,
    metric_registry: dict,
    context_paths: Mapping[str, Path],
    context_labels: Mapping[str, Mapping[int, str]],
    small_domain_km2: float,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    dict,
]:
    """
    Calculate exact context-specific class extent for one metric.
    """

    print("\n" + "=" * 100)
    print(
        f"CONTEXTUAL Q01 — {metric.upper()}"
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
        *context_paths.values(),
    ]

    require_files(
        required,
        label=f"{metric} contextual Q01 inputs",
    )

    # -------------------------------------------------------------------------
    # Alignment
    # -------------------------------------------------------------------------

    alignment_inputs = [
        *raster_paths.values(),
        *context_paths.values(),
    ]

    ref = validate_exact_alignment(
        domain_path,
        alignment_inputs,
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

    pixel_area_km2 = (
        pixel_area_ha / 100.0
    )

    print(
        f"[grid] PASS | "
        f"{width:,} x {height:,} | "
        f"{pixel_area_ha:.6f} ha/pixel"
    )

    class_codes = METRIC_CLASSES[
        metric
    ]

    max_class_code = max(
        class_codes
    )

    # -------------------------------------------------------------------------
    # Accumulators by context dimension
    # -------------------------------------------------------------------------

    domain_counts = {}

    count_cubes = {}

    for context_name, definition in CONTEXT_DEFINITIONS.items():

        max_context_id = max(
            definition[
                "valid_ids"
            ]
        )

        domain_counts[
            context_name
        ] = np.zeros(
            max_context_id + 1,
            dtype=np.int64,
        )

        count_cubes[
            context_name
        ] = _initial_count_cube(
            max_context_id=max_context_id,
            max_class_code=max_class_code,
        )

    # -------------------------------------------------------------------------
    # Blockwise read
    # -------------------------------------------------------------------------

    metric_domain_pixels = 0

    with ExitStack() as stack:

        src_domain = stack.enter_context(
            rasterio.open(
                domain_path
            )
        )

        metric_srcs = {
            window: stack.enter_context(
                rasterio.open(
                    raster_paths[
                        window
                    ]
                )
            )
            for window in WINDOWS
        }

        context_srcs = {
            name: stack.enter_context(
                rasterio.open(
                    path
                )
            )
            for name, path
            in context_paths.items()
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

            common_domain_arr = (
                src_domain.read(
                    1,
                    window=win,
                )
            )

            metric_domain = (
                common_domain_arr == 1
            )

            metric_domain_pixels += int(
                metric_domain.sum()
            )

            if not np.any(
                metric_domain
            ):
                continue

            # Read context arrays once per block.
            context_arrays = {
                name: src.read(
                    1,
                    window=win,
                )
                for name, src
                in context_srcs.items()
            }

            context_valid_masks = {}

            # Country.
            country = context_arrays[
                "Country"
            ]
            context_valid_masks[
                "Country"
            ] = (
                metric_domain
                & (country >= 1)
                & (country <= 49)
            )

            # Ecoregion.
            ecoregion = context_arrays[
                "Ecoregion"
            ]
            context_valid_masks[
                "Ecoregion"
            ] = (
                metric_domain
                & (ecoregion >= 1)
                & (ecoregion <= 118)
            )

            # Africa × LULC.
            lulc = context_arrays[
                "Africa_X_LULC"
            ]
            context_valid_masks[
                "Africa_X_LULC"
            ] = (
                metric_domain
                & (lulc >= 1)
                & (lulc <= 11)
            )

            # Context-domain denominators need counting only once per block,
            # because they are identical across Annual + seasons.
            for context_name, definition in CONTEXT_DEFINITIONS.items():

                max_context_id = max(
                    definition[
                        "valid_ids"
                    ]
                )

                _accumulate_context_domain_counts(
                    target=domain_counts[
                        context_name
                    ],
                    context=context_arrays[
                        context_name
                    ],
                    valid=context_valid_masks[
                        context_name
                    ],
                    max_context_id=max_context_id,
                )

            # Read each metric window, then aggregate it into all contexts.
            for window_name in WINDOWS:

                metric_arr = metric_srcs[
                    window_name
                ].read(
                    1,
                    window=win,
                )

                valid_metric_class = np.isin(
                    metric_arr,
                    np.asarray(
                        class_codes,
                        dtype=metric_arr.dtype,
                    ),
                )

                for context_name, definition in CONTEXT_DEFINITIONS.items():

                    max_context_id = max(
                        definition[
                            "valid_ids"
                        ]
                    )

                    valid = (
                        context_valid_masks[
                            context_name
                        ]
                        & valid_metric_class
                    )

                    _accumulate_context_class_counts(
                        target=count_cubes[
                            context_name
                        ][
                            window_name
                        ],
                        context=context_arrays[
                            context_name
                        ],
                        classes=metric_arr,
                        valid=valid,
                        max_context_id=max_context_id,
                        max_class_code=max_class_code,
                    )

            if (
                i % 100 == 0
                or i == n_windows
            ):
                print(
                    f"[{metric}] "
                    f"{i:,}/{n_windows:,} blocks | "
                    f"metric-domain="
                    f"{metric_domain_pixels:,} px | "
                    f"elapsed="
                    f"{fmt_seconds(time.perf_counter() - t0)}"
                )

    # =========================================================================
    # CONVERT COUNTS TO LONG TABLES
    # =========================================================================

    area_rows = []
    validation_rows = []
    domain_rows = []

    for context_name, definition in CONTEXT_DEFINITIONS.items():

        question_id = definition[
            "question_id"
        ]

        context_type = definition[
            "context_type"
        ]

        labels = context_labels[
            context_name
        ]

        valid_ids = definition[
            "valid_ids"
        ]

        for context_id in valid_ids:

            context_pixels = int(
                domain_counts[
                    context_name
                ][
                    context_id
                ]
            )

            # Context IDs present in the reference raster can still have
            # zero pixels after restriction to a metric-specific common domain.
            if context_pixels == 0:
                continue

            context_area_ha = (
                context_pixels
                * pixel_area_ha
            )

            context_area_km2 = (
                context_pixels
                * pixel_area_km2
            )

            small_flag = (
                context_area_km2
                < small_domain_km2
            )

            domain_rows.append(
                {
                    "metric": metric,
                    "question_id": question_id,
                    "analysis_level": definition[
                        "analysis_level"
                    ],
                    "context_type": context_type,
                    "context_id": int(
                        context_id
                    ),
                    "context_label": labels.get(
                        int(context_id),
                        f"{definition['generic_label_prefix']} {context_id}",
                    ),
                    "context_domain_pixels": context_pixels,
                    "context_domain_area_ha": context_area_ha,
                    "context_domain_area_km2": context_area_km2,
                    "metric_common_domain_pixels": int(
                        metric_domain_pixels
                    ),
                    "context_coverage_of_metric_domain_pct": (
                        context_pixels
                        / metric_domain_pixels
                        * 100.0
                        if metric_domain_pixels > 0
                        else np.nan
                    ),
                    "small_domain_threshold_km2": float(
                        small_domain_km2
                    ),
                    "small_domain_flag": bool(
                        small_flag
                    ),
                }
            )

            for window_name in WINDOWS:

                counts_for_context = {
                    int(code): int(
                        count_cubes[
                            context_name
                        ][
                            window_name
                        ][
                            context_id,
                            int(code),
                        ]
                    )
                    for code in class_codes
                }

                counted = int(
                    sum(
                        counts_for_context.values()
                    )
                )

                difference = (
                    counted
                    - context_pixels
                )

                passed = (
                    difference == 0
                )

                validation_rows.append(
                    {
                        "metric": metric,
                        "question_id": question_id,
                        "analysis_level": definition[
                            "analysis_level"
                        ],
                        "context_type": context_type,
                        "context_id": int(
                            context_id
                        ),
                        "context_label": labels.get(
                            int(context_id),
                            f"{definition['generic_label_prefix']} {context_id}",
                        ),
                        "window": window_name,
                        "context_domain_pixels": context_pixels,
                        "counted_class_pixels": counted,
                        "difference": difference,
                        "partition_pass": bool(
                            passed
                        ),
                    }
                )

                for code in class_codes:

                    pixels = counts_for_context[
                        int(code)
                    ]

                    pct = (
                        pixels
                        / context_pixels
                        * 100.0
                    )

                    area_ha = (
                        pixels
                        * pixel_area_ha
                    )

                    area_rows.append(
                        {
                            "parent_question_id": "Q01",
                            "question_id": question_id,
                            "question": definition[
                                "question"
                            ],
                            "metric": metric,
                            "analysis_level": definition[
                                "analysis_level"
                            ],
                            "context_type": context_type,
                            "context_id": int(
                                context_id
                            ),
                            "context_label": labels.get(
                                int(context_id),
                                f"{definition['generic_label_prefix']} {context_id}",
                            ),
                            "window": window_name,
                            "reference_window": REFERENCE_WINDOW,
                            "class_code": int(
                                code
                            ),
                            "class_label": CLASS_LABELS[
                                metric
                            ][
                                int(code)
                            ],
                            "pixels": int(
                                pixels
                            ),
                            "area_ha": float(
                                area_ha
                            ),
                            "area_km2": float(
                                area_ha
                                / 100.0
                            ),
                            "pct_of_context_domain": float(
                                pct
                            ),
                            "context_domain_pixels": int(
                                context_pixels
                            ),
                            "context_domain_area_ha": float(
                                context_area_ha
                            ),
                            "context_domain_area_km2": float(
                                context_area_km2
                            ),
                            "pixel_area_ha": float(
                                pixel_area_ha
                            ),
                            "small_domain_flag": bool(
                                small_flag
                            ),
                        }
                    )

    # Hard stop if any exact context partition fails.
    failed = [
        row
        for row in validation_rows
        if not row[
            "partition_pass"
        ]
    ]

    if failed:
        first = failed[
            0
        ]

        raise RuntimeError(
            "Context partition validation failed. "
            f"First failure: metric={first['metric']}, "
            f"analysis_level={first['analysis_level']}, "
            f"context_id={first['context_id']}, "
            f"window={first['window']}, "
            f"difference={first['difference']}"
        )

    metadata = {
        "metric": metric,
        "metric_common_domain_pixels": int(
            metric_domain_pixels
        ),
        "metric_common_domain_area_ha": float(
            metric_domain_pixels
            * pixel_area_ha
        ),
        "pixel_area_ha": float(
            pixel_area_ha
        ),
        "crs": str(
            ref[
                "crs"
            ]
        ),
        "width": width,
        "height": height,
    }

    return (
        area_rows,
        validation_rows,
        domain_rows,
        metadata,
    )


# =============================================================================
# 11. ANNUAL DIFFERENCES
# =============================================================================

def add_context_annual_differences(
    area_df: pd.DataFrame,
) -> pd.DataFrame:

    keys = [
        "metric",
        "analysis_level",
        "context_type",
        "context_id",
        "class_code",
    ]

    annual = (
        area_df[
            area_df[
                "window"
            ] == REFERENCE_WINDOW
        ][
            keys
            + [
                "pixels",
                "area_ha",
                "pct_of_context_domain",
            ]
        ]
        .rename(
            columns={
                "pixels":
                    "annual_pixels",
                "area_ha":
                    "annual_area_ha",
                "pct_of_context_domain":
                    "annual_pct_of_context_domain",
            }
        )
    )

    if annual.duplicated(
        keys
    ).any():
        raise RuntimeError(
            "Duplicate Annual context/class baseline rows detected."
        )

    out = area_df.merge(
        annual,
        on=keys,
        how="left",
        validate="many_to_one",
    )

    out[
        "difference_from_Annual_pixels"
    ] = (
        out[
            "pixels"
        ]
        - out[
            "annual_pixels"
        ]
    )

    out[
        "difference_from_Annual_ha"
    ] = (
        out[
            "area_ha"
        ]
        - out[
            "annual_area_ha"
        ]
    )

    out[
        "difference_from_Annual_percentage_points"
    ] = (
        out[
            "pct_of_context_domain"
        ]
        - out[
            "annual_pct_of_context_domain"
        ]
    )

    out[
        "absolute_difference_from_Annual_pp"
    ] = (
        out[
            "difference_from_Annual_percentage_points"
        ].abs()
    )

    out[
        "relative_change_from_Annual_pct"
    ] = np.where(
        out[
            "annual_pixels"
        ] > 0,
        (
            out[
                "pixels"
            ]
            - out[
                "annual_pixels"
            ]
        )
        / out[
            "annual_pixels"
        ]
        * 100.0,
        np.nan,
    )

    return out


# =============================================================================
# 12. CLASS-SPECIFIC SEASONAL SENSITIVITY
# =============================================================================

def build_class_sensitivity_summary(
    area_df: pd.DataFrame,
) -> pd.DataFrame:

    seasonal = area_df[
        area_df[
            "window"
        ].isin(
            SEASONAL_WINDOWS
        )
    ].copy()

    group_cols = [
        "question_id",
        "metric",
        "analysis_level",
        "context_type",
        "context_id",
        "context_label",
        "class_code",
        "class_label",
        "context_domain_pixels",
        "context_domain_area_km2",
        "small_domain_flag",
    ]

    summary = (
        seasonal
        .groupby(
            group_cols,
            dropna=False,
        )
        .agg(
            seasonal_min_pct=(
                "pct_of_context_domain",
                "min",
            ),
            seasonal_max_pct=(
                "pct_of_context_domain",
                "max",
            ),
            seasonal_mean_pct=(
                "pct_of_context_domain",
                "mean",
            ),
            seasonal_sd_pct=(
                "pct_of_context_domain",
                "std",
            ),
            seasonal_min_area_ha=(
                "area_ha",
                "min",
            ),
            seasonal_max_area_ha=(
                "area_ha",
                "max",
            ),
            seasonal_mean_area_ha=(
                "area_ha",
                "mean",
            ),
            seasonal_sd_area_ha=(
                "area_ha",
                "std",
            ),
            mean_absolute_deviation_from_Annual_pp=(
                "absolute_difference_from_Annual_pp",
                "mean",
            ),
            max_absolute_deviation_from_Annual_pp=(
                "absolute_difference_from_Annual_pp",
                "max",
            ),
        )
        .reset_index()
    )

    summary[
        "seasonal_range_pp"
    ] = (
        summary[
            "seasonal_max_pct"
        ]
        - summary[
            "seasonal_min_pct"
        ]
    )

    summary[
        "seasonal_area_range_ha"
    ] = (
        summary[
            "seasonal_max_area_ha"
        ]
        - summary[
            "seasonal_min_area_ha"
        ]
    )

    annual = (
        area_df[
            area_df[
                "window"
            ] == REFERENCE_WINDOW
        ][
            [
                "metric",
                "analysis_level",
                "context_type",
                "context_id",
                "class_code",
                "pct_of_context_domain",
                "area_ha",
                "pixels",
            ]
        ]
        .rename(
            columns={
                "pct_of_context_domain":
                    "annual_pct",
                "area_ha":
                    "annual_area_ha",
                "pixels":
                    "annual_pixels",
            }
        )
    )

    summary = summary.merge(
        annual,
        on=[
            "metric",
            "analysis_level",
            "context_type",
            "context_id",
            "class_code",
        ],
        how="left",
        validate="one_to_one",
    )

    # Which season produces the maximum absolute deviation for each class?
    idx = (
        seasonal
        .groupby(
            [
                "metric",
                "analysis_level",
                "context_type",
                "context_id",
                "class_code",
            ]
        )[
            "absolute_difference_from_Annual_pp"
        ]
        .idxmax()
    )

    max_rows = seasonal.loc[
        idx,
        [
            "metric",
            "analysis_level",
            "context_type",
            "context_id",
            "class_code",
            "window",
            "difference_from_Annual_percentage_points",
            "absolute_difference_from_Annual_pp",
        ],
    ].rename(
        columns={
            "window":
                "season_of_max_absolute_deviation",
            "difference_from_Annual_percentage_points":
                "signed_deviation_at_max_pp",
            "absolute_difference_from_Annual_pp":
                "max_absolute_deviation_check_pp",
        }
    )

    summary = summary.merge(
        max_rows,
        on=[
            "metric",
            "analysis_level",
            "context_type",
            "context_id",
            "class_code",
        ],
        how="left",
        validate="one_to_one",
    )

    return summary


# =============================================================================
# 13. WHOLE-METRIC COMPOSITIONAL SHIFT
# =============================================================================

def build_compositional_shift(
    area_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per:
        metric × contextual unit × seasonal window

    shift = 0.5 * sum absolute class percentage-point differences.
    """

    seasonal = area_df[
        area_df[
            "window"
        ].isin(
            SEASONAL_WINDOWS
        )
    ].copy()

    group_cols = [
        "question_id",
        "metric",
        "analysis_level",
        "context_type",
        "context_id",
        "context_label",
        "window",
        "context_domain_pixels",
        "context_domain_area_km2",
        "small_domain_flag",
    ]

    rows = []

    for keys, group in seasonal.groupby(
        group_cols,
        dropna=False,
        sort=False,
    ):

        if not isinstance(
            keys,
            tuple,
        ):
            keys = (
                keys,
            )

        row = dict(
            zip(
                group_cols,
                keys,
            )
        )

        abs_diffs = group[
            "absolute_difference_from_Annual_pp"
        ].to_numpy(
            dtype=float
        )

        signed_diffs = group[
            "difference_from_Annual_percentage_points"
        ].to_numpy(
            dtype=float
        )

        max_index = int(
            np.nanargmax(
                abs_diffs
            )
        )

        max_row = group.iloc[
            max_index
        ]

        # Distributional composition shift.
        composition_shift = (
            0.5
            * float(
                np.nansum(
                    abs_diffs
                )
            )
        )

        # Signed class differences should sum to ~0 because each class
        # distribution partitions the same context domain.
        signed_balance = float(
            np.nansum(
                signed_diffs
            )
        )

        row.update(
            {
                "reference_window":
                    REFERENCE_WINDOW,

                "compositional_shift_pct":
                    composition_shift,

                "sum_absolute_class_deviation_pp":
                    float(
                        np.nansum(
                            abs_diffs
                        )
                    ),

                "max_absolute_class_deviation_pp":
                    float(
                        np.nanmax(
                            abs_diffs
                        )
                    ),

                "class_code_of_max_deviation":
                    int(
                        max_row[
                            "class_code"
                        ]
                    ),

                "class_label_of_max_deviation":
                    max_row[
                        "class_label"
                    ],

                "signed_max_class_deviation_pp":
                    float(
                        max_row[
                            "difference_from_Annual_percentage_points"
                        ]
                    ),

                "class_balance_check_pp":
                    signed_balance,

                "class_balance_pass":
                    bool(
                        abs(
                            signed_balance
                        )
                        < 1e-8
                    ),
            }
        )

        rows.append(
            row
        )

    out = pd.DataFrame(
        rows
    )

    if not out.empty and not out[
        "class_balance_pass"
    ].all():
        bad = out[
            ~out[
                "class_balance_pass"
            ]
        ]

        first = bad.iloc[
            0
        ]

        raise RuntimeError(
            "Compositional balance check failed. "
            f"First failure: metric={first['metric']}, "
            f"analysis_level={first['analysis_level']}, "
            f"context_id={first['context_id']}, "
            f"window={first['window']}, "
            f"balance={first['class_balance_check_pp']}"
        )

    return out


# =============================================================================
# 14. CONTEXT SENSITIVITY RANKINGS
# =============================================================================

def build_context_rankings(
    shift_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per metric × contextual unit summarising the four seasonal shifts.
    """

    group_cols = [
        "question_id",
        "metric",
        "analysis_level",
        "context_type",
        "context_id",
        "context_label",
        "context_domain_pixels",
        "context_domain_area_km2",
        "small_domain_flag",
    ]

    rows = []

    for keys, group in shift_df.groupby(
        group_cols,
        dropna=False,
        sort=False,
    ):

        if not isinstance(
            keys,
            tuple,
        ):
            keys = (
                keys,
            )

        row = dict(
            zip(
                group_cols,
                keys,
            )
        )

        max_idx = group[
            "compositional_shift_pct"
        ].idxmax()

        max_row = shift_df.loc[
            max_idx
        ]

        row.update(
            {
                "mean_compositional_shift_pct":
                    float(
                        group[
                            "compositional_shift_pct"
                        ].mean()
                    ),

                "median_compositional_shift_pct":
                    float(
                        group[
                            "compositional_shift_pct"
                        ].median()
                    ),

                "sd_compositional_shift_pct":
                    float(
                        group[
                            "compositional_shift_pct"
                        ].std()
                    ),

                "max_compositional_shift_pct":
                    float(
                        max_row[
                            "compositional_shift_pct"
                        ]
                    ),

                "season_of_max_compositional_shift":
                    max_row[
                        "window"
                    ],

                "max_single_class_deviation_pp_across_seasons":
                    float(
                        group[
                            "max_absolute_class_deviation_pp"
                        ].max()
                    ),

                "seasons_shift_ge_2pct":
                    int(
                        (
                            group[
                                "compositional_shift_pct"
                            ]
                            >= 2.0
                        ).sum()
                    ),

                "seasons_shift_ge_5pct":
                    int(
                        (
                            group[
                                "compositional_shift_pct"
                            ]
                            >= 5.0
                        ).sum()
                    ),

                "seasons_shift_ge_10pct":
                    int(
                        (
                            group[
                                "compositional_shift_pct"
                            ]
                            >= 10.0
                        ).sum()
                    ),
            }
        )

        rows.append(
            row
        )

    out = pd.DataFrame(
        rows
    )

    if out.empty:
        return out

    out[
        "rank_within_metric_and_level"
    ] = (
        out
        .groupby(
            [
                "metric",
                "analysis_level",
            ]
        )[
            "max_compositional_shift_pct"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(
            int
        )
    )

    return (
        out
        .sort_values(
            [
                "metric",
                "analysis_level",
                "rank_within_metric_and_level",
                "context_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# =============================================================================
# 15. CROSS-CONTEXT DISTRIBUTION SUMMARY
# =============================================================================

def build_distribution_summary(
    shift_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarise how contextual sensitivity is distributed across countries,
    ecoregions and LULC classes.

    This is the key table for Q01s:
        Does the continental result hide stronger contextual sensitivity?
    """

    rows = []

    for (
        question_id,
        metric,
        analysis_level,
        context_type,
        window_name,
    ), group in shift_df.groupby(
        [
            "question_id",
            "metric",
            "analysis_level",
            "context_type",
            "window",
        ],
        dropna=False,
        sort=False,
    ):

        values = group[
            "compositional_shift_pct"
        ].to_numpy(
            dtype=float
        )

        # Main distribution includes all contexts. We also report the
        # non-small subset so interpretation can be sensitivity checked.
        non_small = group[
            ~group[
                "small_domain_flag"
            ]
        ][
            "compositional_shift_pct"
        ].to_numpy(
            dtype=float
        )

        def q(
            arr,
            p,
        ):
            if arr.size == 0:
                return np.nan
            return float(
                np.nanpercentile(
                    arr,
                    p,
                )
            )

        rows.append(
            {
                "parent_question_id":
                    "Q01",

                "synthesis_question_id":
                    "Q01s",

                "source_question_id":
                    question_id,

                "metric":
                    metric,

                "analysis_level":
                    analysis_level,

                "context_type":
                    context_type,

                "window":
                    window_name,

                "n_contexts":
                    int(
                        len(
                            group
                        )
                    ),

                "n_small_contexts":
                    int(
                        group[
                            "small_domain_flag"
                        ].sum()
                    ),

                "median_shift_pct":
                    float(
                        np.nanmedian(
                            values
                        )
                    ),

                "mean_shift_pct":
                    float(
                        np.nanmean(
                            values
                        )
                    ),

                "p25_shift_pct":
                    q(
                        values,
                        25,
                    ),

                "p75_shift_pct":
                    q(
                        values,
                        75,
                    ),

                "p90_shift_pct":
                    q(
                        values,
                        90,
                    ),

                "max_shift_pct":
                    float(
                        np.nanmax(
                            values
                        )
                    ),

                "contexts_shift_ge_2pct":
                    int(
                        np.count_nonzero(
                            values >= 2.0
                        )
                    ),

                "contexts_shift_ge_5pct":
                    int(
                        np.count_nonzero(
                            values >= 5.0
                        )
                    ),

                "contexts_shift_ge_10pct":
                    int(
                        np.count_nonzero(
                            values >= 10.0
                        )
                    ),

                "pct_contexts_shift_ge_5pct":
                    float(
                        np.count_nonzero(
                            values >= 5.0
                        )
                        / values.size
                        * 100.0
                    )
                    if values.size
                    else np.nan,

                "non_small_n":
                    int(
                        non_small.size
                    ),

                "non_small_median_shift_pct":
                    float(
                        np.nanmedian(
                            non_small
                        )
                    )
                    if non_small.size
                    else np.nan,

                "non_small_p90_shift_pct":
                    q(
                        non_small,
                        90,
                    ),

                "non_small_max_shift_pct":
                    float(
                        np.nanmax(
                            non_small
                        )
                    )
                    if non_small.size
                    else np.nan,
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 16. ATOMIC EVIDENCE DATABASE
# =============================================================================

def build_evidence_database(
    area_df: pd.DataFrame,
    shift_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build an atomic long-form evidence table for later Q01-Q13 synthesis.
    """

    rows = []

    # -------------------------------------------------------------------------
    # Class-level extent evidence.
    # -------------------------------------------------------------------------

    stats = [
        (
            "pixels",
            "pixels",
        ),
        (
            "area_ha",
            "ha",
        ),
        (
            "pct_of_context_domain",
            "percent",
        ),
        (
            "difference_from_Annual_ha",
            "ha",
        ),
        (
            "difference_from_Annual_percentage_points",
            "percentage_points",
        ),
        (
            "relative_change_from_Annual_pct",
            "percent",
        ),
    ]

    for _, row in area_df.iterrows():

        for statistic, unit in stats:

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
                        "Q01",

                    "question_id":
                        row[
                            "question_id"
                        ],

                    "metric":
                        row[
                            "metric"
                        ],

                    "analysis_level":
                        row[
                            "analysis_level"
                        ],

                    "context_type":
                        row[
                            "context_type"
                        ],

                    "context_id":
                        row[
                            "context_id"
                        ],

                    "context_label":
                        row[
                            "context_label"
                        ],

                    "window":
                        row[
                            "window"
                        ],

                    "reference_window":
                        REFERENCE_WINDOW,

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
                        (
                            "metric-specific contextual common domain"
                        ),

                    "n_pixels":
                        row[
                            "context_domain_pixels"
                        ],

                    "context_domain_area_km2":
                        row[
                            "context_domain_area_km2"
                        ],

                    "small_domain_flag":
                        row[
                            "small_domain_flag"
                        ],

                    "source_table":
                        "02b_contextual_area_evidence_long.csv",
                }
            )

    # -------------------------------------------------------------------------
    # Whole-metric composition evidence.
    # -------------------------------------------------------------------------

    for _, row in shift_df.iterrows():

        rows.append(
            {
                "parent_question_id":
                    "Q01",

                "question_id":
                    row[
                        "question_id"
                    ],

                "metric":
                    row[
                        "metric"
                    ],

                "analysis_level":
                    row[
                        "analysis_level"
                    ],

                "context_type":
                    row[
                        "context_type"
                    ],

                "context_id":
                    row[
                        "context_id"
                    ],

                "context_label":
                    row[
                        "context_label"
                    ],

                "window":
                    row[
                        "window"
                    ],

                "reference_window":
                    REFERENCE_WINDOW,

                "class_code":
                    np.nan,

                "class_label":
                    "All classes",

                "statistic":
                    "compositional_shift_pct",

                "value":
                    row[
                        "compositional_shift_pct"
                    ],

                "unit":
                    "percent",

                "denominator":
                    "metric-specific contextual common domain",

                "n_pixels":
                    row[
                        "context_domain_pixels"
                    ],

                "context_domain_area_km2":
                    row[
                        "context_domain_area_km2"
                    ],

                "small_domain_flag":
                    row[
                        "small_domain_flag"
                    ],

                "source_table":
                    "02b_contextual_compositional_shift.csv",
            }
        )

    # -------------------------------------------------------------------------
    # Cross-context synthesis evidence.
    # -------------------------------------------------------------------------

    synthesis_stats = [
        "median_shift_pct",
        "p90_shift_pct",
        "max_shift_pct",
        "pct_contexts_shift_ge_5pct",
    ]

    for _, row in distribution_df.iterrows():

        for statistic in synthesis_stats:

            rows.append(
                {
                    "parent_question_id":
                        "Q01",

                    "question_id":
                        "Q01s",

                    "metric":
                        row[
                            "metric"
                        ],

                    "analysis_level":
                        row[
                            "analysis_level"
                        ],

                    "context_type":
                        row[
                            "context_type"
                        ],

                    "context_id":
                        np.nan,

                    "context_label":
                        "Across contexts",

                    "window":
                        row[
                            "window"
                        ],

                    "reference_window":
                        REFERENCE_WINDOW,

                    "class_code":
                        np.nan,

                    "class_label":
                        "All classes",

                    "statistic":
                        statistic,

                    "value":
                        row[
                            statistic
                        ],

                    "unit":
                        "percent",

                    "denominator":
                        "context units",

                    "n_pixels":
                        np.nan,

                    "context_domain_area_km2":
                        np.nan,

                    "small_domain_flag":
                        np.nan,

                    "source_table":
                        "02b_cross_context_distribution_summary.csv",
                }
            )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 17. MAIN ANALYSIS
# =============================================================================

def run_contextual_area_evidence(
    input_root: Path,
    output_root: Path,
    small_domain_km2: float,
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

    context_labels = build_context_labels(
        input_root,
        output_root,
    )

    all_area_rows = []
    all_validation_rows = []
    all_domain_rows = []
    metric_metadata = {}

    t0 = time.perf_counter()

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        (
            area_rows,
            validation_rows,
            domain_rows,
            metadata,
        ) = analyse_metric_contexts(
            metric=metric,
            metric_registry=registry[
                "metrics"
            ][
                metric
            ],
            context_paths=registry[
                "contexts"
            ],
            context_labels=context_labels,
            small_domain_km2=small_domain_km2,
        )

        all_area_rows.extend(
            area_rows
        )

        all_validation_rows.extend(
            validation_rows
        )

        all_domain_rows.extend(
            domain_rows
        )

        metric_metadata[
            metric
        ] = metadata

    # =========================================================================
    # AREA TABLE
    # =========================================================================

    area_df = pd.DataFrame(
        all_area_rows
    )

    area_df = add_context_annual_differences(
        area_df
    )

    area_df = (
        area_df
        .sort_values(
            [
                "metric",
                "analysis_level",
                "context_id",
                "class_code",
                "window",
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
    # CLASS-SPECIFIC SENSITIVITY
    # =========================================================================

    class_summary_df = (
        build_class_sensitivity_summary(
            area_df
        )
    )

    class_summary_df = (
        class_summary_df
        .sort_values(
            [
                "metric",
                "analysis_level",
                "context_id",
                "class_code",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        class_summary_df,
        output_paths[
            "class_sensitivity"
        ],
    )

    # =========================================================================
    # WHOLE-METRIC COMPOSITIONAL SHIFT
    # =========================================================================

    shift_df = (
        build_compositional_shift(
            area_df
        )
    )

    shift_df = (
        shift_df
        .sort_values(
            [
                "metric",
                "analysis_level",
                "context_id",
                "window",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        shift_df,
        output_paths[
            "compositional_shift"
        ],
    )

    # =========================================================================
    # CONTEXT RANKINGS
    # =========================================================================

    rankings_df = (
        build_context_rankings(
            shift_df
        )
    )

    save_csv(
        rankings_df,
        output_paths[
            "context_rankings"
        ],
    )

    # =========================================================================
    # CROSS-CONTEXT DISTRIBUTION SUMMARY
    # =========================================================================

    distribution_df = (
        build_distribution_summary(
            shift_df
        )
    )

    distribution_df = (
        distribution_df
        .sort_values(
            [
                "metric",
                "analysis_level",
                "window",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        distribution_df,
        output_paths[
            "distribution_summary"
        ],
    )

    # =========================================================================
    # ATOMIC EVIDENCE DATABASE
    # =========================================================================

    evidence_df = (
        build_evidence_database(
            area_df=area_df,
            shift_df=shift_df,
            distribution_df=distribution_df,
        )
    )

    save_csv(
        evidence_df,
        output_paths[
            "evidence_database"
        ],
    )

    # =========================================================================
    # DIAGNOSTICS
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

    domain_df = pd.DataFrame(
        all_domain_rows
    )

    domain_df = (
        domain_df
        .sort_values(
            [
                "metric",
                "analysis_level",
                "context_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_csv(
        domain_df,
        output_paths[
            "domain_summary"
        ],
    )

    # =========================================================================
    # METADATA
    # =========================================================================

    metadata = {
        "script":
            "02b_contextual_area_evidence.py",

        "timestamp":
            now(),

        "parent_question_id":
            "Q01",

        "questions": {
            "Q01a": (
                "Africa-wide extent sensitivity "
                "(already calculated in 02_area_evidence.py)."
            ),
            "Q01b": CONTEXT_DEFINITIONS[
                "Country"
            ][
                "question"
            ],
            "Q01c": CONTEXT_DEFINITIONS[
                "Ecoregion"
            ][
                "question"
            ],
            "Q01d": CONTEXT_DEFINITIONS[
                "Africa_X_LULC"
            ][
                "question"
            ],
            "Q01s": (
                "Does the continental result understate heterogeneity "
                "that becomes visible at country, ecoregion or LULC scales?"
            ),
        },

        "extent_only_warning": (
            "This script analyses class extent/composition only. "
            "It does not test whether the same pixels are classified."
        ),

        "compositional_shift_definition": (
            "0.5 * sum across classes of the absolute percentage-point "
            "difference between a seasonal class distribution and Annual."
        ),

        "input_root":
            str(
                input_root
            ),

        "output_root":
            str(
                output_root
            ),

        "windows":
            WINDOWS,

        "reference_window":
            REFERENCE_WINDOW,

        "small_domain_threshold_km2":
            float(
                small_domain_km2
            ),

        "small_domain_policy": (
            "Flag only; no contextual unit is excluded."
        ),

        "metric_metadata":
            metric_metadata,

        "context_paths": {
            key: str(
                value
            )
            for key, value
            in registry[
                "contexts"
            ].items()
        },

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
    print("CONTEXTUAL Q01 — SUMMARY")
    print("=" * 100)

    print(
        f"Contextual area rows       : "
        f"{len(area_df):,}"
    )

    print(
        f"Class sensitivity rows     : "
        f"{len(class_summary_df):,}"
    )

    print(
        f"Compositional-shift rows   : "
        f"{len(shift_df):,}"
    )

    print(
        f"Context ranking rows       : "
        f"{len(rankings_df):,}"
    )

    print(
        f"Cross-context summary rows : "
        f"{len(distribution_df):,}"
    )

    print(
        f"Atomic evidence rows       : "
        f"{len(evidence_df):,}"
    )

    print("\nLargest contextual compositional shifts:")

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        for analysis_level in [
            "Country",
            "Ecoregion",
            "Africa_X_LULC",
        ]:

            subset = shift_df[
                (
                    shift_df[
                        "metric"
                    ] == metric
                )
                & (
                    shift_df[
                        "analysis_level"
                    ] == analysis_level
                )
            ]

            if subset.empty:
                continue

            top = subset.sort_values(
                "compositional_shift_pct",
                ascending=False,
            ).iloc[
                0
            ]

            print(
                f"  {metric:<11} | "
                f"{analysis_level:<14} | "
                f"{top['context_label']} | "
                f"{top['window']} | "
                f"shift="
                f"{top['compositional_shift_pct']:.3f}%"
                + (
                    " | SMALL-DOMAIN FLAG"
                    if bool(
                        top[
                            "small_domain_flag"
                        ]
                    )
                    else ""
                )
            )

    print("\nOutputs:")

    for key, path in output_paths.items():
        print(
            f"  {key:<24}: {path}"
        )

    return {
        "area": area_df,
        "class_sensitivity": class_summary_df,
        "compositional_shift": shift_df,
        "rankings": rankings_df,
        "distribution_summary": distribution_df,
        "evidence": evidence_df,
        "validation": validation_df,
        "domains": domain_df,
    }


# =============================================================================
# 18. MAIN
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
    print("SEASONAL ROBUSTNESS — STEP 02b: CONTEXTUAL AREA EVIDENCE")
    print("=" * 100)

    print(
        f"Start              : {now()}"
    )

    print(
        f"Parent question    : Q01"
    )

    print(
        f"Primary extensions : Q01b Country | "
        f"Q01c Ecoregion | Q01d Africa × LULC"
    )

    print(
        f"Config             : {config_path}"
    )

    print(
        f"Input root         : {input_root}"
    )

    print(
        f"Output root        : {output_root}"
    )

    print(
        f"Small-domain flag  : < "
        f"{args.small_domain_km2:.3f} km²"
    )

    print(
        f"Force              : {args.force}"
    )

    run_contextual_area_evidence(
        input_root=input_root,
        output_root=output_root,
        small_domain_km2=args.small_domain_km2,
        force=args.force,
    )

    print("\nSTATUS: PASS")
    print(
        "Q01 contextual extent/composition evidence was calculated "
        "successfully for Country, Ecoregion and Africa × LULC."
    )


if __name__ == "__main__":
    main()

# %%
