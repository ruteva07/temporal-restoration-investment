#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03b_contextual_spatial_allocation.py
====================================

Seasonal robustness analysis — contextual extension of Q02 spatial allocation.

PURPOSE
-------
Q01 asked whether the AMOUNT / CLASS COMPOSITION changes when the observation
window changes.

Q02a-c then established, at Africa-wide scale, whether the SAME PLACES retain
their classifications.

This script asks whether that spatial instability is itself context-dependent.

PRIMARY QUESTIONS
-----------------
Q02d — Country
    Does Annual–season spatial disagreement vary among countries, and do
    apparently stable national class extents conceal substantial spatial
    reallocation?

Q02e — Ecoregion
    Does Annual–season spatial disagreement vary among ecoregions, indicating
    ecological-context dependence in observation-window robustness?

Q02f — Africa × LULC
    Does spatial stability differ among major LULC classes, indicating that
    some land systems are more observation-window sensitive than others?

Q02g — Trend mechanism
    Across countries, ecoregions and LULC classes, is seasonal Trend
    instability dominated by:
        (a) weakening of Annual strict directional classifications to neutral,
    or
        (b) direct reversal between degradation and improvement?

Q02s — Cross-context synthesis
    Does the Africa-wide result hide contextual differences in:
        - spatial disagreement,
        - excess spatial reallocation beyond net extent change,
        - hidden reallocation share,
        - class-specific retention,
        - transition pathways?

CORE QUANTITIES
---------------
For every:
    metric × context type × context unit × season

the script calculates:

    agreement_pct
    disagreement_pct
    Cohen's kappa

    compositional_shift_pct
        = 0.5 * sum_c |p_season,c - p_annual,c|

    excess_spatial_reallocation_pct
        = disagreement_pct - compositional_shift_pct

    hidden_reallocation_share_pct
        = excess_spatial_reallocation_pct / disagreement_pct * 100

The compositional shift is the minimum class reassignment implied by changing
class totals. The excess term measures spatial reassignment concealed by
compensating losses and gains.

CLASS-SPECIFIC QUANTITIES
-------------------------
For every class:
    Annual footprint
    Seasonal footprint
    net extent change
    retained same-class pixels
    lost pixels
    gained pixels
    Annual retention %
    Seasonal overlap %
    Jaccard
    Dice
    gross class turnover

Also:

    class_compensation_ratio
        = 1 - |net_change| / (lost + gained)

when lost + gained > 0.

Interpretation:
    0 -> turnover is entirely one-directional.
    1 -> losses and gains nearly perfectly compensate, so class extent can
         appear stable despite spatial replacement.

TREND-SPECIFIC MECHANISM
------------------------
Trend classes:
    1 = Strict confirmed degradation
    2 = Neutral / no strict confirmed directional Trend
    3 = Strict confirmed improvement

For every context × season the script separately reports:

    degradation -> neutral
    improvement -> neutral
    degradation -> improvement
    improvement -> degradation

It then compares:

    directional weakening pixels
        = degradation->neutral + improvement->neutral

    direct reversal pixels
        = degradation->improvement + improvement->degradation

No arbitrary ecological threshold is used for the mechanism label:
    directional_weakening_dominant
    direction_reversal_dominant
    equal
    no_directional_transition

ANALYSIS-DOMAIN RULE
--------------------
Each metric uses its OWN Step-01 common domain:

    State
      -> 01_common_domain_state_EA250m.tif

    Trend
      -> 01_common_domain_trend_EA250m.tif

    Performance
      -> 01_common_domain_performance_EA250m.tif

That domain is then intersected separately with:

    Country ID   : 1..49
    Ecoregion ID : 1..118
    LULC          : 1..11

For a given metric × contextual unit, the denominator is identical for Annual
and all four seasonal windows.

SMALL-DOMAIN POLICY
-------------------
Contextual units smaller than 100 km² are FLAGGED, not removed.

All outputs retain them for reproducibility. Cross-context summaries also
report statistics after excluding flagged units.

DIAGNOSTIC THRESHOLDS
---------------------
The cross-context summary includes transparent descriptive thresholds:

    disagreement >= 20%
    disagreement >= 30%
    hidden reallocation share >= 75%

and an operational "stable-hectares / unstable-places" diagnostic:

    compositional shift <= 5%
    AND
    spatial disagreement >= 20%

These thresholds are descriptive aids only; they are not inferential tests.

INDEPENDENT EXECUTION
---------------------
This script does NOT depend on the Step-02/02b/03 CSV outputs.

It reads the validated source rasters and Step-01 common-domain rasters
directly and reconstructs all contextual confusion matrices exactly.

OUTPUTS
-------
Evidence:
    03b_contextual_spatial_allocation_summary.csv
    03b_contextual_spatial_class_overlap.csv
    03b_contextual_spatial_transition_matrix_long.csv
    03b_context_spatial_sensitivity_rankings.csv
    03b_cross_context_spatial_distribution_summary.csv
    03b_trend_directional_transition_summary.csv
    03b_Q02_context_evidence_database.csv

Diagnostics:
    03b_context_spatial_partition_validation.csv
    03b_context_spatial_domain_summary.csv
    03b_contextual_spatial_run_metadata.json

IMPORTANT
---------
* Source rasters are READ ONLY.
* No resampling.
* Exact alignment required.
* Unexpected class values inside the Step-01 common domain cause a hard fail.
* Every contextual confusion matrix must exactly partition its denominator.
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
# 0. DEFAULTS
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

BLOCK_SIZE = 512

SMALL_DOMAIN_AREA_KM2 = 100.0

# Descriptive diagnostic thresholds only.
DISAGREEMENT_THRESHOLD_1 = 20.0
DISAGREEMENT_THRESHOLD_2 = 30.0
HIDDEN_SHARE_THRESHOLD = 75.0
LOW_COMPOSITION_SHIFT_THRESHOLD = 5.0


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
        "      03b_contextual_spatial_allocation.py\n"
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

# Keep conservative generic State / Performance labels until their authoritative
# production lookup is inserted. Numerical analysis is unaffected.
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
# 3. CONTEXT DEFINITIONS + FALLBACK LABELS
# =============================================================================

CONTEXT_DEFINITIONS = {
    "Country": {
        "question_id": "Q02d",
        "analysis_level": "Country",
        "context_type": "country",
        "valid_ids": list(range(1, 50)),
        "generic_label_prefix": "Country ID",
        "question": (
            "Does Annual-season spatial disagreement vary among countries, "
            "and do apparently stable national class extents conceal "
            "substantial spatial reallocation?"
        ),
    },
    "Ecoregion": {
        "question_id": "Q02e",
        "analysis_level": "Ecoregion",
        "context_type": "ecoregion",
        "valid_ids": list(range(1, 119)),
        "generic_label_prefix": "Ecoregion ID",
        "question": (
            "Does Annual-season spatial disagreement vary among ecoregions, "
            "indicating ecological-context dependence in observation-window "
            "robustness?"
        ),
    },
    "Africa_X_LULC": {
        "question_id": "Q02f",
        "analysis_level": "Africa_X_LULC",
        "context_type": "lulc",
        "valid_ids": list(range(1, 12)),
        "generic_label_prefix": "LULC class",
        "question": (
            "Does spatial stability differ among major LULC classes across "
            "Africa, indicating land-system dependence in observation-window "
            "robustness?"
        ),
    },
}

# Built from the lookup tables supplied for this analysis.
COUNTRY_FALLBACK_LABELS = {1: 'BDI', 2: 'BEN', 3: 'BFA', 4: 'BWA', 5: 'CAF', 6: 'CIV', 7: 'CMR', 8: 'COD', 9: 'COG', 10: 'DJI', 11: 'DZA', 12: 'EGY', 13: 'ERI', 14: 'ETH', 15: 'GAB', 16: 'GHA', 17: 'GIN', 18: 'GMB', 19: 'GNB', 20: 'GNQ', 21: 'KEN', 22: 'LBR', 23: 'LBY', 24: 'LSO', 25: 'MAR', 26: 'MDG', 27: 'MLI', 28: 'MRT', 29: 'MWI', 30: 'NAM', 31: 'NER', 32: 'NGA', 33: 'RWA', 34: 'SDN', 35: 'SEN', 36: 'SLE', 37: 'SOM', 38: 'SSD', 39: 'SWZ', 40: 'TCD', 41: 'TGO', 42: 'TUN', 43: 'TZA', 44: 'UGA', 45: 'ZAF', 46: 'ZMB', 47: 'ZWE', 48: 'AGO', 49: 'MOZ'}

ECOREGION_FALLBACK_LABELS = {1: 'Albany thickets', 2: 'Albertine Rift montane forests', 3: 'Angolan montane forest-grassland', 4: 'Angolan mopane woodlands', 5: 'Angolan scarp savanna and woodlands', 6: 'Angolan wet miombo woodlands', 7: 'Saharan Atlantic coastal desert', 8: 'Congolian coastal forests', 9: 'Cameroon Highlands forests', 10: 'Central African mangroves', 11: 'Central bushveld', 12: 'Central Congolian lowland forests', 13: 'Central Zambezian wet miombo woodlands', 14: 'Cross-Niger transition forests', 15: 'Cross-Sanaga-Bioko coastal forests', 16: 'Djibouti xeric shrublands', 17: 'Drakensberg Escarpment savanna and thicket', 18: 'Drakensberg grasslands', 19: 'East African halophytics', 20: 'East African mangroves', 21: 'East Sahara Desert', 22: 'East Saharan montane xeric woodlands', 23: 'East Sudanian savanna', 24: 'Eastern Congolian swamp forests', 25: 'Eastern Guinean forests', 26: 'Eritrean coastal desert', 27: 'Ethiopian montane forests', 28: 'Ethiopian montane grasslands and woodlands', 29: 'Ethiopian montane moorlands', 30: 'Etosha Pan halophytics', 31: 'Fynbos shrubland', 32: 'Gariep Karoo', 33: 'Guinean forest-savanna', 34: 'Guinean mangroves', 35: 'Guinean montane forests', 36: 'Highveld grasslands', 37: 'Hobyo grasslands and shrublands', 38: 'Horn of Africa xeric bushlands', 39: 'Inner Niger Delta flooded savanna', 40: 'Itigi-Sumbu thicket', 41: 'Jos Plateau forest-grassland', 42: 'Kalahari Acacia woodlands', 43: 'Kalahari xeric savanna', 44: 'Kaokoveld desert', 45: 'Knysna-Amatole montane forests', 46: 'Kwazulu Natal-Cape coastal forests', 47: 'Lake Chad flooded savanna', 48: 'Limpopo lowveld', 49: 'Madagascar dry deciduous forests', 50: 'Madagascar ericoid thickets', 51: 'Madagascar humid forests', 52: 'Madagascar mangroves', 53: 'Madagascar spiny thickets', 54: 'Madagascar subhumid forests', 55: 'Madagascar succulent woodlands', 56: 'Makgadikgadi halophytics', 57: 'Mandara Plateau woodlands', 58: 'Maputaland coastal forests and woodlands', 59: 'Masai xeric grasslands and shrublands', 60: 'Mediterranean Acacia-Argania dry woodlands and succulent thickets', 61: 'Mediterranean conifer and mixed forests', 62: 'Mediterranean dry woodlands and steppe', 63: 'Mediterranean High Atlas juniper steppe', 64: 'Mediterranean woodlands and forests', 66: 'Mount Cameroon and Bioko montane forests', 67: 'Mulanje Montane forest-grassland', 68: 'Nama Karoo shrublands', 69: 'Namaqualand-Richtersveld steppe', 70: 'Namib Desert', 71: 'Namibian savanna woodlands', 72: 'Niger Delta swamp forests', 73: 'Nigerian lowland forests', 74: 'Nile Delta flooded savanna', 75: 'North Saharan Xeric Steppe and Woodland', 76: 'Somali montane xeric woodlands', 77: 'Northeast Congolian lowland forests', 78: 'Northern Acacia-Commiphora bushlands and thickets', 79: 'Northern Congolian Forest-Savanna', 80: 'Northern Swahili coastal forests', 81: 'Northwest Congolian lowland forests', 82: 'Nyanga-Chimanimani Montane forest-grassland', 83: 'Red Sea-Arabian Desert shrublands', 84: 'Red Sea coastal desert', 85: 'Red Sea mangroves', 86: 'Renosterveld shrubland', 87: 'Rwenzori-Virunga montane moorlands', 88: 'Saharan halophytics', 89: 'Sahelian Acacia savanna', 90: 'Serengeti volcanic grasslands', 91: 'Somali Acacia-Commiphora bushlands and thickets', 92: 'South Sahara desert', 93: 'Southern Acacia-Commiphora bushlands and thickets', 94: 'Southern Africa mangroves', 95: 'Southern Congolian forest-savanna', 96: 'Southern Rift Montane forest-grassland', 97: 'Southern Swahili coastal forests and woodlands', 98: 'Succulent Karoo xeric shrublands', 99: 'Sudd flooded grasslands', 100: 'Tibesti-Jebel Uweinat montane xeric woodlands', 101: 'West Sahara desert', 102: 'West Saharan montane xeric woodlands', 103: 'West Sudanian savanna', 104: 'Western Congolian swamp forests', 105: 'Western Guinean lowland forests', 106: 'Zambezian-Limpopo mixed woodlands', 107: 'Zambezian Baikiaea woodlands', 108: 'Zambezian coastal flooded savanna', 109: 'Dry miombo woodlands', 110: 'Zambezian evergreen dry forests', 111: 'Zambezian flooded grasslands', 112: 'Zambezian mopane woodlands', 113: 'Victoria Basin forest-savanna', 114: 'Western Congolian forest-savanna', 115: 'East African montane moorlands', 116: 'Arabian desert', 117: 'East African montane forests', 118: 'Eastern Arc forests'}

LULC_FALLBACK_LABELS = {
    i: f"LULC class {i}"
    for i in range(1, 12)
}


# =============================================================================
# 4. ARGUMENTS
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Contextual Q02 spatial allocation: Country, Ecoregion, "
            "Africa × LULC."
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
            "No data are excluded."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Step-03b outputs.",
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
# 5. CONFIG / ROOTS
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

    path_builders = {
        "State": state_path,
        "Trend": trend_path,
        "Performance": performance_path,
    }

    return {
        "metrics": {
            metric: {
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
            for metric, builder
            in path_builders.items()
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


def _try_read_lookup(
    candidate_paths: list[Path],
    fallback: dict[int, str],
    id_candidates: list[str],
    label_candidates: list[str],
) -> dict[int, str]:

    mapping = fallback.copy()

    path = next(
        (
            p
            for p in candidate_paths
            if exists_and_nonempty(p)
        ),
        None,
    )

    if path is None:
        return mapping

    try:
        df = pd.read_csv(
            path
        )
    except Exception as exc:
        print(
            f"[labels] Could not read optional lookup {path}: "
            f"{type(exc).__name__}: {exc}"
        )
        return mapping

    normalised = {
        _normalise_column_name(c): c
        for c in df.columns
    }

    id_col = next(
        (
            normalised[
                _normalise_column_name(candidate)
            ]
            for candidate in id_candidates
            if _normalise_column_name(candidate)
            in normalised
        ),
        None,
    )

    label_col = next(
        (
            normalised[
                _normalise_column_name(candidate)
            ]
            for candidate in label_candidates
            if _normalise_column_name(candidate)
            in normalised
        ),
        None,
    )

    if id_col is None or label_col is None:
        print(
            f"[labels] Lookup found but suitable columns were not detected: "
            f"{path}"
        )
        return mapping

    for _, row in df.iterrows():
        try:
            context_id = int(
                row[
                    id_col
                ]
            )
        except Exception:
            continue

        if context_id not in mapping:
            # Permit valid IDs not represented in the fallback.
            pass

        value = row[
            label_col
        ]

        if pd.isna(
            value
        ):
            continue

        mapping[
            context_id
        ] = str(
            value
        )

    print(
        f"[labels] Loaded: {path}"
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

    project = DEFAULT_PROJECT_ROOT

    country = _try_read_lookup(
        candidate_paths=[
            project / "country_lookup.csv",
            project / "config" / "country_lookup.csv",
            major / "country_lookup.csv",
            major / "Country_ID_lookup.csv",
            diagnostics / "country_lookup.csv",
            diagnostics / "Country_ID_lookup.csv",
        ],
        fallback=COUNTRY_FALLBACK_LABELS,
        id_candidates=[
            "COUNTRY_ID",
            "country_id",
            "id",
        ],
        label_candidates=[
            "ISO_A3",
            "country_name",
            "name",
            "label",
        ],
    )

    ecoregion = _try_read_lookup(
        candidate_paths=[
            project / "ecoregion_lookup.csv",
            project / "config" / "ecoregion_lookup.csv",
            major / "ecoregion_lookup.csv",
            major / "Ecoregion_ID_lookup.csv",
            diagnostics / "ecoregion_lookup.csv",
            diagnostics / "Ecoregion_ID_lookup.csv",
        ],
        fallback=ECOREGION_FALLBACK_LABELS,
        id_candidates=[
            "ECO_ID",
            "ecoregion_id",
            "id",
        ],
        label_candidates=[
            "ECO_NAME",
            "ecoregion_name",
            "name",
            "label",
        ],
    )

    lulc = _try_read_lookup(
        candidate_paths=[
            project / "lulc_lookup.csv",
            project / "config" / "lulc_lookup.csv",
            major / "lulc_lookup.csv",
            major / "LULC_lookup.csv",
            major / "LULC_major_reporting_lookup.csv",
            diagnostics / "lulc_lookup.csv",
        ],
        fallback=LULC_FALLBACK_LABELS,
        id_candidates=[
            "LULC_ID",
            "lulc_id",
            "class_code",
            "code",
            "id",
        ],
        label_candidates=[
            "LULC_NAME",
            "lulc_name",
            "class_label",
            "name",
            "label",
            "description",
        ],
    )

    # Ensure every configured valid ID has a readable fallback.
    for context_name, labels in [
        ("Country", country),
        ("Ecoregion", ecoregion),
        ("Africa_X_LULC", lulc),
    ]:
        definition = CONTEXT_DEFINITIONS[
            context_name
        ]

        for context_id in definition[
            "valid_ids"
        ]:
            labels.setdefault(
                int(context_id),
                f"{definition['generic_label_prefix']} {context_id}",
            )

    return {
        "Country": country,
        "Ecoregion": ecoregion,
        "Africa_X_LULC": lulc,
    }


# =============================================================================
# 8. OUTPUTS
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
            / "03b_contextual_spatial_allocation_summary.csv"
        ),
        "class_overlap": (
            evidence_dir
            / "03b_contextual_spatial_class_overlap.csv"
        ),
        "transition_long": (
            evidence_dir
            / "03b_contextual_spatial_transition_matrix_long.csv"
        ),
        "rankings": (
            evidence_dir
            / "03b_context_spatial_sensitivity_rankings.csv"
        ),
        "distribution_summary": (
            evidence_dir
            / "03b_cross_context_spatial_distribution_summary.csv"
        ),
        "trend_mechanism": (
            evidence_dir
            / "03b_trend_directional_transition_summary.csv"
        ),
        "evidence_database": (
            evidence_dir
            / "03b_Q02_context_evidence_database.csv"
        ),
        "validation": (
            diagnostics_dir
            / "03b_context_spatial_partition_validation.csv"
        ),
        "domain_summary": (
            diagnostics_dir
            / "03b_context_spatial_domain_summary.csv"
        ),
        "metadata": (
            diagnostics_dir
            / "03b_contextual_spatial_run_metadata.json"
        ),
    }


def guard_existing_outputs(
    output_paths: Mapping[str, Path],
    force: bool,
) -> None:

    existing = [
        p
        for p in output_paths.values()
        if exists_and_nonempty(
            p
        )
    ]

    if existing and not force:
        raise FileExistsError(
            "Step-03b output(s) already exist.\n"
            "Rerun with --force to overwrite:\n"
            + "\n".join(
                str(p)
                for p in existing
            )
        )


# =============================================================================
# 9. CONFUSION HELPERS
# =============================================================================

def initialise_context_confusions(
    max_context_id: int,
    max_class_code: int,
) -> dict[str, np.ndarray]:

    base = (
        max_class_code
        + 1
    )

    return {
        season: np.zeros(
            (
                max_context_id + 1,
                base,
                base,
            ),
            dtype=np.int64,
        )
        for season in SEASONAL_WINDOWS
    }


def accumulate_context_domain_counts(
    target: np.ndarray,
    context: np.ndarray,
    valid: np.ndarray,
    max_context_id: int,
) -> None:

    if not np.any(
        valid
    ):
        return

    values = context[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    target += np.bincount(
        values,
        minlength=max_context_id + 1,
    )


def accumulate_context_confusion(
    target: np.ndarray,
    context: np.ndarray,
    annual: np.ndarray,
    seasonal: np.ndarray,
    valid: np.ndarray,
    max_context_id: int,
    max_class_code: int,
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

    ann = annual[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    sea = seasonal[
        valid
    ].astype(
        np.int64,
        copy=False,
    )

    base = (
        max_class_code
        + 1
    )

    encoded = (
        ctx
        * base
        * base
        + ann
        * base
        + sea
    )

    minlength = (
        (max_context_id + 1)
        * base
        * base
    )

    counts = np.bincount(
        encoded,
        minlength=minlength,
    ).reshape(
        max_context_id + 1,
        base,
        base,
    )

    target += counts


def cohen_kappa_from_matrix(
    matrix: np.ndarray,
    class_codes: list[int],
) -> float:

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
    list[dict],
    list[dict],
    list[dict],
    dict,
]:

    print("\n" + "=" * 100)
    print(
        f"CONTEXTUAL Q02 — {metric.upper()}"
    )
    print("=" * 100)

    domain_path = metric_registry[
        "domain"
    ]

    raster_paths = metric_registry[
        "rasters"
    ]

    require_files(
        [
            domain_path,
            *raster_paths.values(),
            *context_paths.values(),
        ],
        label=f"{metric} contextual Q02 inputs",
    )

    ref = validate_exact_alignment(
        domain_path,
        [
            *raster_paths.values(),
            *context_paths.values(),
        ],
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

    pixel_area_km2 = (
        pixel_area_ha
        / 100.0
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

    allowed_array = np.asarray(
        class_codes
    )

    context_domain_counts = {}

    confusion = {}

    for context_name, definition in CONTEXT_DEFINITIONS.items():

        max_context_id = max(
            definition[
                "valid_ids"
            ]
        )

        context_domain_counts[
            context_name
        ] = np.zeros(
            max_context_id + 1,
            dtype=np.int64,
        )

        confusion[
            context_name
        ] = initialise_context_confusions(
            max_context_id=max_context_id,
            max_class_code=max_class_code,
        )

    unexpected = {
        window: {}
        for window in ALL_WINDOWS
    }

    metric_domain_pixels = 0

    # -------------------------------------------------------------------------
    # Blockwise accumulation.
    # -------------------------------------------------------------------------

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
            for window in ALL_WINDOWS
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

            domain_arr = src_domain.read(
                1,
                window=win,
            )

            metric_domain = (
                domain_arr == 1
            )

            metric_domain_pixels += int(
                metric_domain.sum()
            )

            if not np.any(
                metric_domain
            ):
                continue

            annual = metric_srcs[
                REFERENCE_WINDOW
            ].read(
                1,
                window=win,
            )

            annual_allowed_mask = np.isin(
                annual,
                allowed_array,
            )

            annual_bad = (
                metric_domain
                & ~annual_allowed_mask
            )

            if np.any(
                annual_bad
            ):
                values, counts = np.unique(
                    annual[
                        annual_bad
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

            context_arrays = {
                name: src.read(
                    1,
                    window=win,
                )
                for name, src
                in context_srcs.items()
            }

            context_valid_masks = {}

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

            eco = context_arrays[
                "Ecoregion"
            ]

            context_valid_masks[
                "Ecoregion"
            ] = (
                metric_domain
                & (eco >= 1)
                & (eco <= 118)
            )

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

            # Count each contextual denominator once.
            for context_name, definition in CONTEXT_DEFINITIONS.items():

                max_context_id = max(
                    definition[
                        "valid_ids"
                    ]
                )

                accumulate_context_domain_counts(
                    target=context_domain_counts[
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

            # Annual vs each season.
            for season in SEASONAL_WINDOWS:

                seasonal = metric_srcs[
                    season
                ].read(
                    1,
                    window=win,
                )

                seasonal_allowed_mask = np.isin(
                    seasonal,
                    allowed_array,
                )

                seasonal_bad = (
                    metric_domain
                    & ~seasonal_allowed_mask
                )

                if np.any(
                    seasonal_bad
                ):
                    values, counts = np.unique(
                        seasonal[
                            seasonal_bad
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

                valid_pair_base = (
                    annual_allowed_mask
                    & seasonal_allowed_mask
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
                        & valid_pair_base
                    )

                    accumulate_context_confusion(
                        target=confusion[
                            context_name
                        ][
                            season
                        ],
                        context=context_arrays[
                            context_name
                        ],
                        annual=annual,
                        seasonal=seasonal,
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
                    f"metric-domain={metric_domain_pixels:,} px | "
                    f"elapsed="
                    f"{fmt_seconds(time.perf_counter() - t0)}"
                )

    unexpected_nonempty = {
        window: values
        for window, values
        in unexpected.items()
        if values
    }

    if unexpected_nonempty:
        raise RuntimeError(
            f"{metric}: unexpected metric class values inside "
            f"the Step-01 common domain: {unexpected_nonempty}"
        )

    # =========================================================================
    # CONVERT MATRICES TO EVIDENCE TABLES
    # =========================================================================

    summary_rows = []
    class_rows = []
    transition_rows = []
    validation_rows = []
    domain_rows = []
    trend_rows = []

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

        for context_id in definition[
            "valid_ids"
        ]:

            domain_pixels = int(
                context_domain_counts[
                    context_name
                ][
                    context_id
                ]
            )

            if domain_pixels == 0:
                continue

            domain_area_ha = (
                domain_pixels
                * pixel_area_ha
            )

            domain_area_km2 = (
                domain_pixels
                * pixel_area_km2
            )

            small_flag = bool(
                domain_area_km2
                < small_domain_km2
            )

            context_label = labels.get(
                int(context_id),
                f"{definition['generic_label_prefix']} {context_id}",
            )

            domain_rows.append(
                {
                    "metric":
                        metric,

                    "question_id":
                        question_id,

                    "analysis_level":
                        definition[
                            "analysis_level"
                        ],

                    "context_type":
                        context_type,

                    "context_id":
                        int(
                            context_id
                        ),

                    "context_label":
                        context_label,

                    "context_domain_pixels":
                        domain_pixels,

                    "context_domain_area_ha":
                        float(
                            domain_area_ha
                        ),

                    "context_domain_area_km2":
                        float(
                            domain_area_km2
                        ),

                    "metric_common_domain_pixels":
                        int(
                            metric_domain_pixels
                        ),

                    "context_coverage_of_metric_domain_pct":
                        float(
                            domain_pixels
                            / metric_domain_pixels
                            * 100.0
                        )
                        if metric_domain_pixels > 0
                        else np.nan,

                    "small_domain_threshold_km2":
                        float(
                            small_domain_km2
                        ),

                    "small_domain_flag":
                        small_flag,
                }
            )

            for season in SEASONAL_WINDOWS:

                matrix = confusion[
                    context_name
                ][
                    season
                ][
                    context_id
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

                partition_pass = bool(
                    matrix_total
                    == domain_pixels
                )

                validation_rows.append(
                    {
                        "metric":
                            metric,

                        "question_id":
                            question_id,

                        "analysis_level":
                            definition[
                                "analysis_level"
                            ],

                        "context_type":
                            context_type,

                        "context_id":
                            int(
                                context_id
                            ),

                        "context_label":
                            context_label,

                        "season":
                            season,

                        "context_domain_pixels":
                            domain_pixels,

                        "confusion_matrix_pixels":
                            matrix_total,

                        "difference":
                            matrix_total
                            - domain_pixels,

                        "partition_pass":
                            partition_pass,
                    }
                )

                if not partition_pass:
                    raise RuntimeError(
                        f"Context confusion partition failed: "
                        f"metric={metric}, "
                        f"level={definition['analysis_level']}, "
                        f"context={context_id}, "
                        f"season={season}, "
                        f"matrix={matrix_total:,}, "
                        f"expected={domain_pixels:,}"
                    )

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
                )

                disagreement_pct = (
                    disagreement_pixels
                    / domain_pixels
                    * 100.0
                )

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

                extent_diffs_pp = (
                    seasonal_pct
                    - annual_pct
                )

                compositional_shift_pct = (
                    0.5
                    * float(
                        np.sum(
                            np.abs(
                                extent_diffs_pp
                            )
                        )
                    )
                )

                excess_reallocation_pct = (
                    disagreement_pct
                    - compositional_shift_pct
                )

                if (
                    excess_reallocation_pct < 0
                    and abs(
                        excess_reallocation_pct
                    ) < 1e-10
                ):
                    excess_reallocation_pct = 0.0

                if excess_reallocation_pct < -1e-8:
                    raise RuntimeError(
                        f"Impossible spatial relationship: "
                        f"{metric}, {context_name}, {context_id}, {season}: "
                        f"disagreement={disagreement_pct}, "
                        f"composition={compositional_shift_pct}"
                    )

                hidden_share_pct = (
                    excess_reallocation_pct
                    / disagreement_pct
                    * 100.0
                    if disagreement_pct > 0
                    else np.nan
                )

                spatial_amplification_ratio = (
                    disagreement_pct
                    / compositional_shift_pct
                    if compositional_shift_pct > 0
                    else np.nan
                )

                kappa = cohen_kappa_from_matrix(
                    matrix,
                    class_codes,
                )

                # Dominant off-diagonal transition.
                off_diagonal = []

                for annual_code in class_codes:
                    for seasonal_code in class_codes:

                        if annual_code == seasonal_code:
                            continue

                        pixels = int(
                            matrix[
                                annual_code,
                                seasonal_code
                            ]
                        )

                        off_diagonal.append(
                            (
                                pixels,
                                annual_code,
                                seasonal_code,
                            )
                        )

                (
                    dominant_pixels,
                    dominant_annual_code,
                    dominant_seasonal_code,
                ) = max(
                    off_diagonal,
                    key=lambda x: x[0],
                )

                dominant_source_n = annual_counts[
                    dominant_annual_code
                ]

                dominant_transition_pct_domain = (
                    dominant_pixels
                    / domain_pixels
                    * 100.0
                )

                dominant_transition_pct_source = (
                    dominant_pixels
                    / dominant_source_n
                    * 100.0
                    if dominant_source_n > 0
                    else np.nan
                )

                stable_hectares_unstable_places_flag = bool(
                    compositional_shift_pct
                    <= LOW_COMPOSITION_SHIFT_THRESHOLD
                    and disagreement_pct
                    >= DISAGREEMENT_THRESHOLD_1
                )

                summary_rows.append(
                    {
                        "parent_question_id":
                            "Q02",

                        "question_id":
                            question_id,

                        "question":
                            definition[
                                "question"
                            ],

                        "metric":
                            metric,

                        "analysis_level":
                            definition[
                                "analysis_level"
                            ],

                        "context_type":
                            context_type,

                        "context_id":
                            int(
                                context_id
                            ),

                        "context_label":
                            context_label,

                        "reference_window":
                            REFERENCE_WINDOW,

                        "season":
                            season,

                        "context_domain_pixels":
                            domain_pixels,

                        "context_domain_area_ha":
                            float(
                                domain_area_ha
                            ),

                        "context_domain_area_km2":
                            float(
                                domain_area_km2
                            ),

                        "small_domain_flag":
                            small_flag,

                        "agreement_pixels":
                            agreement_pixels,

                        "agreement_pct":
                            float(
                                agreement_pct
                            ),

                        "disagreement_pixels":
                            disagreement_pixels,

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
                                excess_reallocation_pct
                            ),

                        "hidden_reallocation_share_pct":
                            float(
                                hidden_share_pct
                            )
                            if np.isfinite(
                                hidden_share_pct
                            )
                            else np.nan,

                        "spatial_amplification_ratio":
                            float(
                                spatial_amplification_ratio
                            )
                            if np.isfinite(
                                spatial_amplification_ratio
                            )
                            else np.nan,

                        "dominant_transition_annual_class":
                            int(
                                dominant_annual_code
                            ),

                        "dominant_transition_annual_label":
                            class_labels[
                                dominant_annual_code
                            ],

                        "dominant_transition_seasonal_class":
                            int(
                                dominant_seasonal_code
                            ),

                        "dominant_transition_seasonal_label":
                            class_labels[
                                dominant_seasonal_code
                            ],

                        "dominant_transition_pixels":
                            int(
                                dominant_pixels
                            ),

                        "dominant_transition_pct_domain":
                            float(
                                dominant_transition_pct_domain
                            ),

                        "dominant_transition_pct_of_annual_source_class":
                            float(
                                dominant_transition_pct_source
                            )
                            if np.isfinite(
                                dominant_transition_pct_source
                            )
                            else np.nan,

                        "stable_hectares_unstable_places_flag":
                            stable_hectares_unstable_places_flag,

                        "pixel_area_ha":
                            float(
                                pixel_area_ha
                            ),
                    }
                )

                # -------------------------------------------------------------
                # Class-specific overlap.
                # -------------------------------------------------------------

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

                    gross_turnover = (
                        lost
                        + gained
                    )

                    compensation_ratio = (
                        1.0
                        - abs(
                            net_change
                        )
                        / gross_turnover
                        if gross_turnover > 0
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

                    class_rows.append(
                        {
                            "parent_question_id":
                                "Q02",

                            "question_id":
                                question_id,

                            "metric":
                                metric,

                            "analysis_level":
                                definition[
                                    "analysis_level"
                                ],

                            "context_type":
                                context_type,

                            "context_id":
                                int(
                                    context_id
                                ),

                            "context_label":
                                context_label,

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

                            "context_domain_pixels":
                                domain_pixels,

                            "context_domain_area_km2":
                                float(
                                    domain_area_km2
                                ),

                            "small_domain_flag":
                                small_flag,

                            "annual_pixels":
                                annual_n,

                            "annual_pct_of_domain":
                                float(
                                    annual_pct_class
                                ),

                            "seasonal_pixels":
                                seasonal_n,

                            "seasonal_pct_of_domain":
                                float(
                                    seasonal_pct_class
                                ),

                            "net_extent_change_pixels":
                                int(
                                    net_change
                                ),

                            "net_extent_change_pp":
                                float(
                                    seasonal_pct_class
                                    - annual_pct_class
                                ),

                            "retained_same_class_pixels":
                                retained,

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

                            "lost_pct_of_annual_class":
                                float(
                                    lost
                                    / annual_n
                                    * 100.0
                                )
                                if annual_n > 0
                                else np.nan,

                            "gained_into_seasonal_class_pixels":
                                int(
                                    gained
                                ),

                            "gained_pct_of_seasonal_class":
                                float(
                                    gained
                                    / seasonal_n
                                    * 100.0
                                )
                                if seasonal_n > 0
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
                                    gross_turnover
                                ),

                            "gross_class_turnover_pct_domain":
                                float(
                                    gross_turnover
                                    / domain_pixels
                                    * 100.0
                                ),

                            "class_compensation_ratio":
                                float(
                                    compensation_ratio
                                )
                                if np.isfinite(
                                    compensation_ratio
                                )
                                else np.nan,
                        }
                    )

                # -------------------------------------------------------------
                # Full transition matrix.
                # -------------------------------------------------------------

                for annual_code in class_codes:

                    annual_class_n = annual_counts[
                        annual_code
                    ]

                    for seasonal_code in class_codes:

                        seasonal_class_n = seasonal_counts[
                            seasonal_code
                        ]

                        pixels = int(
                            matrix[
                                annual_code,
                                seasonal_code
                            ]
                        )

                        transition_rows.append(
                            {
                                "parent_question_id":
                                    "Q02",

                                "question_id":
                                    question_id,

                                "metric":
                                    metric,

                                "analysis_level":
                                    definition[
                                        "analysis_level"
                                    ],

                                "context_type":
                                    context_type,

                                "context_id":
                                    int(
                                        context_id
                                    ),

                                "context_label":
                                    context_label,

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

                                "pct_of_context_domain":
                                    float(
                                        pixels
                                        / domain_pixels
                                        * 100.0
                                    ),

                                "pct_of_annual_class":
                                    float(
                                        pixels
                                        / annual_class_n
                                        * 100.0
                                    )
                                    if annual_class_n > 0
                                    else np.nan,

                                "pct_of_seasonal_class":
                                    float(
                                        pixels
                                        / seasonal_class_n
                                        * 100.0
                                    )
                                    if seasonal_class_n > 0
                                    else np.nan,

                                "is_same_class":
                                    bool(
                                        annual_code
                                        == seasonal_code
                                    ),

                                "small_domain_flag":
                                    small_flag,
                            }
                        )

                # -------------------------------------------------------------
                # Trend directional mechanism.
                # -------------------------------------------------------------

                if metric == "Trend":

                    d_to_n = int(
                        matrix[
                            1,
                            2
                        ]
                    )

                    i_to_n = int(
                        matrix[
                            3,
                            2
                        ]
                    )

                    d_to_i = int(
                        matrix[
                            1,
                            3
                        ]
                    )

                    i_to_d = int(
                        matrix[
                            3,
                            1
                        ]
                    )

                    directional_annual = (
                        annual_counts[
                            1
                        ]
                        + annual_counts[
                            3
                        ]
                    )

                    weakening_pixels = (
                        d_to_n
                        + i_to_n
                    )

                    reversal_pixels = (
                        d_to_i
                        + i_to_d
                    )

                    if (
                        weakening_pixels == 0
                        and reversal_pixels == 0
                    ):
                        mechanism = (
                            "no_directional_transition"
                        )

                    elif weakening_pixels > reversal_pixels:
                        mechanism = (
                            "directional_weakening_dominant"
                        )

                    elif reversal_pixels > weakening_pixels:
                        mechanism = (
                            "direction_reversal_dominant"
                        )

                    else:
                        mechanism = "equal"

                    weakening_to_reversal_ratio = (
                        weakening_pixels
                        / reversal_pixels
                        if reversal_pixels > 0
                        else np.inf
                        if weakening_pixels > 0
                        else np.nan
                    )

                    trend_rows.append(
                        {
                            "parent_question_id":
                                "Q02",

                            "question_id":
                                "Q02g",

                            "analysis_level":
                                definition[
                                    "analysis_level"
                                ],

                            "context_type":
                                context_type,

                            "context_id":
                                int(
                                    context_id
                                ),

                            "context_label":
                                context_label,

                            "reference_window":
                                REFERENCE_WINDOW,

                            "season":
                                season,

                            "context_domain_pixels":
                                domain_pixels,

                            "context_domain_area_km2":
                                float(
                                    domain_area_km2
                                ),

                            "small_domain_flag":
                                small_flag,

                            "annual_degradation_pixels":
                                annual_counts[
                                    1
                                ],

                            "annual_improvement_pixels":
                                annual_counts[
                                    3
                                ],

                            "degradation_to_neutral_pixels":
                                d_to_n,

                            "degradation_to_neutral_pct_of_annual_degradation":
                                float(
                                    d_to_n
                                    / annual_counts[
                                        1
                                    ]
                                    * 100.0
                                )
                                if annual_counts[
                                    1
                                ] > 0
                                else np.nan,

                            "improvement_to_neutral_pixels":
                                i_to_n,

                            "improvement_to_neutral_pct_of_annual_improvement":
                                float(
                                    i_to_n
                                    / annual_counts[
                                        3
                                    ]
                                    * 100.0
                                )
                                if annual_counts[
                                    3
                                ] > 0
                                else np.nan,

                            "degradation_to_improvement_pixels":
                                d_to_i,

                            "degradation_to_improvement_pct_of_annual_degradation":
                                float(
                                    d_to_i
                                    / annual_counts[
                                        1
                                    ]
                                    * 100.0
                                )
                                if annual_counts[
                                    1
                                ] > 0
                                else np.nan,

                            "improvement_to_degradation_pixels":
                                i_to_d,

                            "improvement_to_degradation_pct_of_annual_improvement":
                                float(
                                    i_to_d
                                    / annual_counts[
                                        3
                                    ]
                                    * 100.0
                                )
                                if annual_counts[
                                    3
                                ] > 0
                                else np.nan,

                            "annual_directional_pixels":
                                int(
                                    directional_annual
                                ),

                            "directional_weakening_pixels":
                                int(
                                    weakening_pixels
                                ),

                            "directional_weakening_pct_of_annual_directional":
                                float(
                                    weakening_pixels
                                    / directional_annual
                                    * 100.0
                                )
                                if directional_annual > 0
                                else np.nan,

                            "direction_reversal_pixels":
                                int(
                                    reversal_pixels
                                ),

                            "direction_reversal_pct_of_annual_directional":
                                float(
                                    reversal_pixels
                                    / directional_annual
                                    * 100.0
                                )
                                if directional_annual > 0
                                else np.nan,

                            "weakening_to_reversal_ratio":
                                float(
                                    weakening_to_reversal_ratio
                                )
                                if np.isfinite(
                                    weakening_to_reversal_ratio
                                )
                                else np.inf
                                if weakening_to_reversal_ratio == np.inf
                                else np.nan,

                            "dominant_directional_transition_mechanism":
                                mechanism,
                        }
                    )

    metadata = {
        "metric":
            metric,

        "metric_common_domain_pixels":
            int(
                metric_domain_pixels
            ),

        "metric_common_domain_area_ha":
            float(
                metric_domain_pixels
                * pixel_area_ha
            ),

        "pixel_area_ha":
            float(
                pixel_area_ha
            ),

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

        "classes":
            class_codes,

        "class_labels":
            {
                str(k): v
                for k, v
                in class_labels.items()
            },
    }

    return (
        summary_rows,
        class_rows,
        transition_rows,
        validation_rows,
        domain_rows,
        trend_rows,
        metadata,
    )


# =============================================================================
# 11. CONTEXT RANKINGS
# =============================================================================

def build_context_rankings(
    summary_df: pd.DataFrame,
) -> pd.DataFrame:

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

    for keys, group in summary_df.groupby(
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

        max_dis_idx = group[
            "disagreement_pct"
        ].idxmax()

        max_dis = summary_df.loc[
            max_dis_idx
        ]

        max_excess_idx = group[
            "excess_spatial_reallocation_pct"
        ].idxmax()

        max_excess = summary_df.loc[
            max_excess_idx
        ]

        row.update(
            {
                "mean_disagreement_pct":
                    float(
                        group[
                            "disagreement_pct"
                        ].mean()
                    ),

                "median_disagreement_pct":
                    float(
                        group[
                            "disagreement_pct"
                        ].median()
                    ),

                "max_disagreement_pct":
                    float(
                        max_dis[
                            "disagreement_pct"
                        ]
                    ),

                "season_of_max_disagreement":
                    max_dis[
                        "season"
                    ],

                "mean_compositional_shift_pct":
                    float(
                        group[
                            "compositional_shift_pct"
                        ].mean()
                    ),

                "max_compositional_shift_pct":
                    float(
                        group[
                            "compositional_shift_pct"
                        ].max()
                    ),

                "mean_excess_spatial_reallocation_pct":
                    float(
                        group[
                            "excess_spatial_reallocation_pct"
                        ].mean()
                    ),

                "max_excess_spatial_reallocation_pct":
                    float(
                        max_excess[
                            "excess_spatial_reallocation_pct"
                        ]
                    ),

                "season_of_max_excess_reallocation":
                    max_excess[
                        "season"
                    ],

                "mean_hidden_reallocation_share_pct":
                    float(
                        group[
                            "hidden_reallocation_share_pct"
                        ].mean()
                    ),

                "median_hidden_reallocation_share_pct":
                    float(
                        group[
                            "hidden_reallocation_share_pct"
                        ].median()
                    ),

                "max_hidden_reallocation_share_pct":
                    float(
                        group[
                            "hidden_reallocation_share_pct"
                        ].max()
                    ),

                "mean_cohens_kappa":
                    float(
                        group[
                            "cohens_kappa"
                        ].mean()
                    ),

                "min_cohens_kappa":
                    float(
                        group[
                            "cohens_kappa"
                        ].min()
                    ),

                "seasons_disagreement_ge_20pct":
                    int(
                        (
                            group[
                                "disagreement_pct"
                            ]
                            >= DISAGREEMENT_THRESHOLD_1
                        ).sum()
                    ),

                "seasons_disagreement_ge_30pct":
                    int(
                        (
                            group[
                                "disagreement_pct"
                            ]
                            >= DISAGREEMENT_THRESHOLD_2
                        ).sum()
                    ),

                "seasons_hidden_share_ge_75pct":
                    int(
                        (
                            group[
                                "hidden_reallocation_share_pct"
                            ]
                            >= HIDDEN_SHARE_THRESHOLD
                        ).sum()
                    ),

                "seasons_stable_hectares_unstable_places":
                    int(
                        group[
                            "stable_hectares_unstable_places_flag"
                        ].sum()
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
        "rank_mean_disagreement_within_metric_level"
    ] = (
        out.groupby(
            [
                "metric",
                "analysis_level",
            ]
        )[
            "mean_disagreement_pct"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(
            int
        )
    )

    out[
        "rank_max_excess_reallocation_within_metric_level"
    ] = (
        out.groupby(
            [
                "metric",
                "analysis_level",
            ]
        )[
            "max_excess_spatial_reallocation_pct"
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
        out.sort_values(
            [
                "metric",
                "analysis_level",
                "rank_mean_disagreement_within_metric_level",
                "context_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# =============================================================================
# 12. CROSS-CONTEXT DISTRIBUTION SUMMARY
# =============================================================================

def _safe_percentile(
    values: np.ndarray,
    q: float,
) -> float:

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if values.size == 0:
        return np.nan

    return float(
        np.percentile(
            values,
            q,
        )
    )


def build_distribution_summary(
    summary_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    group_cols = [
        "question_id",
        "metric",
        "analysis_level",
        "context_type",
        "season",
    ]

    for keys, group in summary_df.groupby(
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

        meta = dict(
            zip(
                group_cols,
                keys,
            )
        )

        non_small = group[
            ~group[
                "small_domain_flag"
            ]
        ].copy()

        def values(
            df,
            column,
        ):
            return df[
                column
            ].to_numpy(
                dtype=float
            )

        dis = values(
            group,
            "disagreement_pct",
        )

        comp = values(
            group,
            "compositional_shift_pct",
        )

        excess = values(
            group,
            "excess_spatial_reallocation_pct",
        )

        hidden = values(
            group,
            "hidden_reallocation_share_pct",
        )

        kappa = values(
            group,
            "cohens_kappa",
        )

        n = len(
            group
        )

        diagnostic_flag = group[
            "stable_hectares_unstable_places_flag"
        ].to_numpy(
            dtype=bool
        )

        row = {
            "parent_question_id":
                "Q02",

            "synthesis_question_id":
                "Q02s",

            **meta,

            "n_contexts":
                int(
                    n
                ),

            "n_small_contexts":
                int(
                    group[
                        "small_domain_flag"
                    ].sum()
                ),

            "mean_disagreement_pct":
                float(
                    np.nanmean(
                        dis
                    )
                ),

            "median_disagreement_pct":
                float(
                    np.nanmedian(
                        dis
                    )
                ),

            "p25_disagreement_pct":
                _safe_percentile(
                    dis,
                    25,
                ),

            "p75_disagreement_pct":
                _safe_percentile(
                    dis,
                    75,
                ),

            "p90_disagreement_pct":
                _safe_percentile(
                    dis,
                    90,
                ),

            "max_disagreement_pct":
                float(
                    np.nanmax(
                        dis
                    )
                ),

            "median_compositional_shift_pct":
                float(
                    np.nanmedian(
                        comp
                    )
                ),

            "p90_compositional_shift_pct":
                _safe_percentile(
                    comp,
                    90,
                ),

            "median_excess_spatial_reallocation_pct":
                float(
                    np.nanmedian(
                        excess
                    )
                ),

            "p90_excess_spatial_reallocation_pct":
                _safe_percentile(
                    excess,
                    90,
                ),

            "median_hidden_reallocation_share_pct":
                float(
                    np.nanmedian(
                        hidden
                    )
                ),

            "p25_hidden_reallocation_share_pct":
                _safe_percentile(
                    hidden,
                    25,
                ),

            "p75_hidden_reallocation_share_pct":
                _safe_percentile(
                    hidden,
                    75,
                ),

            "median_cohens_kappa":
                float(
                    np.nanmedian(
                        kappa
                    )
                ),

            "contexts_disagreement_ge_20pct":
                int(
                    np.count_nonzero(
                        dis
                        >= DISAGREEMENT_THRESHOLD_1
                    )
                ),

            "pct_contexts_disagreement_ge_20pct":
                float(
                    np.count_nonzero(
                        dis
                        >= DISAGREEMENT_THRESHOLD_1
                    )
                    / n
                    * 100.0
                ),

            "contexts_disagreement_ge_30pct":
                int(
                    np.count_nonzero(
                        dis
                        >= DISAGREEMENT_THRESHOLD_2
                    )
                ),

            "pct_contexts_disagreement_ge_30pct":
                float(
                    np.count_nonzero(
                        dis
                        >= DISAGREEMENT_THRESHOLD_2
                    )
                    / n
                    * 100.0
                ),

            "contexts_hidden_share_ge_75pct":
                int(
                    np.count_nonzero(
                        hidden
                        >= HIDDEN_SHARE_THRESHOLD
                    )
                ),

            "pct_contexts_hidden_share_ge_75pct":
                float(
                    np.count_nonzero(
                        hidden
                        >= HIDDEN_SHARE_THRESHOLD
                    )
                    / n
                    * 100.0
                ),

            "contexts_stable_hectares_unstable_places":
                int(
                    np.count_nonzero(
                        diagnostic_flag
                    )
                ),

            "pct_contexts_stable_hectares_unstable_places":
                float(
                    np.count_nonzero(
                        diagnostic_flag
                    )
                    / n
                    * 100.0
                ),

            "non_small_n":
                int(
                    len(
                        non_small
                    )
                ),

            "non_small_median_disagreement_pct":
                float(
                    non_small[
                        "disagreement_pct"
                    ].median()
                )
                if len(
                    non_small
                ) > 0
                else np.nan,

            "non_small_p90_disagreement_pct":
                _safe_percentile(
                    values(
                        non_small,
                        "disagreement_pct",
                    ),
                    90,
                ),

            "non_small_median_hidden_reallocation_share_pct":
                float(
                    non_small[
                        "hidden_reallocation_share_pct"
                    ].median()
                )
                if len(
                    non_small
                ) > 0
                else np.nan,
        }

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 13. ATOMIC EVIDENCE DATABASE
# =============================================================================

def build_evidence_database(
    summary_df: pd.DataFrame,
    class_df: pd.DataFrame,
    trend_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    summary_stats = [
        (
            "agreement_pct",
            "percent",
        ),
        (
            "disagreement_pct",
            "percent",
        ),
        (
            "cohens_kappa",
            "unitless",
        ),
        (
            "compositional_shift_pct",
            "percent",
        ),
        (
            "excess_spatial_reallocation_pct",
            "percentage_points",
        ),
        (
            "hidden_reallocation_share_pct",
            "percent",
        ),
        (
            "spatial_amplification_ratio",
            "ratio",
        ),
        (
            "dominant_transition_pct_domain",
            "percent",
        ),
    ]

    for _, row in summary_df.iterrows():

        for statistic, unit in summary_stats:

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
                        "Q02",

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
                            "season"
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
                        value,

                    "unit":
                        unit,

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
                        "03b_contextual_spatial_allocation_summary.csv",
                }
            )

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
        (
            "class_compensation_ratio",
            "ratio",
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
                        "Q02",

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
                            "season"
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
                        "metric-specific contextual common domain/class",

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
                        "03b_contextual_spatial_class_overlap.csv",
                }
            )

    if not trend_df.empty:

        trend_stats = [
            (
                "degradation_to_neutral_pct_of_annual_degradation",
                "percent",
            ),
            (
                "improvement_to_neutral_pct_of_annual_improvement",
                "percent",
            ),
            (
                "degradation_to_improvement_pct_of_annual_degradation",
                "percent",
            ),
            (
                "improvement_to_degradation_pct_of_annual_improvement",
                "percent",
            ),
            (
                "directional_weakening_pct_of_annual_directional",
                "percent",
            ),
            (
                "direction_reversal_pct_of_annual_directional",
                "percent",
            ),
        ]

        for _, row in trend_df.iterrows():

            for statistic, unit in trend_stats:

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
                            "Q02",

                        "question_id":
                            "Q02g",

                        "metric":
                            "Trend",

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
                                "season"
                            ],

                        "reference_window":
                            REFERENCE_WINDOW,

                        "class_code":
                            np.nan,

                        "class_label":
                            "Directional Trend mechanism",

                        "statistic":
                            statistic,

                        "value":
                            value,

                        "unit":
                            unit,

                        "denominator":
                            "contextual Annual directional Trend class",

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
                            "03b_trend_directional_transition_summary.csv",
                    }
                )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 14. MAIN ANALYSIS
# =============================================================================

def run_contextual_spatial_allocation(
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

    all_summary = []
    all_class = []
    all_transition = []
    all_validation = []
    all_domain = []
    all_trend = []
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
            domain_rows,
            trend_rows,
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

        all_domain.extend(
            domain_rows
        )

        all_trend.extend(
            trend_rows
        )

        metric_metadata[
            metric
        ] = metadata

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

    domain_df = pd.DataFrame(
        all_domain
    )

    trend_df = pd.DataFrame(
        all_trend
    )

    # Stable sort order.
    metric_order = {
        "State": 1,
        "Trend": 2,
        "Performance": 3,
    }

    level_order = {
        "Country": 1,
        "Ecoregion": 2,
        "Africa_X_LULC": 3,
    }

    season_order = {
        season: i
        for i, season in enumerate(
            SEASONAL_WINDOWS,
            start=1,
        )
    }

    summary_df[
        "_metric"
    ] = summary_df[
        "metric"
    ].map(
        metric_order
    )

    summary_df[
        "_level"
    ] = summary_df[
        "analysis_level"
    ].map(
        level_order
    )

    summary_df[
        "_season"
    ] = summary_df[
        "season"
    ].map(
        season_order
    )

    summary_df = (
        summary_df.sort_values(
            [
                "_metric",
                "_level",
                "context_id",
                "_season",
            ]
        )
        .drop(
            columns=[
                "_metric",
                "_level",
                "_season",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    class_df[
        "_metric"
    ] = class_df[
        "metric"
    ].map(
        metric_order
    )

    class_df[
        "_level"
    ] = class_df[
        "analysis_level"
    ].map(
        level_order
    )

    class_df[
        "_season"
    ] = class_df[
        "season"
    ].map(
        season_order
    )

    class_df = (
        class_df.sort_values(
            [
                "_metric",
                "_level",
                "context_id",
                "class_code",
                "_season",
            ]
        )
        .drop(
            columns=[
                "_metric",
                "_level",
                "_season",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    transition_df[
        "_metric"
    ] = transition_df[
        "metric"
    ].map(
        metric_order
    )

    transition_df[
        "_level"
    ] = transition_df[
        "analysis_level"
    ].map(
        level_order
    )

    transition_df[
        "_season"
    ] = transition_df[
        "season"
    ].map(
        season_order
    )

    transition_df = (
        transition_df.sort_values(
            [
                "_metric",
                "_level",
                "context_id",
                "_season",
                "annual_class_code",
                "seasonal_class_code",
            ]
        )
        .drop(
            columns=[
                "_metric",
                "_level",
                "_season",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # -------------------------------------------------------------------------
    # Derived synthesis.
    # -------------------------------------------------------------------------

    rankings_df = build_context_rankings(
        summary_df
    )

    distribution_df = build_distribution_summary(
        summary_df
    )

    if not trend_df.empty:
        trend_df[
            "_level"
        ] = trend_df[
            "analysis_level"
        ].map(
            level_order
        )

        trend_df[
            "_season"
        ] = trend_df[
            "season"
        ].map(
            season_order
        )

        trend_df = (
            trend_df.sort_values(
                [
                    "_level",
                    "context_id",
                    "_season",
                ]
            )
            .drop(
                columns=[
                    "_level",
                    "_season",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    evidence_df = build_evidence_database(
        summary_df=summary_df,
        class_df=class_df,
        trend_df=trend_df,
    )

    # -------------------------------------------------------------------------
    # Write.
    # -------------------------------------------------------------------------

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
        rankings_df,
        output_paths[
            "rankings"
        ],
    )

    save_csv(
        distribution_df,
        output_paths[
            "distribution_summary"
        ],
    )

    save_csv(
        trend_df,
        output_paths[
            "trend_mechanism"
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

    save_csv(
        domain_df,
        output_paths[
            "domain_summary"
        ],
    )

    # -------------------------------------------------------------------------
    # Metadata.
    # -------------------------------------------------------------------------

    metadata = {
        "script":
            "03b_contextual_spatial_allocation.py",

        "timestamp":
            now(),

        "parent_question_id":
            "Q02",

        "questions": {
            "Q02d":
                CONTEXT_DEFINITIONS[
                    "Country"
                ][
                    "question"
                ],

            "Q02e":
                CONTEXT_DEFINITIONS[
                    "Ecoregion"
                ][
                    "question"
                ],

            "Q02f":
                CONTEXT_DEFINITIONS[
                    "Africa_X_LULC"
                ][
                    "question"
                ],

            "Q02g": (
                "Across countries, ecoregions and LULC classes, is "
                "seasonal Trend instability dominated by weakening of "
                "Annual directional classifications to neutral or by "
                "direct direction reversal?"
            ),

            "Q02s": (
                "Does the Africa-wide result hide contextual differences "
                "in spatial disagreement, excess spatial reallocation, "
                "hidden reallocation share, class retention and transition "
                "pathways?"
            ),
        },

        "reference_window":
            REFERENCE_WINDOW,

        "seasonal_windows":
            SEASONAL_WINDOWS,

        "small_domain_threshold_km2":
            float(
                small_domain_km2
            ),

        "small_domain_policy":
            "Flag only; no contextual unit is excluded.",

        "diagnostic_thresholds": {
            "disagreement_threshold_1_pct":
                DISAGREEMENT_THRESHOLD_1,

            "disagreement_threshold_2_pct":
                DISAGREEMENT_THRESHOLD_2,

            "hidden_share_threshold_pct":
                HIDDEN_SHARE_THRESHOLD,

            "low_composition_shift_threshold_pct":
                LOW_COMPOSITION_SHIFT_THRESHOLD,

            "stable_hectares_unstable_places_rule": (
                "compositional_shift_pct <= 5 AND "
                "disagreement_pct >= 20"
            ),
        },

        "definitions": {
            "compositional_shift_pct": (
                "0.5 * sum across classes of absolute seasonal-minus-Annual "
                "percentage-point differences."
            ),

            "excess_spatial_reallocation_pct": (
                "disagreement_pct - compositional_shift_pct"
            ),

            "hidden_reallocation_share_pct": (
                "excess_spatial_reallocation_pct / disagreement_pct * 100"
            ),

            "class_compensation_ratio": (
                "1 - abs(net extent change pixels) / "
                "(lost pixels + gained pixels)"
            ),
        },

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

    # -------------------------------------------------------------------------
    # Console summary.
    # -------------------------------------------------------------------------

    print("\n" + "=" * 100)
    print("CONTEXTUAL Q02 — SUMMARY")
    print("=" * 100)

    print(
        f"Context × season rows      : "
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
        f"Context ranking rows       : "
        f"{len(rankings_df):,}"
    )

    print(
        f"Cross-context summary rows : "
        f"{len(distribution_df):,}"
    )

    print(
        f"Trend mechanism rows       : "
        f"{len(trend_df):,}"
    )

    print(
        f"Atomic evidence rows       : "
        f"{len(evidence_df):,}"
    )

    print("\nLargest spatial disagreement by metric × contextual level:")

    for metric in [
        "State",
        "Trend",
        "Performance",
    ]:

        for level in [
            "Country",
            "Ecoregion",
            "Africa_X_LULC",
        ]:

            subset = summary_df[
                (
                    summary_df[
                        "metric"
                    ] == metric
                )
                & (
                    summary_df[
                        "analysis_level"
                    ] == level
                )
            ]

            if subset.empty:
                continue

            top = subset.sort_values(
                "disagreement_pct",
                ascending=False,
            ).iloc[
                0
            ]

            print(
                f"  {metric:<11} | "
                f"{level:<14} | "
                f"{top['context_label']} | "
                f"{top['season']} | "
                f"disagreement="
                f"{top['disagreement_pct']:.3f}% | "
                f"composition="
                f"{top['compositional_shift_pct']:.3f}% | "
                f"hidden="
                f"{top['hidden_reallocation_share_pct']:.2f}%"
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

    if not trend_df.empty:

        print("\nTrend directional mechanism:")

        mechanism_counts = (
            trend_df[
                "dominant_directional_transition_mechanism"
            ]
            .value_counts(
                dropna=False
            )
        )

        for mechanism, count in mechanism_counts.items():
            print(
                f"  {mechanism}: "
                f"{int(count):,}"
            )

    print("\nOutputs:")

    for key, path in output_paths.items():
        print(
            f"  {key:<22}: {path}"
        )

    return {
        "summary": summary_df,
        "class_overlap": class_df,
        "transition_long": transition_df,
        "rankings": rankings_df,
        "distribution_summary": distribution_df,
        "trend_mechanism": trend_df,
        "evidence": evidence_df,
        "validation": validation_df,
        "domains": domain_df,
    }


# =============================================================================
# 15. MAIN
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
    print("SEASONAL ROBUSTNESS — STEP 03b: CONTEXTUAL SPATIAL ALLOCATION")
    print("=" * 100)

    print(
        f"Start              : {now()}"
    )

    print(
        f"Parent question    : Q02"
    )

    print(
        "Primary extensions : "
        "Q02d Country | Q02e Ecoregion | "
        "Q02f Africa × LULC | Q02g Trend mechanism"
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

    run_contextual_spatial_allocation(
        input_root=input_root,
        output_root=output_root,
        small_domain_km2=args.small_domain_km2,
        force=args.force,
    )

    print("\nSTATUS: PASS")
    print(
        "Q02 contextual spatial-allocation evidence was calculated "
        "successfully for Country, Ecoregion and Africa × LULC."
    )


if __name__ == "__main__":
    main()

# %%
