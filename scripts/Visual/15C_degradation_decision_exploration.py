#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15C_degradation_decision_exploration.py

EXPLORATORY VISUAL ATLAS — CHAPTER C
=====================================

Question:
    Which convergent degradation diagnosis progresses from ecological
    monitoring into the restoration-decision portfolio?

CONVERGENT-DEGRADATION DIAGNOSIS
--------------------------------
    State == 1  (Poor)
    AND Trend == 1  (statistically supported decline)
    AND Performance in {1, 2}  (loss tail)

This is a diagnostic intersection used for the defined restoration-investment
scenario. It is NOT treated as proof of causal degradation, ecological
restoration need, or intervention priority.

OUTPUT FAMILIES
---------------
C01  Annual convergent-degradation footprint
C02  Annual degradation persistence map, labelled None–All four
C03  Higher-persistence core vs conditional envelope map
C04  Exact persistence distribution, labelled None–All four
C05  Annual-to-quarter spatial retention / overlap
C06  Component failure decomposition when Annual diagnosis is lost
C07  Spatial decision funnel:
       Annual convergent degradation
       -> participating land systems
       -> stable participating land systems
       -> Pmin1 pixel-eligible portfolio

EXACT QUANTITATIVE OUTPUTS
--------------------------
C00_convergent_degradation_extent.csv
C00_convergent_degradation_pairwise.csv
C00_convergent_degradation_persistence.csv
C00_convergent_degradation_failure_mechanism.csv
C00_decision_funnel.csv
C00_identity_audit.csv
C00_visual_manifest.csv

IMPORTANT
---------
1. Exact statistics are calculated at full 250-m resolution on the established
   joint common domain.
2. Maps are nearest-neighbour visual overviews only and are not used to
   calculate percentages.
3. Annual is a reference observation window, not ecological truth.
4. "None" or "One" quarterly reproduction is called weakly reproduced, not wrong.
5. Pmin1 is a pixel-level eligibility scenario (no patch minimum), not an ecological
   validity threshold.

Designed for direct execution in standard Python / Spyder.
No argparse.
"""
#%%
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling

try:
    from visual_config import (
        FIG_DIR_C,
        VISUAL_INTERMEDIATE_DIR,
        OUTPUTS_ROOT,
        JOINT_COMMON_DOMAIN,
        LULC_2022_RASTER,
        WINDOWS,
        SEASONS,
        WINDOW_LABELS,
        WINDOW_SHORT_LABELS,
        PIXEL_AREA_HA,
        FORCE_REBUILD,
        configure_matplotlib,
        ensure_visual_directories,
        validate_core_visual_inputs,
        state_raster,
        trend_raster,
        performance_raster,
        load_country_boundaries,
        draw_country_boundaries,
        apply_africa_extent,
        clean_map_axis,
        despine_chart,
        save_figure,
    )
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Could not import visual_config.py. Save visual_config.py in the same "
        "folder as this script or add its folder to PYTHONPATH."
    ) from exc


# Shared primary portfolio configuration, also importable when run standalone.
import sys as _sys
from pathlib import Path as _PortfolioPath
_ProjectDir = _PortfolioPath(__file__).resolve().parents[2]
if str(_ProjectDir) not in _sys.path:
    _sys.path.insert(0, str(_ProjectDir))
from src.portfolio_config import PRIMARY_PMIN, PRIMARY_PMIN_AREA_HA

# =============================================================================
# 1. CONFIG
# =============================================================================

INTERMEDIATE_DIR = (
    VISUAL_INTERMEDIATE_DIR
    / "C_degradation_decision"
)

ECONOMIC_DIR = (
    OUTPUTS_ROOT
    / "economic"
)

STABLE_ECONOMIC_LULC = (
    ECONOMIC_DIR
    / "06_stable_economic_lulc.tif"
)

ELIGIBLE_ANNUAL_PREPATCH = (
    ECONOMIC_DIR
    / "07_eligible_STP_Annual.tif"
)

ELIGIBLE_ANNUAL_PRIMARY = (
    ECONOMIC_DIR
    / f"08_eligible_STP_Annual_Pmin{PRIMARY_PMIN}.tif"
)

MAP_MAX_DIM = 1600
SHOW_FIGURES = False
PROGRESS_EVERY_BLOCKS = 250

STATE_POOR = 1
TREND_SUPPORTED_DECLINE = 1
PERFORMANCE_LOSS_CODES = (1, 2)

SELECTED_LULC = {
    1: "Cropland",
    4: "Tree cover",
    5: "Shrubland",
    6: "Grassland",
}

CORE_MIN_Q = 3

# Reader-facing persistence labels.
# Bare q-codes (0,1,2,3,4) are retained internally for computation only.
PERSISTENCE_TICK_LABELS = [
    "None",
    "One",
    "Two",
    "Three",
    "All four",
]

PERSISTENCE_LONG_LABELS = {
    0: "None of the quarters",
    1: "One quarter",
    2: "Two quarters",
    3: "Three quarters",
    4: "All four quarters",
}

FAILURE_LABELS = {
    1: "State only",
    2: "Trend only",
    3: "State + Trend",
    4: "Performance only",
    5: "State + Performance",
    6: "Trend + Performance",
    7: "State + Trend + Performance",
}

CSV_PATHS = {
    "extent": (
        INTERMEDIATE_DIR
        / "C00_convergent_degradation_extent.csv"
    ),
    "pairwise": (
        INTERMEDIATE_DIR
        / "C00_convergent_degradation_pairwise.csv"
    ),
    "persistence": (
        INTERMEDIATE_DIR
        / "C00_convergent_degradation_persistence.csv"
    ),
    "failure": (
        INTERMEDIATE_DIR
        / "C00_convergent_degradation_failure_mechanism.csv"
    ),
    "funnel": (
        INTERMEDIATE_DIR
        / "C00_decision_funnel.csv"
    ),
    "audit": (
        INTERMEDIATE_DIR
        / "C00_identity_audit.csv"
    ),
}


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def figure_done(fig):
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def safe_pct(num, den):
    if den == 0:
        return np.nan
    return 100.0 * num / den


def safe_frac(num, den):
    if den == 0:
        return np.nan
    return num / den


def fmt_elapsed(start):
    sec = time.perf_counter() - start

    if sec < 60:
        return f"{sec:.1f}s"

    return f"{sec / 60:.1f} min"


def same_grid(a, b):
    return (
        a.width == b.width
        and a.height == b.height
        and a.crs == b.crs
        and a.transform == b.transform
        and a.count == 1
        and b.count == 1
    )


def focal_degradation(
    state,
    trend,
    performance,
    common,
):
    return (
        common
        & (
            state
            == STATE_POOR
        )
        & (
            trend
            == TREND_SUPPORTED_DECLINE
        )
        & np.isin(
            performance,
            PERFORMANCE_LOSS_CODES,
        )
    )


def validate_decision_inputs():
    required = [
        JOINT_COMMON_DOMAIN,
        LULC_2022_RASTER,
        STABLE_ECONOMIC_LULC,
        ELIGIBLE_ANNUAL_PREPATCH,
        ELIGIBLE_ANNUAL_PRIMARY,
    ]

    for w in WINDOWS:
        required.extend([
            state_raster(w),
            trend_raster(w),
            performance_raster(w),
        ])

    missing = [
        p
        for p in required
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing Chapter-C input(s):\n"
            + "\n".join(
                f"  - {p}"
                for p in missing
            )
        )


# =============================================================================
# 3. EXACT FULL-RESOLUTION SUMMARIES
# =============================================================================

def build_exact_summaries():
    """
    One full-resolution blockwise pass across the joint common domain.

    This produces exact:
        - focal extent by observation window
        - Annual-season overlap metrics
        - q0–q4 persistence among Annual focal pixels
        - component failure mechanism
        - Annual restoration-decision attrition funnel

    Results are cached and reused unless FORCE_REBUILD=True.
    """
    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_exists = all(
        p.exists()
        for p in CSV_PATHS.values()
    )

    if cache_exists and not FORCE_REBUILD:
        print(
            "[C00] Using cached exact full-resolution summaries."
        )

        return {
            key: pd.read_csv(path)
            for key, path in CSV_PATHS.items()
        }

    print(
        "[C00] Building exact full-resolution degradation-to-decision summaries..."
    )

    t0 = time.perf_counter()

    domain_pixels = 0

    focal_counts = {
        w: 0
        for w in WINDOWS
    }

    overlaps = {
        s: 0
        for s in SEASONS
    }

    q_counts = {
        q: 0
        for q in range(
            5
        )
    }

    outside_annual_q3plus = 0
    outside_annual_q4 = 0

    failure_counts = {
        s: defaultdict(int)
        for s in SEASONS
    }

    annual_component_retention = {
        s: {
            "State": 0,
            "Trend": 0,
            "Performance": 0,
            "Joint": 0,
        }
        for s in SEASONS
    }

    funnel_counts = {
        "Annual convergent degradation": 0,
        "Participating LULCs": 0,
        "Stable participating LULCs": 0,
        "Script 07 pre-patch eligible": 0,
        "Pmin1 pixel eligible": 0,
    }

    selected_codes = list(
        SELECTED_LULC
    )

    with ExitStack() as stack:

        common_src = stack.enter_context(
            rasterio.open(
                JOINT_COMMON_DOMAIN
            )
        )

        lulc_src = stack.enter_context(
            rasterio.open(
                LULC_2022_RASTER
            )
        )

        stable_src = stack.enter_context(
            rasterio.open(
                STABLE_ECONOMIC_LULC
            )
        )

        prepatch_src = stack.enter_context(
            rasterio.open(
                ELIGIBLE_ANNUAL_PREPATCH
            )
        )

        primary_src = stack.enter_context(
            rasterio.open(
                ELIGIBLE_ANNUAL_PRIMARY
            )
        )

        srcs = {
            "State": {
                w: stack.enter_context(
                    rasterio.open(
                        state_raster(w)
                    )
                )
                for w in WINDOWS
            },
            "Trend": {
                w: stack.enter_context(
                    rasterio.open(
                        trend_raster(w)
                    )
                )
                for w in WINDOWS
            },
            "Performance": {
                w: stack.enter_context(
                    rasterio.open(
                        performance_raster(w)
                    )
                )
                for w in WINDOWS
            },
        }

        ref = srcs[
            "Trend"
        ][
            "Annual"
        ]

        for name, ds in [
            (
                "joint common domain",
                common_src,
            ),
            (
                "2022 LULC",
                lulc_src,
            ),
            (
                "stable economic LULC",
                stable_src,
            ),
            (
                "Script 07 pre-patch eligibility",
                prepatch_src,
            ),
            (
                "Pmin1 pixel eligibility",
                primary_src,
            ),
        ]:
            if not same_grid(
                ref,
                ds,
            ):
                raise ValueError(
                    f"Grid mismatch: {name}"
                )

        for metric in srcs:
            for w in WINDOWS:
                if not same_grid(
                    ref,
                    srcs[
                        metric
                    ][w],
                ):
                    raise ValueError(
                        f"Grid mismatch: {metric} {w}"
                    )

        blocks = list(
            ref.block_windows(1)
        )

        n_blocks = len(
            blocks
        )

        for i, (_, win) in enumerate(
            blocks,
            start=1,
        ):

            common = (
                common_src.read(
                    1,
                    window=win,
                )
                > 0
            )

            n_common = int(
                common.sum()
            )

            if n_common == 0:
                continue

            domain_pixels += n_common

            state = {
                w: srcs[
                    "State"
                ][w].read(
                    1,
                    window=win,
                )
                for w in WINDOWS
            }

            trend = {
                w: srcs[
                    "Trend"
                ][w].read(
                    1,
                    window=win,
                )
                for w in WINDOWS
            }

            performance = {
                w: srcs[
                    "Performance"
                ][w].read(
                    1,
                    window=win,
                )
                for w in WINDOWS
            }

            focal = {
                w: focal_degradation(
                    state[
                        w
                    ],
                    trend[
                        w
                    ],
                    performance[
                        w
                    ],
                    common,
                )
                for w in WINDOWS
            }

            for w in WINDOWS:
                focal_counts[
                    w
                ] += int(
                    focal[
                        w
                    ].sum()
                )

            annual = focal[
                "Annual"
            ]

            # -------------------------------------------------------------
            # Pairwise overlap + component retention + failure mechanism.
            # -------------------------------------------------------------
            for season in SEASONS:

                seasonal = focal[
                    season
                ]

                overlap = (
                    annual
                    & seasonal
                )

                n_overlap = int(
                    overlap.sum()
                )

                overlaps[
                    season
                ] += n_overlap

                state_ok = (
                    annual
                    & (
                        state[
                            season
                        ]
                        == STATE_POOR
                    )
                )

                trend_ok = (
                    annual
                    & (
                        trend[
                            season
                        ]
                        == TREND_SUPPORTED_DECLINE
                    )
                )

                performance_ok = (
                    annual
                    & np.isin(
                        performance[
                            season
                        ],
                        PERFORMANCE_LOSS_CODES,
                    )
                )

                annual_component_retention[
                    season
                ][
                    "State"
                ] += int(
                    state_ok.sum()
                )

                annual_component_retention[
                    season
                ][
                    "Trend"
                ] += int(
                    trend_ok.sum()
                )

                annual_component_retention[
                    season
                ][
                    "Performance"
                ] += int(
                    performance_ok.sum()
                )

                annual_component_retention[
                    season
                ][
                    "Joint"
                ] += n_overlap

                lost = (
                    annual
                    & ~seasonal
                )

                if lost.any():

                    fail_state = (
                        lost
                        & ~(
                            state[
                                season
                            ]
                            == STATE_POOR
                        )
                    )

                    fail_trend = (
                        lost
                        & ~(
                            trend[
                                season
                            ]
                            == TREND_SUPPORTED_DECLINE
                        )
                    )

                    fail_performance = (
                        lost
                        & ~np.isin(
                            performance[
                                season
                            ],
                            PERFORMANCE_LOSS_CODES,
                        )
                    )

                    # bit 1 = State failed
                    # bit 2 = Trend failed
                    # bit 4 = Performance failed
                    code = np.zeros(
                        common.shape,
                        dtype=np.uint8,
                    )

                    code[
                        fail_state
                    ] += 1

                    code[
                        fail_trend
                    ] += 2

                    code[
                        fail_performance
                    ] += 4

                    vals, cnts = np.unique(
                        code[
                            lost
                        ],
                        return_counts=True,
                    )

                    for value, count in zip(
                        vals,
                        cnts,
                    ):

                        value = int(
                            value
                        )

                        if value == 0:
                            continue

                        failure_counts[
                            season
                        ][value] += int(
                            count
                        )

            # -------------------------------------------------------------
            # q0–q4 persistence.
            # -------------------------------------------------------------
            q = np.zeros(
                common.shape,
                dtype=np.uint8,
            )

            for season in SEASONS:
                q += focal[
                    season
                ].astype(
                    np.uint8
                )

            for q_value in range(
                5
            ):
                q_counts[
                    q_value
                ] += int(
                    (
                        annual
                        & (
                            q
                            == q_value
                        )
                    ).sum()
                )

            outside_annual_q3plus += int(
                (
                    common
                    & ~annual
                    & (
                        q
                        >= 3
                    )
                ).sum()
            )

            outside_annual_q4 += int(
                (
                    common
                    & ~annual
                    & (
                        q
                        == 4
                    )
                ).sum()
            )

            # -------------------------------------------------------------
            # Annual decision funnel.
            # -------------------------------------------------------------
            lulc = lulc_src.read(
                1,
                window=win,
            )

            stable = stable_src.read(
                1,
                window=win,
            )

            prepatch = prepatch_src.read(
                1,
                window=win,
            )

            pmin10 = primary_src.read(
                1,
                window=win,
            )

            participating = (
                annual
                & np.isin(
                    lulc,
                    selected_codes,
                )
            )

            stable_participating = (
                annual
                & np.isin(
                    stable,
                    selected_codes,
                )
            )

            prepatch_eligible = (
                np.isin(
                    prepatch,
                    selected_codes,
                )
            )

            pmin10_eligible = (
                np.isin(
                    pmin10,
                    selected_codes,
                )
            )

            funnel_counts[
                "Annual convergent degradation"
            ] += int(
                annual.sum()
            )

            funnel_counts[
                "Participating LULCs"
            ] += int(
                participating.sum()
            )

            funnel_counts[
                "Stable participating LULCs"
            ] += int(
                stable_participating.sum()
            )

            funnel_counts[
                "Script 07 pre-patch eligible"
            ] += int(
                prepatch_eligible.sum()
            )

            funnel_counts[
                "Pmin1 pixel eligible"
            ] += int(
                pmin10_eligible.sum()
            )

            if (
                i % PROGRESS_EVERY_BLOCKS
                == 0
                or i == n_blocks
            ):
                print(
                    f"  blocks {i:,}/{n_blocks:,} | "
                    f"domain={domain_pixels:,} px | "
                    f"elapsed={fmt_elapsed(t0)}"
                )

    # =========================================================================
    # Extent table.
    # =========================================================================

    extent_rows = []

    annual_n = focal_counts[
        "Annual"
    ]

    for w in WINDOWS:

        n = focal_counts[
            w
        ]

        extent_rows.append({
            "window": w,
            "window_label": (
                WINDOW_LABELS[
                    w
                ]
            ),
            "pixels": n,
            "area_ha": (
                n
                * PIXEL_AREA_HA
            ),
            "pct_joint_common_domain": safe_pct(
                n,
                domain_pixels,
            ),
            "change_vs_Annual_pixels": (
                n
                - annual_n
            ),
            "change_vs_Annual_area_ha": (
                (
                    n
                    - annual_n
                )
                * PIXEL_AREA_HA
            ),
            "change_vs_Annual_pp": (
                safe_pct(
                    n,
                    domain_pixels,
                )
                - safe_pct(
                    annual_n,
                    domain_pixels,
                )
            ),
            "relative_change_vs_Annual_pct": safe_pct(
                n
                - annual_n,
                annual_n,
            ),
        })

    extent_df = pd.DataFrame(
        extent_rows
    )

    # =========================================================================
    # Pairwise table.
    # =========================================================================

    pairwise_rows = []

    for season in SEASONS:

        season_n = focal_counts[
            season
        ]

        overlap = overlaps[
            season
        ]

        union = (
            annual_n
            + season_n
            - overlap
        )

        lost = (
            annual_n
            - overlap
        )

        gained = (
            season_n
            - overlap
        )

        gross_reallocation = (
            lost
            + gained
        )

        extent_difference = abs(
            season_n
            - annual_n
        )

        hidden_reallocation_pct = (
            np.nan
            if gross_reallocation == 0
            else (
                100.0
                * (
                    gross_reallocation
                    - extent_difference
                )
                / gross_reallocation
            )
        )

        row = {
            "season": season,
            "season_label": (
                WINDOW_LABELS[
                    season
                ]
            ),
            "annual_pixels": annual_n,
            "season_pixels": season_n,
            "overlap_pixels": overlap,
            "annual_retention_pct": safe_pct(
                overlap,
                annual_n,
            ),
            "season_overlap_pct": safe_pct(
                overlap,
                season_n,
            ),
            "jaccard": safe_frac(
                overlap,
                union,
            ),
            "dice": safe_frac(
                2
                * overlap,
                annual_n
                + season_n,
            ),
            "lost_Annual_pixels": lost,
            "season_only_pixels": gained,
            "gross_reallocation_pixels": (
                gross_reallocation
            ),
            "hidden_reallocation_pct": (
                hidden_reallocation_pct
            ),
        }

        for component in [
            "State",
            "Trend",
            "Performance",
            "Joint",
        ]:
            row[
                f"{component}_retention_pct"
            ] = safe_pct(
                annual_component_retention[
                    season
                ][component],
                annual_n,
            )

        pairwise_rows.append(
            row
        )

    pairwise_df = pd.DataFrame(
        pairwise_rows
    )

    # =========================================================================
    # Persistence table.
    # =========================================================================

    persistence_rows = []

    for q_value in range(
        5
    ):

        n = q_counts[
            q_value
        ]

        persistence_rows.append({
            "persistence_type": (
                "Annual_focal_q_distribution"
            ),
            "q_quarters_reproduced": q_value,
            "pixels": n,
            "area_ha": (
                n
                * PIXEL_AREA_HA
            ),
            "pct_of_Annual_focal": safe_pct(
                n,
                annual_n,
            ),
            "pct_joint_common_domain": safe_pct(
                n,
                domain_pixels,
            ),
        })

    q3plus = (
        q_counts[
            3
        ]
        + q_counts[
            4
        ]
    )

    persistence_rows.extend([
        {
            "persistence_type": "Annual_focal_q3plus",
            "q_quarters_reproduced": "3_or_4",
            "pixels": q3plus,
            "area_ha": (
                q3plus
                * PIXEL_AREA_HA
            ),
            "pct_of_Annual_focal": safe_pct(
                q3plus,
                annual_n,
            ),
            "pct_joint_common_domain": safe_pct(
                q3plus,
                domain_pixels,
            ),
        },
        {
            "persistence_type": "Outside_Annual_q3plus",
            "q_quarters_reproduced": "3_or_4",
            "pixels": outside_annual_q3plus,
            "area_ha": (
                outside_annual_q3plus
                * PIXEL_AREA_HA
            ),
            "pct_of_Annual_focal": safe_pct(
                outside_annual_q3plus,
                annual_n,
            ),
            "pct_joint_common_domain": safe_pct(
                outside_annual_q3plus,
                domain_pixels,
            ),
        },
        {
            "persistence_type": "Outside_Annual_q4",
            "q_quarters_reproduced": 4,
            "pixels": outside_annual_q4,
            "area_ha": (
                outside_annual_q4
                * PIXEL_AREA_HA
            ),
            "pct_of_Annual_focal": safe_pct(
                outside_annual_q4,
                annual_n,
            ),
            "pct_joint_common_domain": safe_pct(
                outside_annual_q4,
                domain_pixels,
            ),
        },
    ])

    persistence_df = pd.DataFrame(
        persistence_rows
    )

    # =========================================================================
    # Failure mechanism.
    # =========================================================================

    failure_rows = []

    for season in SEASONS:

        total_lost = sum(
            failure_counts[
                season
            ].values()
        )

        for code in range(
            1,
            8,
        ):

            n = int(
                failure_counts[
                    season
                ].get(
                    code,
                    0,
                )
            )

            failure_rows.append({
                "season": season,
                "season_label": (
                    WINDOW_LABELS[
                        season
                    ]
                ),
                "failure_code": code,
                "failure_pattern": (
                    FAILURE_LABELS[
                        code
                    ]
                ),
                "pixels": n,
                "area_ha": (
                    n
                    * PIXEL_AREA_HA
                ),
                "pct_of_lost_Annual_focal": safe_pct(
                    n,
                    total_lost,
                ),
            })

    failure_df = pd.DataFrame(
        failure_rows
    )

    # =========================================================================
    # Decision funnel.
    # =========================================================================

    stage_order = [
        "Annual convergent degradation",
        "Participating LULCs",
        "Stable participating LULCs",
        "Script 07 pre-patch eligible",
        "Pmin1 pixel eligible",
    ]

    funnel_rows = []

    for order, stage in enumerate(
        stage_order,
        start=1,
    ):

        n = int(
            funnel_counts[
                stage
            ]
        )

        funnel_rows.append({
            "stage_order": order,
            "stage": stage,
            "pixels": n,
            "area_ha": (
                n
                * PIXEL_AREA_HA
            ),
            "area_mha": (
                n
                * PIXEL_AREA_HA
                / 1_000_000
            ),
            "pct_of_Annual_convergent_degradation": safe_pct(
                n,
                funnel_counts[
                    "Annual convergent degradation"
                ],
            ),
        })

    funnel_df = pd.DataFrame(
        funnel_rows
    )

    # =========================================================================
    # Audits.
    # =========================================================================

    audit_rows = []

    q_sum = sum(
        q_counts.values()
    )

    audit_rows.append({
        "audit": (
            "q0_q4_distribution_sums_to_Annual_focal"
        ),
        "error_value": (
            q_sum
            - annual_n
        ),
        "tolerance": 0,
        "pass": (
            q_sum
            == annual_n
        ),
    })

    for season in SEASONS:

        overlap = overlaps[
            season
        ]

        audit_rows.append({
            "audit": (
                f"{season}_overlap_not_greater_than_marginals"
            ),
            "error_value": (
                0
                if (
                    overlap
                    <= annual_n
                    and overlap
                    <= focal_counts[
                        season
                    ]
                )
                else 1
            ),
            "tolerance": 0,
            "pass": (
                overlap
                <= annual_n
                and overlap
                <= focal_counts[
                    season
                ]
            ),
        })

        expected_lost = (
            annual_n
            - overlap
        )

        observed_failure = sum(
            failure_counts[
                season
            ].values()
        )

        audit_rows.append({
            "audit": (
                f"{season}_failure_patterns_sum_to_lost_Annual_focal"
            ),
            "error_value": (
                observed_failure
                - expected_lost
            ),
            "tolerance": 0,
            "pass": (
                observed_failure
                == expected_lost
            ),
        })

    # Script 07 pre-patch raster should reproduce the stable participating
    # LULC stage exactly.
    stable_n = funnel_counts[
        "Stable participating LULCs"
    ]

    prepatch_n = funnel_counts[
        "Script 07 pre-patch eligible"
    ]

    audit_rows.append({
        "audit": (
            "Script07_prepatch_equals_stable_participating_stage"
        ),
        "error_value": (
            prepatch_n
            - stable_n
        ),
        "tolerance": 0,
        "pass": (
            prepatch_n
            == stable_n
        ),
    })

    # Pmin1 must be a subset by count of pre-patch eligibility.
    pmin10_n = funnel_counts[
        "Pmin1 pixel eligible"
    ]

    audit_rows.append({
        "audit": (
            "Pmin1_not_greater_than_prepatch"
        ),
        "error_value": (
            max(
                0,
                pmin10_n
                - prepatch_n,
            )
        ),
        "tolerance": 0,
        "pass": (
            pmin10_n
            <= prepatch_n
        ),
    })

    audit_df = pd.DataFrame(
        audit_rows
    )

    # Save before potential failure.
    extent_df.to_csv(
        CSV_PATHS[
            "extent"
        ],
        index=False,
    )

    pairwise_df.to_csv(
        CSV_PATHS[
            "pairwise"
        ],
        index=False,
    )

    persistence_df.to_csv(
        CSV_PATHS[
            "persistence"
        ],
        index=False,
    )

    failure_df.to_csv(
        CSV_PATHS[
            "failure"
        ],
        index=False,
    )

    funnel_df.to_csv(
        CSV_PATHS[
            "funnel"
        ],
        index=False,
    )

    audit_df.to_csv(
        CSV_PATHS[
            "audit"
        ],
        index=False,
    )

    failed = audit_df.loc[
        ~audit_df[
            "pass"
        ]
    ]

    if not failed.empty:
        raise RuntimeError(
            "Chapter-C exact-summary audit failure:\n"
            + failed.to_string(
                index=False
            )
        )

    print(
        f"[C00] Exact summaries complete | "
        f"elapsed={fmt_elapsed(t0)}"
    )

    return {
        "extent": extent_df,
        "pairwise": pairwise_df,
        "persistence": persistence_df,
        "failure": failure_df,
        "funnel": funnel_df,
        "audit": audit_df,
    }


# =============================================================================
# 4. OVERVIEW MAP HELPERS
# =============================================================================

def overview_shape(src):
    scale = max(
        src.width,
        src.height,
    ) / MAP_MAX_DIM

    if scale <= 1:
        return (
            src.height,
            src.width,
        )

    return (
        max(
            1,
            int(
                round(
                    src.height
                    / scale
                )
            ),
        ),
        max(
            1,
            int(
                round(
                    src.width
                    / scale
                )
            ),
        ),
    )


def common_overview_shape():
    with rasterio.open(
        JOINT_COMMON_DOMAIN
    ) as src:
        return overview_shape(
            src
        )


def read_overview(
    path,
    shape,
):
    with rasterio.open(
        path
    ) as src:

        arr = src.read(
            1,
            out_shape=shape,
            resampling=Resampling.nearest,
        )

        return (
            arr,
            src.bounds,
            src.crs,
        )


def imshow_extent(
    bounds,
):
    return (
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
    )


def load_degradation_overviews():
    shape = common_overview_shape()

    common, bounds, crs = read_overview(
        JOINT_COMMON_DOMAIN,
        shape,
    )

    common = (
        common
        > 0
    )

    state = {}
    trend = {}
    performance = {}

    for w in WINDOWS:

        state[
            w
        ], _, _ = read_overview(
            state_raster(
                w
            ),
            shape,
        )

        trend[
            w
        ], _, _ = read_overview(
            trend_raster(
                w
            ),
            shape,
        )

        performance[
            w
        ], _, _ = read_overview(
            performance_raster(
                w
            ),
            shape,
        )

    focal = {
        w: focal_degradation(
            state[
                w
            ],
            trend[
                w
            ],
            performance[
                w
            ],
            common,
        )
        for w in WINDOWS
    }

    q = np.zeros(
        shape,
        dtype=np.uint8,
    )

    for season in SEASONS:

        q += focal[
            season
        ].astype(
            np.uint8
        )

    lulc, _, _ = read_overview(
        LULC_2022_RASTER,
        shape,
    )

    stable, _, _ = read_overview(
        STABLE_ECONOMIC_LULC,
        shape,
    )

    pmin10, _, _ = read_overview(
        ELIGIBLE_ANNUAL_PRIMARY,
        shape,
    )

    return {
        "shape": shape,
        "common": common,
        "bounds": bounds,
        "crs": crs,
        "focal": focal,
        "q": q,
        "lulc": lulc,
        "stable": stable,
        "pmin10": pmin10,
    }


def draw_map(
    ax,
    data,
    bounds,
    countries,
    title,
    vmin=None,
    vmax=None,
    colorbar=False,
    colorbar_label=None,
    ticks=None,
    ticklabels=None,
):
    image = ax.imshow(
        data,
        extent=imshow_extent(
            bounds
        ),
        origin="upper",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    draw_country_boundaries(
        ax,
        countries,
    )

    apply_africa_extent(
        ax,
        countries,
    )

    clean_map_axis(
        ax
    )

    ax.set_title(
        title
    )

    if colorbar:

        cb = ax.figure.colorbar(
            image,
            ax=ax,
            fraction=0.035,
            pad=0.02,
            ticks=ticks,
        )

        if colorbar_label:
            cb.set_label(
                colorbar_label
            )

        if ticklabels is not None:
            cb.ax.set_yticklabels(
                ticklabels
            )

    return image


# =============================================================================
# 5. C01 — ANNUAL FOOTPRINT
# =============================================================================

def plot_C01_annual_footprint(
    visual,
):
    print(
        "[C01] Annual convergent-degradation footprint..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "focal"
    ][
        "Annual"
    ]

    data = np.full(
        visual[
            "shape"
        ],
        np.nan,
        dtype=np.float32,
    )

    data[
        annual
    ] = 1.0

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_map(
        ax=ax,
        data=data,
        bounds=visual[
            "bounds"
        ],
        countries=countries,
        title=(
            "Annual convergent-degradation diagnosis\n"
            "(Poor State + supported decline + Performance loss)"
        ),
        vmin=0,
        vmax=1,
    )

    save_figure(
        fig,
        "C01_Annual_convergent_degradation_footprint",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 6. C02 — q0–q4 PERSISTENCE MAP
# =============================================================================

def plot_C02_q_map(
    visual,
):
    print(
        "[C02] Degradation persistence map (None–All four)..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "focal"
    ][
        "Annual"
    ]

    data = visual[
        "q"
    ].astype(
        np.float32
    )

    data[
        ~annual
    ] = np.nan

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_map(
        ax=ax,
        data=data,
        bounds=visual[
            "bounds"
        ],
        countries=countries,
        title=(
            "Annual convergent degradation reproduced "
            "across quarterly representations"
        ),
        vmin=0,
        vmax=4,
        colorbar=True,
        colorbar_label=(
            "Quarterly windows reproducing the Annual diagnosis"
        ),
        ticks=[
            0,
            1,
            2,
            3,
            4,
        ],
        ticklabels=PERSISTENCE_TICK_LABELS,
    )

    save_figure(
        fig,
        "C02_convergent_degradation_q0_q4_persistence_map",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 7. C03 — CORE / CONDITIONAL ENVELOPE
# =============================================================================

def plot_C03_core_envelope(
    visual,
):
    print(
        "[C03] Persistent core vs conditional envelope..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "focal"
    ][
        "Annual"
    ]

    q = visual[
        "q"
    ]

    grouped = np.full(
        visual[
            "shape"
        ],
        np.nan,
        dtype=np.float32,
    )

    grouped[
        annual
        & (
            q
            <= 1
        )
    ] = 1

    grouped[
        annual
        & (
            q
            == 2
        )
    ] = 2

    grouped[
        annual
        & (
            q
            >= CORE_MIN_Q
        )
    ] = 3

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_map(
        ax=ax,
        data=grouped,
        bounds=visual[
            "bounds"
        ],
        countries=countries,
        title=(
            "Annual convergent-degradation footprint:\n"
            "higher-persistence locations and observation-window-dependent envelope"
        ),
        vmin=1,
        vmax=3,
        colorbar=True,
        ticks=[
            1,
            2,
            3,
        ],
        ticklabels=[
            "Weakly reproduced\n(None or one)",
            "Conditional\n(Two)",
            "Higher persistence\n(Three or all four)",
        ],
    )

    save_figure(
        fig,
        "C03_degradation_core_conditional_envelope_map",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 8. C04 — EXACT PERSISTENCE DISTRIBUTION
# =============================================================================

def plot_C04_persistence_distribution(
    persistence_df,
):
    print(
        "[C04] Exact degradation persistence distribution (None–All four)..."
    )

    sub = persistence_df.loc[
        persistence_df[
            "persistence_type"
        ]
        == "Annual_focal_q_distribution"
    ].copy()

    sub[
        "q_quarters_reproduced"
    ] = pd.to_numeric(
        sub[
            "q_quarters_reproduced"
        ]
    ).astype(int)

    sub = sub.sort_values(
        "q_quarters_reproduced"
    )

    q = sub[
        "q_quarters_reproduced"
    ].to_numpy()

    pct = sub[
        "pct_of_Annual_focal"
    ].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.bar(
        q,
        pct,
    )

    ax.set_xticks([
        0,
        1,
        2,
        3,
        4,
    ])

    ax.set_xticklabels(
        PERSISTENCE_TICK_LABELS
    )

    ax.set_xlabel(
        "Quarterly windows reproducing the Annual convergent-degradation diagnosis"
    )

    ax.set_ylabel(
        "Share of Annual convergent-degradation footprint (%)"
    )

    ax.set_title(
        "Annual convergent degradation shows graded reproduction across quarterly windows"
    )

    for x, value in zip(
        q,
        pct,
    ):

        ax.text(
            x,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "C04_degradation_q0_q4_persistence_distribution",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 9. C05 — PAIRWISE RETENTION
# =============================================================================

def plot_C05_pairwise_retention(
    pairwise_df,
):
    print(
        "[C05] Annual-to-quarter degradation retention..."
    )

    order = {
        s: i
        for i, s in enumerate(
            SEASONS
        )
    }

    df = pairwise_df.copy()

    df[
        "order"
    ] = df[
        "season"
    ].map(
        order
    )

    df = df.sort_values(
        "order"
    )

    x = np.arange(
        len(
            df
        )
    )

    retention = df[
        "annual_retention_pct"
    ].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8.5, 5.8)
    )

    ax.vlines(
        x,
        0,
        retention,
        linewidth=1.2,
    )

    ax.scatter(
        x,
        retention,
        s=80,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in df[
            "season"
        ]
    ])

    ax.set_ylabel(
        "Annual convergent-degradation footprint retained (%)"
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.set_title(
        "Only about half of the Annual convergent-degradation "
        "footprint is reproduced by each quarter"
    )

    for i, value in enumerate(
        retention
    ):

        ax.text(
            i,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "C05_degradation_pairwise_Annual_retention",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 10. C06 — COMPONENT FAILURE DECOMPOSITION
# =============================================================================

def plot_C06_failure_mechanism(
    failure_df,
):
    print(
        "[C06] Component failure decomposition..."
    )

    pivot = (
        failure_df.pivot(
            index="season",
            columns="failure_pattern",
            values="pct_of_lost_Annual_focal",
        )
        .reindex(
            SEASONS
        )
        .fillna(
            0
        )
    )

    category_order = [
        "State only",
        "Trend only",
        "Performance only",
        "State + Trend",
        "State + Performance",
        "Trend + Performance",
        "State + Trend + Performance",
    ]

    for col in category_order:
        if col not in pivot.columns:
            pivot[
                col
            ] = 0.0

    pivot = pivot[
        category_order
    ]

    fig, ax = plt.subplots(
        figsize=(10.5, 6.5)
    )

    x = np.arange(
        len(
            pivot
        )
    )

    bottom = np.zeros(
        len(
            pivot
        )
    )

    for category in category_order:

        values = pivot[
            category
        ].to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            label=category,
        )

        bottom += values

    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        WINDOW_LABELS[
            s
        ]
        for s in pivot.index
    ])

    ax.set_ylabel(
        "Share of lost Annual diagnosis (%)"
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.set_title(
        "Loss of joint degradation diagnosis arises from "
        "different component failures across quarters"
    )

    ax.legend(
        frameon=False,
        bbox_to_anchor=(
            1.02,
            1,
        ),
        loc="upper left",
    )

    despine_chart(
        ax
    )

    save_figure(
        fig,
        "C06_degradation_component_failure_decomposition",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 11. C07 — SPATIAL DECISION FUNNEL
# =============================================================================

def plot_C07_spatial_decision_funnel(
    visual,
    funnel_df,
):
    print(
        "[C07] Spatial degradation-to-decision funnel..."
    )

    countries = load_country_boundaries()

    annual = visual[
        "focal"
    ][
        "Annual"
    ]

    participating = (
        annual
        & np.isin(
            visual[
                "lulc"
            ],
            list(
                SELECTED_LULC
            ),
        )
    )

    stable_participating = (
        annual
        & np.isin(
            visual[
                "stable"
            ],
            list(
                SELECTED_LULC
            ),
        )
    )

    pmin10 = np.isin(
        visual[
            "pmin10"
        ],
        list(
            SELECTED_LULC
        ),
    )

    exact_area = (
        funnel_df.set_index(
            "stage"
        )[
            "area_mha"
        ]
        .to_dict()
    )

    stages = [
        (
            annual,
            "Annual convergent degradation",
            "Annual convergent degradation",
        ),
        (
            participating,
            "Participating land systems",
            "Participating LULCs",
        ),
        (
            stable_participating,
            "Stable participating land systems",
            "Stable participating LULCs",
        ),
        (
            pmin10,
            "Pmin1 pixel-eligible portfolio",
            "Pmin1 pixel eligible",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 7),
    )

    for ax, (
        mask,
        title,
        area_key,
    ) in zip(
        axes,
        stages,
    ):

        data = np.full(
            visual[
                "shape"
            ],
            np.nan,
            dtype=np.float32,
        )

        data[
            mask
        ] = 1

        area = exact_area.get(
            area_key,
            np.nan,
        )

        if np.isfinite(
            area
        ):
            title = (
                f"{title}\n"
                f"{area:.1f} Mha"
            )

        draw_map(
            ax=ax,
            data=data,
            bounds=visual[
                "bounds"
            ],
            countries=countries,
            title=title,
            vmin=0,
            vmax=1,
        )

    fig.suptitle(
        "How the Annual ecological diagnosis becomes the "
        "defined restoration-investment portfolio",
        fontsize=14,
    )

    save_figure(
        fig,
        "C07_spatial_degradation_to_decision_funnel",
        FIG_DIR_C,
    )

    figure_done(
        fig
    )


# =============================================================================
# 12. MANIFEST + CONSOLE SUMMARY
# =============================================================================

def write_manifest():
    rows = [
        (
            "C01",
            "Annual convergent-degradation footprint",
            "map",
        ),
        (
            "C02",
            "Annual degradation q0–q4 persistence",
            "map",
        ),
        (
            "C03",
            "Higher-persistence core vs conditional envelope",
            "map",
        ),
        (
            "C04",
            "Exact degradation persistence distribution",
            "bar",
        ),
        (
            "C05",
            "Pairwise Annual retention",
            "lollipop",
        ),
        (
            "C06",
            "Component failure decomposition",
            "stacked bar",
        ),
        (
            "C07",
            "Spatial degradation-to-decision funnel",
            "map sequence",
        ),
    ]

    df = pd.DataFrame(
        rows,
        columns=[
            "figure_id",
            "exploratory_question",
            "visual_type",
        ],
    )

    path = (
        INTERMEDIATE_DIR
        / "C00_visual_manifest.csv"
    )

    df.to_csv(
        path,
        index=False,
    )

    return path


def print_key_results(
    tables,
):
    extent = tables[
        "extent"
    ]

    pairwise = tables[
        "pairwise"
    ]

    persistence = tables[
        "persistence"
    ]

    failure = tables[
        "failure"
    ]

    funnel = tables[
        "funnel"
    ]

    annual_extent = float(
        extent.loc[
            extent[
                "window"
            ]
            == "Annual",
            "pct_joint_common_domain",
        ].iloc[
            0
        ]
    )

    q_dist = persistence.loc[
        persistence[
            "persistence_type"
        ]
        == "Annual_focal_q_distribution"
    ].copy()

    q_dist[
        "q_quarters_reproduced"
    ] = pd.to_numeric(
        q_dist[
            "q_quarters_reproduced"
        ]
    )

    q4 = float(
        q_dist.loc[
            q_dist[
                "q_quarters_reproduced"
            ]
            == 4,
            "pct_of_Annual_focal",
        ].iloc[
            0
        ]
    )

    q3plus = float(
        q_dist.loc[
            q_dist[
                "q_quarters_reproduced"
            ]
            >= 3,
            "pct_of_Annual_focal",
        ].sum()
    )

    print()
    print("=" * 108)
    print("CHAPTER C — KEY DEGRADATION-TO-DECISION RESULTS")
    print("=" * 108)

    print(
        f"Annual convergent degradation: "
        f"{annual_extent:.3f}% of joint common domain"
    )

    print(
        "Pairwise Annual retention range: "
        f"{pairwise['annual_retention_pct'].min():.2f}%–"
        f"{pairwise['annual_retention_pct'].max():.2f}%"
    )

    print(
        f"Annual diagnosis reproduced in all 4 quarters: "
        f"{q4:.2f}%"
    )

    print(
        f"Annual diagnosis reproduced in >=3 quarters: "
        f"{q3plus:.2f}%"
    )

    print()
    print("Decision funnel:")

    print(
        funnel[
            [
                "stage",
                "area_mha",
                "pct_of_Annual_convergent_degradation",
            ]
        ]
        .round(
            3
        )
        .to_string(
            index=False
        )
    )

    print()
    print("Dominant component-failure pattern by quarter:")

    idx = (
        failure.groupby(
            "season"
        )[
            "pct_of_lost_Annual_focal"
        ]
        .idxmax()
    )

    dominant = (
        failure.loc[
            idx,
            [
                "season_label",
                "failure_pattern",
                "pct_of_lost_Annual_focal",
            ],
        ]
        .sort_values(
            "season_label"
        )
    )

    print(
        dominant.round(
            2
        ).to_string(
            index=False
        )
    )

    failed = tables[
        "audit"
    ].loc[
        ~tables[
            "audit"
        ][
            "pass"
        ]
    ]

    print()
    print(
        f"Identity audits: "
        f"{len(tables['audit']) - len(failed)}/"
        f"{len(tables['audit'])} PASS"
    )

    print("=" * 108)


# =============================================================================
# 13. MAIN
# =============================================================================

def main():
    configure_matplotlib()
    ensure_visual_directories()
    validate_core_visual_inputs()
    validate_decision_inputs()

    INTERMEDIATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 108)
    print("15C — DEGRADATION-TO-DECISION EXPLORATORY VISUAL ATLAS")
    print("=" * 108)
    print(
        "Diagnosis : Poor State + supported decline + Performance loss tail"
    )
    print(
        "Boundary  : diagnostic decision rule, not causal proof of degradation"
    )
    print(
        "Decision  : selected LULCs -> stable LULC -> Pmin1 pixel eligibility"
    )
    print(
        f"Map max   : {MAP_MAX_DIM:,} pixels"
    )
    print(
        f"Figures   : {FIG_DIR_C}"
    )
    print("=" * 108)

    tables = build_exact_summaries()

    failed = tables[
        "audit"
    ].loc[
        ~tables[
            "audit"
        ][
            "pass"
        ]
    ]

    if not failed.empty:
        raise RuntimeError(
            "Chapter-C audit failure. Figures were not generated."
        )

    visual = load_degradation_overviews()

    plot_C01_annual_footprint(
        visual
    )

    plot_C02_q_map(
        visual
    )

    plot_C03_core_envelope(
        visual
    )

    plot_C04_persistence_distribution(
        tables[
            "persistence"
        ]
    )

    plot_C05_pairwise_retention(
        tables[
            "pairwise"
        ]
    )

    plot_C06_failure_mechanism(
        tables[
            "failure"
        ]
    )

    plot_C07_spatial_decision_funnel(
        visual,
        tables[
            "funnel"
        ],
    )

    manifest = write_manifest()

    print_key_results(
        tables
    )

    print()
    print("=" * 108)
    print("15C COMPLETE")
    print("=" * 108)
    print(
        f"Figures   : {FIG_DIR_C}"
    )
    print(
        f"Summaries : {INTERMEDIATE_DIR}"
    )
    print(
        f"Manifest  : {manifest}"
    )
    print(
        "STATUS    : PASS"
    )
    print()
    print(
        "Next visual chapter after review: "
        "15D financial-allocation exploration."
    )


if __name__ == "__main__":
    main()

# %%
