from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def encode_joint_scenario(
    state: np.ndarray,
    trend: np.ndarray,
    performance: np.ndarray,
    domain: np.ndarray | None = None,
    performance_base: int = 10,
    trend_base: int = 100,
) -> np.ndarray:
    """
    Encode a State × Trend × Performance combination into one integer.

    Default coding:
        scenario = state + performance*10 + trend*100

    Example:
        State=1, Performance=3, Trend=2 -> 231

    The coding is reversible and does not impose ecological interpretation.
    Outside domain, value is 0.
    """
    if not (
        state.shape
        == trend.shape
        == performance.shape
    ):
        raise ValueError("State/Trend/Performance shapes differ")

    scenario = (
        state.astype(np.int32)
        + performance.astype(np.int32) * performance_base
        + trend.astype(np.int32) * trend_base
    )

    if domain is not None:
        if domain.shape != state.shape:
            raise ValueError("domain shape differs from arrays")
        scenario = np.where(
            domain,
            scenario,
            0,
        ).astype(np.int32)

    return scenario


def decode_joint_scenario(
    code: int,
    performance_base: int = 10,
    trend_base: int = 100,
) -> tuple[int, int, int]:
    """Reverse the default joint-scenario coding."""
    code = int(code)
    trend = code // trend_base
    remainder = code % trend_base
    performance = remainder // performance_base
    state = remainder % performance_base
    return state, trend, performance


def joint_scenario_table(
    state: np.ndarray,
    trend: np.ndarray,
    performance: np.ndarray,
    domain: np.ndarray,
    pixel_area_ha: float,
    state_labels: Mapping[int, str] | None = None,
    trend_labels: Mapping[int, str] | None = None,
    performance_labels: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """
    Frequency table for observed State × Trend × Performance combinations.
    """
    if not (
        state.shape
        == trend.shape
        == performance.shape
        == domain.shape
    ):
        raise ValueError("input/domain shapes differ")

    s = state[domain]
    t = trend[domain]
    p = performance[domain]

    if s.size == 0:
        return pd.DataFrame()

    triples = np.column_stack([s, t, p])
    unique_rows, counts = np.unique(
        triples,
        axis=0,
        return_counts=True,
    )

    sl = state_labels or {}
    tl = trend_labels or {}
    pl = performance_labels or {}

    total = int(domain.sum())
    rows = []

    for (state_code, trend_code, perf_code), count in zip(
        unique_rows,
        counts,
    ):
        count = int(count)
        rows.append(
            {
                "state_code": int(state_code),
                "state_label": sl.get(
                    int(state_code),
                    str(int(state_code)),
                ),
                "trend_code": int(trend_code),
                "trend_label": tl.get(
                    int(trend_code),
                    str(int(trend_code)),
                ),
                "performance_code": int(perf_code),
                "performance_label": pl.get(
                    int(perf_code),
                    str(int(perf_code)),
                ),
                "pixels": count,
                "area_ha": count * pixel_area_ha,
                "pct_of_joint_domain": (
                    count / total * 100.0
                    if total
                    else np.nan
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("pixels", ascending=False)
        .reset_index(drop=True)
    )


def compare_joint_scenarios(
    annual_state: np.ndarray,
    annual_trend: np.ndarray,
    annual_performance: np.ndarray,
    other_state: np.ndarray,
    other_trend: np.ndarray,
    other_performance: np.ndarray,
    domain: np.ndarray,
) -> dict:
    """Exact persistence/change of the complete three-metric scenario."""
    annual = encode_joint_scenario(
        annual_state,
        annual_trend,
        annual_performance,
        domain=domain,
    )

    other = encode_joint_scenario(
        other_state,
        other_trend,
        other_performance,
        domain=domain,
    )

    a = annual[domain]
    b = other[domain]

    n = int(a.size)
    same = int(np.count_nonzero(a == b))
    changed = n - same

    return {
        "pixels": n,
        "same_joint_scenario_pixels": same,
        "changed_joint_scenario_pixels": changed,
        "same_joint_scenario_pct": (
            same / n * 100.0
            if n
            else np.nan
        ),
        "changed_joint_scenario_pct": (
            changed / n * 100.0
            if n
            else np.nan
        ),
    }
