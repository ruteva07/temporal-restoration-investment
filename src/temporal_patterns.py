from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def seasonal_agreement_count(
    annual: np.ndarray,
    seasonal_arrays: Sequence[np.ndarray],
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """
    For each pixel, count how many seasonal windows equal the Annual class.
    """
    if not seasonal_arrays:
        raise ValueError("At least one seasonal array is required")

    shape = annual.shape
    if any(arr.shape != shape for arr in seasonal_arrays):
        raise ValueError("All arrays must have identical shape")

    stack = np.stack(
        [arr == annual for arr in seasonal_arrays],
        axis=0,
    )
    counts = stack.sum(axis=0).astype(np.uint8)

    if domain is not None:
        if domain.shape != shape:
            raise ValueError("domain shape differs from arrays")
        counts = np.where(domain, counts, 0).astype(np.uint8)

    return counts


def number_of_unique_classes(
    arrays: Sequence[np.ndarray],
    valid_classes: Sequence[int],
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """
    Number of distinct valid classes observed across supplied windows per pixel.
    """
    if not arrays:
        raise ValueError("At least one array is required")

    shape = arrays[0].shape
    if any(arr.shape != shape for arr in arrays):
        raise ValueError("All arrays must have identical shape")

    count = np.zeros(shape, dtype=np.uint8)

    for code in valid_classes:
        present = np.zeros(shape, dtype=bool)
        for arr in arrays:
            present |= arr == code
        count += present.astype(np.uint8)

    if domain is not None:
        if domain.shape != shape:
            raise ValueError("domain shape differs from arrays")
        count = np.where(domain, count, 0).astype(np.uint8)

    return count


def transition_count(
    ordered_arrays: Sequence[np.ndarray],
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """
    Count class changes between consecutive windows in the supplied order.
    """
    if len(ordered_arrays) < 2:
        raise ValueError("At least two ordered arrays are required")

    shape = ordered_arrays[0].shape
    if any(arr.shape != shape for arr in ordered_arrays):
        raise ValueError("All arrays must have identical shape")

    changes = np.zeros(shape, dtype=np.uint8)

    for first, second in zip(
        ordered_arrays[:-1],
        ordered_arrays[1:],
    ):
        changes += (first != second).astype(np.uint8)

    if domain is not None:
        if domain.shape != shape:
            raise ValueError("domain shape differs from arrays")
        changes = np.where(domain, changes, 0).astype(np.uint8)

    return changes


def persistent_same_class(
    arrays: Sequence[np.ndarray],
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """True where all supplied windows have exactly the same class."""
    if not arrays:
        raise ValueError("At least one array is required")

    shape = arrays[0].shape
    if any(arr.shape != shape for arr in arrays):
        raise ValueError("All arrays must have identical shape")

    stable = np.ones(shape, dtype=bool)
    first = arrays[0]

    for arr in arrays[1:]:
        stable &= arr == first

    if domain is not None:
        if domain.shape != shape:
            raise ValueError("domain shape differs from arrays")
        stable &= domain

    return stable


def pattern_frequency_table(
    arrays: Sequence[np.ndarray],
    window_names: Sequence[str],
    domain: np.ndarray,
) -> pd.DataFrame:
    """
    Frequency table of exact categorical sequences across windows.

    Intended for categorical rasters with a manageable number of classes.
    """
    if len(arrays) != len(window_names):
        raise ValueError("arrays/window_names lengths differ")
    if not arrays:
        return pd.DataFrame()

    shape = arrays[0].shape
    if any(arr.shape != shape for arr in arrays):
        raise ValueError("All arrays must have identical shape")
    if domain.shape != shape:
        raise ValueError("domain shape differs from arrays")

    values = np.column_stack(
        [arr[domain] for arr in arrays]
    )

    if values.size == 0:
        return pd.DataFrame()

    unique_rows, counts = np.unique(
        values,
        axis=0,
        return_counts=True,
    )

    records = []

    for row, count in zip(unique_rows, counts):
        rec = {
            window: int(value)
            for window, value in zip(window_names, row)
        }
        rec["pixels"] = int(count)
        records.append(rec)

    out = pd.DataFrame(records)
    out["pct_of_domain"] = (
        out["pixels"] / int(domain.sum()) * 100.0
    )

    return out.sort_values(
        "pixels",
        ascending=False,
    ).reset_index(drop=True)
