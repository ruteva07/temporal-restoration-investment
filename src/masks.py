from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def categorical_valid(
    arr: np.ndarray,
    allowed_classes: Iterable[int],
) -> np.ndarray:
    """Boolean validity mask based on explicit categorical class codes."""
    classes = np.asarray(sorted(set(int(v) for v in allowed_classes)))
    return np.isin(arr, classes)


def positive_id_valid(
    arr: np.ndarray,
    minimum_id: int = 1,
) -> np.ndarray:
    """Valid context-ID mask; 0 is normally NoData."""
    return np.isfinite(arr) & (arr >= minimum_id)


def finite_valid(
    arr: np.ndarray,
    nodata: float | int | None = None,
) -> np.ndarray:
    """Boolean mask for finite numeric values excluding an optional NoData."""
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    return valid


def intersection(*masks: np.ndarray) -> np.ndarray:
    """Logical AND across one or more equally shaped Boolean masks."""
    if not masks:
        raise ValueError("At least one mask is required")
    shape = masks[0].shape
    if any(m.shape != shape for m in masks):
        raise ValueError("All masks must have identical shape")
    return np.logical_and.reduce(masks)


def union(*masks: np.ndarray) -> np.ndarray:
    """Logical OR across one or more equally shaped Boolean masks."""
    if not masks:
        raise ValueError("At least one mask is required")
    shape = masks[0].shape
    if any(m.shape != shape for m in masks):
        raise ValueError("All masks must have identical shape")
    return np.logical_or.reduce(masks)


def class_mask(
    arr: np.ndarray,
    class_code: int,
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask for one class, optionally restricted to a domain."""
    out = arr == class_code
    if domain is not None:
        if domain.shape != arr.shape:
            raise ValueError("domain shape differs from array shape")
        out &= domain
    return out


def any_class_mask(
    arr: np.ndarray,
    class_codes: Sequence[int],
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask for membership in any selected class."""
    out = np.isin(arr, np.asarray(class_codes))
    if domain is not None:
        if domain.shape != arr.shape:
            raise ValueError("domain shape differs from array shape")
        out &= domain
    return out


def changed_mask(
    reference: np.ndarray,
    comparison: np.ndarray,
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """Pixels whose categorical class differs between two windows."""
    if reference.shape != comparison.shape:
        raise ValueError("reference/comparison shapes differ")
    out = reference != comparison
    if domain is not None:
        if domain.shape != reference.shape:
            raise ValueError("domain shape differs from arrays")
        out &= domain
    return out


def stable_mask(
    reference: np.ndarray,
    comparison: np.ndarray,
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """Pixels whose categorical class agrees between two windows."""
    if reference.shape != comparison.shape:
        raise ValueError("reference/comparison shapes differ")
    out = reference == comparison
    if domain is not None:
        if domain.shape != reference.shape:
            raise ValueError("domain shape differs from arrays")
        out &= domain
    return out
