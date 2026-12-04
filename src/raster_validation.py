from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio


def raster_signature(path: Path | str) -> dict:
    """Return the core grid/data signature of a raster."""
    p = Path(path)
    with rasterio.open(p) as src:
        return {
            "path": str(p),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "crs": src.crs,
            "transform": src.transform,
            "resolution_x": float(src.res[0]),
            "resolution_y": float(src.res[1]),
            "dtype": src.dtypes[0] if src.count else None,
            "nodata": src.nodata,
        }


def validate_exact_alignment(
    reference_path: Path | str,
    paths: Iterable[Path | str],
) -> dict:
    """
    Require exact equality of width, height, CRS and affine transform.

    This function never resamples.
    """
    ref = raster_signature(reference_path)
    failures = []

    for path in paths:
        p = Path(path)
        with rasterio.open(p) as src:
            issues = []

            if src.width != ref["width"]:
                issues.append(f"width={src.width} != {ref['width']}")
            if src.height != ref["height"]:
                issues.append(f"height={src.height} != {ref['height']}")
            if src.crs != ref["crs"]:
                issues.append(f"CRS={src.crs} != {ref['crs']}")
            if src.transform != ref["transform"]:
                issues.append("affine transform differs")

            if issues:
                failures.append((p, "; ".join(issues)))

    if failures:
        details = "\n".join(
            f"{path}: {message}" for path, message in failures
        )
        raise ValueError(
            "Raster alignment validation failed:\n" + details
        )

    return ref


def validate_categorical_values(
    path: Path | str,
    allowed_values: Sequence[int],
    nodata_value: int | float | None = None,
    blockwise: bool = True,
) -> dict:
    """
    Validate that all non-NoData categorical values belong to allowed_values.

    Returns exact value counts for the values encountered.
    """
    p = Path(path)
    allowed = set(int(v) for v in allowed_values)
    counts: dict[int, int] = {}
    unexpected: dict[int, int] = {}

    with rasterio.open(p) as src:
        nodata = src.nodata if nodata_value is None else nodata_value

        iterator = (
            (window for _, window in src.block_windows(1))
            if blockwise
            else [None]
        )

        for window in iterator:
            arr = src.read(1, window=window)
            vals, ns = np.unique(arr, return_counts=True)

            for value, n in zip(vals, ns):
                value_py = value.item() if hasattr(value, "item") else value
                n = int(n)

                if nodata is not None and value_py == nodata:
                    continue

                try:
                    key = int(value_py)
                except Exception:
                    key = value_py

                counts[key] = counts.get(key, 0) + n

                if key not in allowed:
                    unexpected[key] = unexpected.get(key, 0) + n

    return {
        "path": str(p),
        "allowed_values": sorted(allowed),
        "counts": counts,
        "unexpected": unexpected,
        "pass": len(unexpected) == 0,
    }


def validate_binary_mask(
    path: Path | str,
    expected_ones: int | None = None,
) -> dict:
    """
    Reopen and fully read a binary 0/1 raster.

    This is intended as a post-close GeoTIFF validation safeguard.
    """
    p = Path(path)
    counts = {0: 0, 1: 0}
    unexpected: dict[int, int] = {}
    read_errors = []

    with rasterio.open(p) as src:
        for block_index, window in src.block_windows(1):
            try:
                arr = src.read(1, window=window)
            except Exception as exc:
                read_errors.append(
                    f"{block_index}: {type(exc).__name__}: {exc}"
                )
                continue

            vals, ns = np.unique(arr, return_counts=True)
            for value, n in zip(vals, ns):
                value = int(value)
                n = int(n)
                if value in counts:
                    counts[value] += n
                else:
                    unexpected[value] = unexpected.get(value, 0) + n

    count_match = (
        True if expected_ones is None else counts[1] == int(expected_ones)
    )

    return {
        "path": str(p),
        "readable": len(read_errors) == 0,
        "read_errors": read_errors,
        "zero_pixels": counts[0],
        "one_pixels": counts[1],
        "unexpected_values": unexpected,
        "expected_ones": expected_ones,
        "count_match": count_match,
        "pass": (
            len(read_errors) == 0
            and len(unexpected) == 0
            and count_match
        ),
    }


def alignment_audit_table(
    reference_path: Path | str,
    named_paths: Mapping[str, Path | str],
) -> pd.DataFrame:
    """Return a tabular exact-grid audit without raising."""
    ref = raster_signature(reference_path)
    rows = []

    for name, path in named_paths.items():
        p = Path(path)
        try:
            sig = raster_signature(p)
            same = (
                sig["width"] == ref["width"]
                and sig["height"] == ref["height"]
                and sig["crs"] == ref["crs"]
                and sig["transform"] == ref["transform"]
            )
            error = ""
        except Exception as exc:
            sig = {}
            same = False
            error = f"{type(exc).__name__}: {exc}"

        rows.append(
            {
                "name": name,
                "path": str(p),
                "grid_ok": same,
                "width": sig.get("width"),
                "height": sig.get("height"),
                "crs": str(sig.get("crs", "")),
                "dtype": sig.get("dtype"),
                "nodata": sig.get("nodata"),
                "error": error,
            }
        )

    return pd.DataFrame(rows)
