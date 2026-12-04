from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def pixel_area_ha_from_resolution(
    xres: float,
    yres: float,
) -> float:
    """Pixel area in hectares for a projected equal-area grid."""
    return abs(float(xres) * float(yres)) / 10000.0


def class_counts_array(
    arr: np.ndarray,
    class_codes: Sequence[int],
    domain: np.ndarray | None = None,
) -> dict[int, int]:
    """
    Exact class counts from an in-memory categorical array.

    If domain is provided, only True pixels are considered.
    """
    if domain is not None:
        if domain.shape != arr.shape:
            raise ValueError("domain shape differs from array shape")
        data = arr[domain]
    else:
        data = arr.ravel()

    return {
        int(code): int(np.count_nonzero(data == code))
        for code in class_codes
    }


def class_area_rows(
    metric: str,
    window: str,
    counts: Mapping[int, int],
    class_labels: Mapping[int, str],
    domain_pixels: int,
    pixel_area_ha: float,
    question_id: str = "Q01",
) -> list[dict]:
    """Convert class counts into long-form area/percentage evidence rows."""
    rows = []

    for class_code, pixels in counts.items():
        pixels = int(pixels)
        area_ha = pixels * pixel_area_ha
        pct = (
            pixels / domain_pixels * 100.0
            if domain_pixels > 0
            else np.nan
        )

        rows.append(
            {
                "question_id": question_id,
                "metric": metric,
                "window": window,
                "class_code": int(class_code),
                "class_label": class_labels.get(
                    int(class_code), str(class_code)
                ),
                "pixels": pixels,
                "area_ha": area_ha,
                "area_km2": area_ha / 100.0,
                "pct_of_common_domain": pct,
                "common_domain_pixels": int(domain_pixels),
                "pixel_area_ha": float(pixel_area_ha),
            }
        )

    return rows


def add_annual_differences(
    df: pd.DataFrame,
    annual_window: str = "Annual",
) -> pd.DataFrame:
    """
    Add differences from Annual within each metric × class.

    Required columns:
      metric, window, class_code, pixels, area_ha, pct_of_common_domain
    """
    required = {
        "metric",
        "window",
        "class_code",
        "pixels",
        "area_ha",
        "pct_of_common_domain",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    out = df.copy()

    annual = (
        out[out["window"] == annual_window][
            [
                "metric",
                "class_code",
                "pixels",
                "area_ha",
                "pct_of_common_domain",
            ]
        ]
        .rename(
            columns={
                "pixels": "annual_pixels",
                "area_ha": "annual_area_ha",
                "pct_of_common_domain": "annual_pct_of_common_domain",
            }
        )
    )

    if annual.duplicated(["metric", "class_code"]).any():
        raise ValueError(
            "Annual reference has duplicate metric × class rows"
        )

    out = out.merge(
        annual,
        on=["metric", "class_code"],
        how="left",
        validate="many_to_one",
    )

    out["difference_from_Annual_pixels"] = (
        out["pixels"] - out["annual_pixels"]
    )

    out["difference_from_Annual_ha"] = (
        out["area_ha"] - out["annual_area_ha"]
    )

    out["difference_from_Annual_percentage_points"] = (
        out["pct_of_common_domain"]
        - out["annual_pct_of_common_domain"]
    )

    out["relative_change_from_Annual_pct"] = np.where(
        out["annual_pixels"] > 0,
        (
            out["pixels"] - out["annual_pixels"]
        )
        / out["annual_pixels"]
        * 100.0,
        np.nan,
    )

    return out


def seasonal_variability_summary(
    area_df: pd.DataFrame,
    seasonal_windows: Sequence[str] = (
        "Jan_Mar",
        "Apr_Jun",
        "Jul_Sep",
        "Oct_Dec",
    ),
) -> pd.DataFrame:
    """
    Summarise seasonal variability of class extent for each metric × class.
    """
    d = area_df[
        area_df["window"].isin(seasonal_windows)
    ].copy()

    if d.empty:
        return pd.DataFrame()

    grouped = d.groupby(
        ["metric", "class_code", "class_label"],
        dropna=False,
    )

    out = grouped.agg(
        seasonal_min_pct=("pct_of_common_domain", "min"),
        seasonal_max_pct=("pct_of_common_domain", "max"),
        seasonal_mean_pct=("pct_of_common_domain", "mean"),
        seasonal_sd_pct=("pct_of_common_domain", "std"),
        seasonal_min_area_ha=("area_ha", "min"),
        seasonal_max_area_ha=("area_ha", "max"),
        seasonal_mean_area_ha=("area_ha", "mean"),
        seasonal_sd_area_ha=("area_ha", "std"),
    ).reset_index()

    out["seasonal_range_pp"] = (
        out["seasonal_max_pct"] - out["seasonal_min_pct"]
    )

    out["seasonal_area_range_ha"] = (
        out["seasonal_max_area_ha"]
        - out["seasonal_min_area_ha"]
    )

    return out


def check_class_partition(
    counts: Mapping[int, int],
    expected_domain_pixels: int,
) -> dict:
    """Check whether mutually exclusive class counts partition the domain."""
    total = int(sum(int(v) for v in counts.values()))
    expected = int(expected_domain_pixels)
    return {
        "counted_pixels": total,
        "expected_domain_pixels": expected,
        "difference": total - expected,
        "pass": total == expected,
    }
