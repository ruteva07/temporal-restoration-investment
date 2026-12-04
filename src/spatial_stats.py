from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def confusion_matrix_counts(
    reference: np.ndarray,
    comparison: np.ndarray,
    class_codes: Sequence[int],
    domain: np.ndarray | None = None,
) -> pd.DataFrame:
    """Exact categorical confusion matrix counts."""
    if reference.shape != comparison.shape:
        raise ValueError("reference/comparison shapes differ")

    if domain is None:
        r = reference.ravel()
        c = comparison.ravel()
    else:
        if domain.shape != reference.shape:
            raise ValueError("domain shape differs from arrays")
        r = reference[domain]
        c = comparison[domain]

    rows = []
    for ref_code in class_codes:
        for cmp_code in class_codes:
            rows.append(
                {
                    "reference_class": int(ref_code),
                    "comparison_class": int(cmp_code),
                    "pixels": int(
                        np.count_nonzero(
                            (r == ref_code) & (c == cmp_code)
                        )
                    ),
                }
            )

    return pd.DataFrame(rows)


def overall_agreement(
    reference: np.ndarray,
    comparison: np.ndarray,
    domain: np.ndarray | None = None,
) -> dict:
    """Pixel-level exact agreement and disagreement."""
    if reference.shape != comparison.shape:
        raise ValueError("reference/comparison shapes differ")

    if domain is None:
        r = reference.ravel()
        c = comparison.ravel()
    else:
        if domain.shape != reference.shape:
            raise ValueError("domain shape differs from arrays")
        r = reference[domain]
        c = comparison[domain]

    n = int(r.size)
    agree = int(np.count_nonzero(r == c))
    disagree = n - agree

    return {
        "pixels": n,
        "agree_pixels": agree,
        "disagree_pixels": disagree,
        "agreement_pct": agree / n * 100.0 if n else np.nan,
        "disagreement_pct": disagree / n * 100.0 if n else np.nan,
    }


def cohens_kappa_from_confusion(
    confusion_df: pd.DataFrame,
) -> float:
    """
    Cohen's kappa from long-form confusion counts.

    Required columns:
      reference_class, comparison_class, pixels
    """
    required = {
        "reference_class",
        "comparison_class",
        "pixels",
    }
    missing = required - set(confusion_df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    table = confusion_df.pivot_table(
        index="reference_class",
        columns="comparison_class",
        values="pixels",
        aggfunc="sum",
        fill_value=0,
    )

    all_classes = sorted(
        set(table.index) | set(table.columns)
    )
    table = table.reindex(
        index=all_classes,
        columns=all_classes,
        fill_value=0,
    )

    m = table.to_numpy(dtype=float)
    n = m.sum()

    if n == 0:
        return np.nan

    po = np.trace(m) / n
    pe = (
        m.sum(axis=1) * m.sum(axis=0)
    ).sum() / (n * n)

    if np.isclose(1.0 - pe, 0.0):
        return np.nan

    return float((po - pe) / (1.0 - pe))


def binary_overlap_metrics(
    reference_mask: np.ndarray,
    comparison_mask: np.ndarray,
    domain: np.ndarray | None = None,
) -> dict:
    """Jaccard, Dice and gain/loss counts for two Boolean masks."""
    if reference_mask.shape != comparison_mask.shape:
        raise ValueError("mask shapes differ")

    a = reference_mask.astype(bool)
    b = comparison_mask.astype(bool)

    if domain is not None:
        if domain.shape != a.shape:
            raise ValueError("domain shape differs from masks")
        a = a & domain
        b = b & domain
        domain_n = int(domain.sum())
    else:
        domain_n = int(a.size)

    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    ref_n = int(np.count_nonzero(a))
    cmp_n = int(np.count_nonzero(b))
    lost = int(np.count_nonzero(a & ~b))
    gained = int(np.count_nonzero(~a & b))

    return {
        "domain_pixels": domain_n,
        "reference_positive_pixels": ref_n,
        "comparison_positive_pixels": cmp_n,
        "intersection_pixels": intersection,
        "union_pixels": union,
        "lost_pixels": lost,
        "gained_pixels": gained,
        "jaccard": intersection / union if union else np.nan,
        "dice": (
            2.0 * intersection / (ref_n + cmp_n)
            if (ref_n + cmp_n)
            else np.nan
        ),
    }


def class_specific_overlap(
    reference: np.ndarray,
    comparison: np.ndarray,
    class_codes: Sequence[int],
    domain: np.ndarray | None = None,
    class_labels: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """Binary overlap metrics separately for each categorical class."""
    rows = []
    labels = class_labels or {}

    for code in class_codes:
        metrics = binary_overlap_metrics(
            reference == code,
            comparison == code,
            domain=domain,
        )
        rows.append(
            {
                "class_code": int(code),
                "class_label": labels.get(int(code), str(code)),
                **metrics,
            }
        )

    return pd.DataFrame(rows)
