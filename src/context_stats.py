from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def class_by_context_counts(
    classes: np.ndarray,
    context_ids: np.ndarray,
    class_codes: Sequence[int],
    domain: np.ndarray | None = None,
    context_labels: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """
    Count metric classes within each context ID.

    Examples of context:
      LULC class, country ID, ecoregion ID.
    """
    if classes.shape != context_ids.shape:
        raise ValueError("classes/context_ids shapes differ")

    if domain is None:
        valid = context_ids > 0
    else:
        if domain.shape != classes.shape:
            raise ValueError("domain shape differs from arrays")
        valid = domain & (context_ids > 0)

    cls = classes[valid]
    ctx = context_ids[valid]

    labels = context_labels or {}

    rows = []

    for context_id in np.unique(ctx):
        context_id_int = int(context_id)
        m = ctx == context_id
        context_total = int(np.count_nonzero(m))

        for code in class_codes:
            pixels = int(
                np.count_nonzero(
                    cls[m] == code
                )
            )
            rows.append(
                {
                    "context_id": context_id_int,
                    "context_label": labels.get(
                        context_id_int,
                        str(context_id_int),
                    ),
                    "class_code": int(code),
                    "pixels": pixels,
                    "context_domain_pixels": context_total,
                    "pct_within_context": (
                        pixels / context_total * 100.0
                        if context_total
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def change_by_context_counts(
    reference: np.ndarray,
    comparison: np.ndarray,
    context_ids: np.ndarray,
    domain: np.ndarray | None = None,
    context_labels: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """
    Agreement/disagreement between two categorical rasters by context.
    """
    if not (
        reference.shape
        == comparison.shape
        == context_ids.shape
    ):
        raise ValueError("input shapes differ")

    if domain is None:
        valid = context_ids > 0
    else:
        if domain.shape != reference.shape:
            raise ValueError("domain shape differs from arrays")
        valid = domain & (context_ids > 0)

    labels = context_labels or {}
    rows = []

    for context_id in np.unique(context_ids[valid]):
        context_id_int = int(context_id)
        m = valid & (context_ids == context_id)
        n = int(m.sum())
        agree = int(
            np.count_nonzero(
                reference[m] == comparison[m]
            )
        )
        disagree = n - agree

        rows.append(
            {
                "context_id": context_id_int,
                "context_label": labels.get(
                    context_id_int,
                    str(context_id_int),
                ),
                "pixels": n,
                "agree_pixels": agree,
                "disagree_pixels": disagree,
                "agreement_pct": (
                    agree / n * 100.0
                    if n
                    else np.nan
                ),
                "disagreement_pct": (
                    disagree / n * 100.0
                    if n
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def attach_context_labels(
    df: pd.DataFrame,
    id_column: str,
    label_mapping: Mapping[int, str],
    output_column: str = "context_label",
) -> pd.DataFrame:
    """Attach readable labels to an integer-ID table."""
    out = df.copy()
    out[output_column] = out[id_column].map(
        {
            int(k): v
            for k, v in label_mapping.items()
        }
    )
    return out
