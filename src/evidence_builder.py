from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


CORE_EVIDENCE_COLUMNS = [
    "question_id",
    "metric",
    "analysis_level",
    "window",
    "reference_window",
    "class_code",
    "class_label",
    "statistic",
    "value",
    "unit",
    "denominator",
    "n_pixels",
    "area_ha",
    "context_type",
    "context_id",
    "context_label",
    "interpretation_flag",
    "source_table",
]


@dataclass
class EvidenceRecord:
    question_id: str
    metric: str
    analysis_level: str
    statistic: str
    value: float | int | str | None

    window: str | None = None
    reference_window: str | None = None
    class_code: int | None = None
    class_label: str | None = None
    unit: str | None = None
    denominator: str | None = None
    n_pixels: int | None = None
    area_ha: float | None = None
    context_type: str | None = None
    context_id: int | str | None = None
    context_label: str | None = None
    interpretation_flag: str | None = None
    source_table: str | None = None


class EvidenceBuilder:
    """
    Accumulate analysis results into a consistent long-form evidence database.
    """

    def __init__(self):
        self._records: list[dict] = []

    def add(self, record: EvidenceRecord | Mapping):
        if isinstance(record, EvidenceRecord):
            row = asdict(record)
        else:
            row = dict(record)

        if not row.get("question_id"):
            raise ValueError("Evidence row requires question_id")
        if not row.get("metric"):
            raise ValueError("Evidence row requires metric")
        if not row.get("analysis_level"):
            raise ValueError("Evidence row requires analysis_level")
        if not row.get("statistic"):
            raise ValueError("Evidence row requires statistic")

        self._records.append(row)
        return self

    def add_many(self, records: Iterable[EvidenceRecord | Mapping]):
        for record in records:
            self.add(record)
        return self

    def to_frame(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=CORE_EVIDENCE_COLUMNS)

        df = pd.DataFrame(self._records)

        for column in CORE_EVIDENCE_COLUMNS:
            if column not in df.columns:
                df[column] = np.nan

        remaining = [
            c for c in df.columns
            if c not in CORE_EVIDENCE_COLUMNS
        ]

        return df[
            CORE_EVIDENCE_COLUMNS + remaining
        ]

    def write_csv(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_frame()
        df.to_csv(p, index=False)
        print(f"[write] {p}")
        return p


def area_table_to_evidence(
    area_df: pd.DataFrame,
    question_id: str = "Q01",
    source_table: str = "02_area_evidence_long.csv",
) -> pd.DataFrame:
    """
    Convert a wide/long area-analysis table into atomic evidence rows.

    Each metric/window/class generates separate evidence records for:
      pixels, area_ha, pct_of_common_domain,
      difference_from_Annual_ha,
      difference_from_Annual_percentage_points,
      relative_change_from_Annual_pct
    when those columns are present.
    """
    stats = [
        ("pixels", "pixels"),
        ("area_ha", "ha"),
        ("pct_of_common_domain", "percent"),
        ("difference_from_Annual_ha", "ha"),
        (
            "difference_from_Annual_percentage_points",
            "percentage_points",
        ),
        (
            "relative_change_from_Annual_pct",
            "percent",
        ),
    ]

    rows = []

    for _, row in area_df.iterrows():
        for column, unit in stats:
            if column not in area_df.columns:
                continue

            value = row[column]

            if pd.isna(value):
                continue

            rows.append(
                {
                    "question_id": question_id,
                    "metric": row.get("metric"),
                    "analysis_level": "continental_common_domain",
                    "window": row.get("window"),
                    "reference_window": "Annual",
                    "class_code": row.get("class_code"),
                    "class_label": row.get("class_label"),
                    "statistic": column,
                    "value": value,
                    "unit": unit,
                    "denominator": (
                        "metric-specific common domain"
                        if "pct" in column
                        or "percentage" in column
                        else None
                    ),
                    "n_pixels": row.get(
                        "common_domain_pixels"
                    ),
                    "area_ha": row.get("area_ha"),
                    "context_type": None,
                    "context_id": None,
                    "context_label": None,
                    "interpretation_flag": None,
                    "source_table": source_table,
                }
            )

    return pd.DataFrame(rows)


def combine_evidence_tables(
    tables: Iterable[pd.DataFrame],
) -> pd.DataFrame:
    """Concatenate non-empty evidence tables with a stable column union."""
    parts = [
        df.copy()
        for df in tables
        if df is not None and not df.empty
    ]

    if not parts:
        return pd.DataFrame(
            columns=CORE_EVIDENCE_COLUMNS
        )

    out = pd.concat(
        parts,
        ignore_index=True,
        sort=False,
    )

    for column in CORE_EVIDENCE_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan

    return out
