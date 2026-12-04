#%%
from src.release_paths import workspace_path, repository_path
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

DEFAULT_OUTPUT_ROOT = Path(
    workspace_path('analysis')
)

def parse_summary_args(description):
    parser = argparse.ArgumentParser(
        description=description,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
    )
    args, unknown = parser.parse_known_args()

    if unknown:
        print("[info] Ignoring environment arguments:")
        print("       " + " ".join(str(x) for x in unknown))

    return args

def evidence_dir(output_root):
    return Path(output_root) / "outputs" / "evidence"

def require_csv(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required Q03 output not found:\n{path}"
        )

    if path.stat().st_size == 0:
        raise RuntimeError(
            f"Required Q03 output is empty:\n{path}"
        )

    return pd.read_csv(path)

def save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[write] {path}")


def main():
    args = parse_summary_args(
        "Q03b — joint STP spatial retention summary"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04b_focal_stp_spatial_retention.csv"
    )

    out = df[
        [
            "focal_class",
            "season",
            "annual_retention_pct",
            "seasonal_overlap_pct",
            "jaccard",
            "dice",
            "spatial_disagreement_pct",
            "compositional_shift_pct",
            "excess_spatial_reallocation_pct",
            "hidden_reallocation_share_pct",
            "compensation_ratio",
        ]
    ].copy()

    out["retention_rank_low_to_high"] = (
        out.groupby(
            "focal_class"
        )[
            "annual_retention_pct"
        ]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    save(
        out,
        d / "04b_Q03b_spatial_retention_summary.csv",
    )

    print("\nQ03b — SPATIAL RETENTION SUMMARY")

    print(
        out.sort_values(
            [
                "focal_class",
                "annual_retention_pct",
            ]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()

# %%
