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
        "Q03c — joint STP breakdown mechanism summary"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04c_focal_stp_breakdown_mechanisms.csv"
    )

    destinations = require_csv(
        d / "04c_focal_stp_destination_combinations.csv"
    )

    season_top = (
        df.sort_values(
            [
                "focal_class",
                "season",
                "pct_of_lost_annual_focal",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .groupby(
            [
                "focal_class",
                "season",
            ],
            as_index=False,
        )
        .first()
        .rename(
            columns={
                "failure_pattern":
                    "dominant_failure_pattern",
                "pct_of_lost_annual_focal":
                    "dominant_failure_share_pct",
                "pixels":
                    "dominant_failure_pixels",
            }
        )
    )

    weighted = (
        df.groupby(
            [
                "focal_class",
                "failure_pattern",
            ],
            as_index=False,
        )["pixels"]
        .sum()
    )

    weighted[
        "all_lost_pixels_across_seasons"
    ] = (
        weighted.groupby(
            "focal_class"
        )["pixels"]
        .transform("sum")
    )

    weighted[
        "share_of_all_lost_pixels_across_seasons_pct"
    ] = (
        weighted["pixels"]
        / weighted[
            "all_lost_pixels_across_seasons"
        ]
        * 100.0
    )

    # Top exact destination combinations for every focal × season.
    destination_top = (
        destinations.sort_values(
            [
                "focal_class",
                "season",
                "pct_of_lost_annual_focal",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .groupby(
            [
                "focal_class",
                "season",
            ],
            as_index=False,
        )
        .head(10)
        .reset_index(drop=True)
    )

    save(
        season_top,
        d / "04c_Q03c_dominant_failure_by_season.csv",
    )

    save(
        weighted,
        d / "04c_Q03c_failure_pattern_overall.csv",
    )

    save(
        destination_top,
        d / "04c_Q03c_top_destination_combinations.csv",
    )

    print("\nQ03c — DOMINANT FAILURE BY SEASON")

    print(
        season_top[
            [
                "focal_class",
                "season",
                "dominant_failure_pattern",
                "dominant_failure_share_pct",
            ]
        ].to_string(index=False)
    )

    print("\nQ03c — OVERALL FAILURE PATTERN")

    print(
        weighted.sort_values(
            [
                "focal_class",
                "share_of_all_lost_pixels_across_seasons_pct",
            ],
            ascending=[
                True,
                False,
            ],
        ).to_string(index=False)
    )

    print("\nQ03c — TOP DESTINATION COMBINATIONS")

    print(
        destination_top[
            [
                "focal_class",
                "season",
                "destination_joint_stp_code",
                "destination_state_code",
                "destination_trend_code",
                "destination_performance_code",
                "pct_of_lost_annual_focal",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

# %%
