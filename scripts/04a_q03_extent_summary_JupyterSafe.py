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
        "Q03a — joint STP extent summary"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04a_focal_stp_extent.csv"
    )

    rows = []

    for focal, g in df.groupby(
        "focal_class",
        sort=False,
    ):
        annual = g[
            g["window"] == "Annual"
        ].iloc[0]

        seasons = g[
            g["window"] != "Annual"
        ].copy()

        idx = (
            seasons[
                "difference_from_Annual_percentage_points"
            ]
            .abs()
            .idxmax()
        )

        extreme = seasons.loc[idx]

        rows.append(
            {
                "question_id": "Q03a",
                "focal_class": focal,
                "annual_pct_joint_domain":
                    annual["pct_joint_domain"],
                "annual_area_ha":
                    annual["area_ha"],
                "seasonal_min_pct":
                    seasons["pct_joint_domain"].min(),
                "seasonal_max_pct":
                    seasons["pct_joint_domain"].max(),
                "seasonal_range_pp":
                    seasons["pct_joint_domain"].max()
                    - seasons["pct_joint_domain"].min(),
                "mean_abs_seasonal_deviation_from_Annual_pp":
                    seasons[
                        "difference_from_Annual_percentage_points"
                    ].abs().mean(),
                "max_abs_seasonal_deviation_from_Annual_pp":
                    abs(
                        extreme[
                            "difference_from_Annual_percentage_points"
                        ]
                    ),
                "season_of_max_abs_deviation":
                    extreme["window"],
                "signed_change_at_max_deviation_pp":
                    extreme[
                        "difference_from_Annual_percentage_points"
                    ],
            }
        )

    out = pd.DataFrame(rows)

    save(
        out,
        d / "04a_Q03a_extent_summary.csv",
    )

    print("\nQ03a — EXTENT SUMMARY")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

# %%
