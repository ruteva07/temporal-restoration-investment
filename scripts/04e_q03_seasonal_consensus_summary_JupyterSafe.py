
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
        "Q03e — seasonal consensus independent of Annual"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04e_seasonal_focal_stp_consensus.csv"
    )

    # Robust conversion in case CSV loads booleans as strings.
    if df["annual_focal_member"].dtype == object:
        df["annual_focal_member"] = (
            df["annual_focal_member"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(
                {
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False,
                }
            )
        )

    rows = []

    for focal, g in df.groupby(
        "focal_class",
        sort=False,
    ):

        annual = g[
            g[
                "annual_focal_member"
            ] == True
        ]

        nonannual = g[
            g[
                "annual_focal_member"
            ] == False
        ]

        rows.append(
            {
                "question_id": "Q03e",
                "focal_class": focal,

                "annual_focal_pct_domain":
                    float(
                        annual[
                            "pct_joint_domain"
                        ].sum()
                    ),

                "annual_and_all_4_seasons_pct_domain":
                    float(
                        annual.loc[
                            annual[
                                "seasonal_consensus_count"
                            ] == 4,
                            "pct_joint_domain",
                        ].sum()
                    ),

                "annual_and_at_least_3_seasons_pct_domain":
                    float(
                        annual.loc[
                            annual[
                                "seasonal_consensus_count"
                            ] >= 3,
                            "pct_joint_domain",
                        ].sum()
                    ),

                "annual_but_0_or_1_seasons_pct_domain":
                    float(
                        annual.loc[
                            annual[
                                "seasonal_consensus_count"
                            ] <= 1,
                            "pct_joint_domain",
                        ].sum()
                    ),

                "not_annual_but_at_least_3_seasons_pct_domain":
                    float(
                        nonannual.loc[
                            nonannual[
                                "seasonal_consensus_count"
                            ] >= 3,
                            "pct_joint_domain",
                        ].sum()
                    ),

                "not_annual_but_all_4_seasons_pct_domain":
                    float(
                        nonannual.loc[
                            nonannual[
                                "seasonal_consensus_count"
                            ] == 4,
                            "pct_joint_domain",
                        ].sum()
                    ),
            }
        )

    out = pd.DataFrame(rows)

    save(
        out,
        d / "04e_Q03e_consensus_summary.csv",
    )

    print("\nQ03e — ANNUAL × SEASONAL CONSENSUS CROSS-TAB")
    print(df.to_string(index=False))

    print("\nQ03e — CONDENSED CONSENSUS INTERPRETATION")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

# %%
