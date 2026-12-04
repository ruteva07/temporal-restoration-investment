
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
        "Q03d — Annual focal STP persistence summary"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04d_annual_focal_stp_persistence.csv"
    )

    rows = []

    for focal, g in df.groupby(
        "focal_class",
        sort=False,
    ):

        def pct_for(n):
            s = g.loc[
                g[
                    "seasonal_reproduction_count"
                ] == n,
                "pct_of_annual_focal",
            ]

            return float(s.iloc[0])

        rows.append(
            {
                "question_id": "Q03d",
                "focal_class": focal,
                "pct_reproduced_4_of_4":
                    pct_for(4),
                "pct_reproduced_3_or_4":
                    float(
                        g.loc[
                            g[
                                "seasonal_reproduction_count"
                            ] >= 3,
                            "pct_of_annual_focal",
                        ].sum()
                    ),
                "pct_reproduced_exactly_2":
                    pct_for(2),
                "pct_reproduced_0_or_1":
                    float(
                        g.loc[
                            g[
                                "seasonal_reproduction_count"
                            ] <= 1,
                            "pct_of_annual_focal",
                        ].sum()
                    ),
            }
        )

    out = pd.DataFrame(rows)

    save(
        out,
        d / "04d_Q03d_persistence_summary.csv",
    )

    print("\nQ03d — FULL 0–4 DISTRIBUTION")
    print(df.to_string(index=False))

    print("\nQ03d — CONDENSED PERSISTENCE")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

# %%
