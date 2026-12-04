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
        "Q03s — STP compounding synthesis"
    )

    d = evidence_dir(args.output_root)

    df = require_csv(
        d / "04f_joint_stp_compounding_synthesis.csv"
    )

    component_cols = {
        "State":
            "state_criterion_retention_pct",
        "Trend":
            "trend_criterion_retention_pct",
        "Performance":
            "performance_criterion_retention_pct",
    }

    rows = []

    for _, r in df.iterrows():

        values = {
            name: float(r[col])
            for name, col
            in component_cols.items()
        }

        weakest = min(
            values,
            key=values.get,
        )

        row = r.to_dict()

        row[
            "weakest_component"
        ] = weakest

        row[
            "weakest_component_value_pct"
        ] = values[weakest]

        rows.append(row)

    out = pd.DataFrame(rows)

    save(
        out,
        d / "04f_Q03s_compounding_interpretation.csv",
    )

    overall = (
        out.groupby(
            "focal_class",
            as_index=False,
        )
        .agg(
            mean_state_retention_pct=(
                "state_criterion_retention_pct",
                "mean",
            ),
            mean_trend_retention_pct=(
                "trend_criterion_retention_pct",
                "mean",
            ),
            mean_performance_retention_pct=(
                "performance_criterion_retention_pct",
                "mean",
            ),
            mean_joint_retention_pct=(
                "joint_stp_retention_pct",
                "mean",
            ),
            mean_joint_deficit_vs_weakest_component_pp=(
                "joint_retention_deficit_vs_weakest_component_pp",
                "mean",
            ),
        )
    )

    save(
        overall,
        d / "04f_Q03s_compounding_overall.csv",
    )

    print("\nQ03s — PER-SEASON COMPOUNDING")

    print(
        out[
            [
                "focal_class",
                "season",
                "state_criterion_retention_pct",
                "trend_criterion_retention_pct",
                "performance_criterion_retention_pct",
                "joint_stp_retention_pct",
                "weakest_component",
                "joint_retention_deficit_vs_weakest_component_pp",
            ]
        ].to_string(index=False)
    )

    print("\nQ03s — ACROSS-SEASON SYNTHESIS")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()

# %%
