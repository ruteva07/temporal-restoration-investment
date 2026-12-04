#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from src.release_paths import workspace_path, repository_path
from pathlib import Path
import argparse
import sys
import pandas as pd

DEFAULT_OUTPUT_ROOT = Path(
    workspace_path('analysis')
)

def parse_summary_args(description):
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    args, unknown = p.parse_known_args()
    if unknown:
        print("[info] Ignoring environment arguments:")
        print("       " + " ".join(str(x) for x in unknown))
    return args

def evidence_dir(output_root):
    return Path(output_root) / "outputs" / "evidence"

def require_csv(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required Q03 core output not found: {path}")
    return pd.read_csv(path)

def save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[write] {path}")
