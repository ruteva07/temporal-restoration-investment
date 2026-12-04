#!/usr/bin/env python3
"""Run the supplementary phenology analysis after the main STP workflow."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "matched_quarter_robustness.py",
    "four_quarter_comparison.py",
    "convergence_comparison.py",
    "make_table_s1.py",
)

def main():
    for script in SCRIPTS:
        print(f"Phenology: {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "phenology" / script)],
                       cwd=ROOT, check=True)

if __name__ == "__main__":
    main()
