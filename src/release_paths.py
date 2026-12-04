"""Portable paths for the release. Set STP_WORKSPACE before running any stage."""
from pathlib import Path
import os
REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("STP_WORKSPACE", str(REPO_ROOT / "workspace"))).expanduser().resolve()
def workspace_path(relative=""):
    return str(WORKSPACE / relative)
def repository_path(relative=""):
    return str(REPO_ROOT / relative)
