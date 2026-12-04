from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pandas as pd
from rasterio.windows import Window


def now() -> str:
    """Current local timestamp formatted for logs/metadata."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def mkdir(path: Path | str) -> Path:
    """Create a directory (including parents) and return it as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def exists_and_nonempty(path: Path | str) -> bool:
    """True only when a path exists, is a file, and has non-zero size."""
    p = Path(path)
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def require_files(
    paths: Iterable[Path | str],
    label: str = "required inputs",
) -> list[Path]:
    """Raise FileNotFoundError if any required file is missing/empty."""
    resolved = [Path(p) for p in paths]
    missing = [p for p in resolved if not exists_and_nonempty(p)]

    if missing:
        raise FileNotFoundError(
            f"Missing or empty {label}:\n"
            + "\n".join(str(p) for p in missing)
        )

    return resolved


def save_csv(
    df: pd.DataFrame,
    path: Path | str,
    index: bool = False,
) -> Path:
    """Write a CSV after creating its parent directory."""
    p = Path(path)
    mkdir(p.parent)
    df.to_csv(p, index=index)
    print(f"[write] {p}")
    return p


def save_json(
    data: dict,
    path: Path | str,
) -> Path:
    """Write indented JSON after creating its parent directory."""
    p = Path(path)
    mkdir(p.parent)

    with p.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            default=str,
        )

    print(f"[write] {p}")
    return p


def read_optional_yaml(
    path: Path | str,
) -> dict:
    """
    Read YAML configuration when possible.

    IMPORTANT:
    The seasonal robustness workflow has valid hard-coded defaults, so YAML is
    optional. If PyYAML is not installed, this function does NOT stop the
    analysis; it prints a warning and returns an empty configuration so that
    the calling script can use its defaults or command-line overrides.
    """
    p = Path(path)

    if not p.exists():
        print(
            f"[config] YAML not found; "
            f"using script defaults: {p}"
        )
        return {}

    try:
        import yaml
    except ImportError:
        print(
            "[config] PyYAML is not installed; "
            "skipping YAML and using script defaults/"
            "command-line overrides."
        )
        return {}

    try:
        with p.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = yaml.safe_load(f) or {}

    except Exception as exc:
        raise RuntimeError(
            f"Failed to read YAML configuration:\n"
            f"{p}\n"
            f"{type(exc).__name__}: {exc}"
        ) from exc

    print(f"[config] Loaded: {p}")
    return data


def find_nested_value(
    obj,
    candidate_keys: Sequence[str],
):
    """
    Recursively find the first dictionary value whose key matches one of
    candidate_keys, case-insensitively.
    """
    wanted = {
        str(k).lower()
        for k in candidate_keys
    }

    if isinstance(
        obj,
        dict,
    ):
        for key, value in obj.items():
            if str(key).lower() in wanted:
                return value

        for value in obj.values():
            found = find_nested_value(
                value,
                candidate_keys,
            )

            if found is not None:
                return found

    elif isinstance(
        obj,
        list,
    ):
        for value in obj:
            found = find_nested_value(
                value,
                candidate_keys,
            )

            if found is not None:
                return found

    return None


def iter_windows(
    width: int,
    height: int,
    block_size: int = 512,
) -> Iterator[Window]:
    """Yield non-overlapping raster windows covering the complete raster."""
    if block_size <= 0:
        raise ValueError(
            "block_size must be > 0"
        )

    for row_off in range(
        0,
        height,
        block_size,
    ):
        h = min(
            block_size,
            height - row_off,
        )

        for col_off in range(
            0,
            width,
            block_size,
        ):
            w = min(
                block_size,
                width - col_off,
            )

            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=w,
                height=h,
            )


def fmt_seconds(
    seconds: float,
) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    seconds = int(seconds)
    hours, rem = divmod(
        seconds,
        3600,
    )
    minutes, secs = divmod(
        rem,
        60,
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )
