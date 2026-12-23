"""Small file helpers and logging setup."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

SYNTHETIC_NOTICE = "Synthetic demo data; numbers are illustrative only."


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a compact root logger."""
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    # Font subsetting during PDF export is verbose at INFO level.
    logging.getLogger("fontTools").setLevel(logging.WARNING)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if missing and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def require_file(path: str | Path, hint: str = "See data/README.md for how to obtain and place the data.") -> Path:
    """Raise an informative error if ``path`` does not exist."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required file not found: {p}. {hint}")
    return p


def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV after checking that it exists."""
    return pd.read_csv(require_file(path), **kwargs)


def write_table(df: pd.DataFrame, out_dir: str | Path, name: str, floatfmt: str = ".3f") -> None:
    """Write ``df`` as both CSV and Markdown into ``out_dir``."""
    out = ensure_dir(out_dir)
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(to_markdown(df, floatfmt=floatfmt), encoding="utf-8")


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub Markdown table without optional dependencies."""

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            if pd.isna(v):
                return ""
            return format(v, floatfmt)
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


def write_json(obj: Any, path: str | Path) -> None:
    """Write JSON with indentation, creating parent folders."""
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    """Read a JSON file after checking that it exists."""
    return json.loads(require_file(path).read_text(encoding="utf-8"))


def is_synthetic(cfg: dict) -> bool:
    """Return True when the run uses the synthetic data root."""
    return cfg.get("data") == "synthetic"
