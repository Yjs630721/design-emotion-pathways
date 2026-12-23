"""YAML configuration loading with inheritance and data-root resolution."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES = Path(__file__).resolve().parents[1] / "resources"

DATA_ROOTS = {"synthetic": "data/synthetic", "real": "data"}


def _deep_update(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in other.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _load_raw(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if "base" in cfg:
        cfg = _deep_update(_load_raw(path.parent / cfg.pop("base")), cfg)
    return cfg


def load_config(path: str | Path, data: str | None = None) -> dict[str, Any]:
    """Load a YAML config, merging an optional ``base`` chain and resolving ``{root}`` paths.

    Args:
        path: Config file path, absolute or relative to the repository root.
        data: ``"synthetic"`` or ``"real"``; overrides the config's ``data`` key.
    """
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = _load_raw(path)
    if data is not None:
        cfg["data"] = data
    cfg.setdefault("data", "synthetic")
    if cfg["data"] not in DATA_ROOTS:
        raise ValueError(f"data must be one of {sorted(DATA_ROOTS)}, got {cfg['data']!r}")
    root = cfg.get("data_root") or DATA_ROOTS[cfg["data"]]
    cfg["paths"] = {k: str(REPO_ROOT / v.format(root=root)) for k, v in cfg.get("paths", {}).items()}
    cfg["_resolved"] = str(path)
    return cfg


def load_resource(name: str) -> dict[str, Any]:
    """Load a bundled YAML resource (codebook, lexicon, probes, screening rules)."""
    with open(RESOURCES / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_resource(spec: str | None, name: str) -> dict[str, Any]:
    """Return the bundled resource when ``spec`` is ``None``/``"default"``, else load ``spec`` as a path."""
    if spec in (None, "default"):
        return load_resource(name)
    p = Path(spec)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
