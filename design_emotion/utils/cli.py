"""Shared command-line setup for the scripts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from design_emotion.utils.config import REPO_ROOT, load_config
from design_emotion.utils.io import SYNTHETIC_NOTICE, ensure_dir, is_synthetic, setup_logging
from design_emotion.utils.seed import set_seed


def base_parser(description: str) -> argparse.ArgumentParser:
    """Parser with ``--config`` and ``--data``."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/main.yaml", help="YAML config path")
    p.add_argument("--data", choices=["synthetic", "real"], default=None, help="override the config's data root")
    return p


def setup(args: argparse.Namespace) -> tuple[dict, Path]:
    """Load config, seed, configure logging, and return (config, outputs directory)."""
    setup_logging()
    cfg = load_config(args.config, data=args.data)
    set_seed(int(cfg.get("seed", 0)))
    out = ensure_dir(REPO_ROOT / cfg.get("outputs", "outputs"))
    if is_synthetic(cfg):
        logging.getLogger("design_emotion").info(SYNTHETIC_NOTICE)
        print(SYNTHETIC_NOTICE)
    return cfg, out
