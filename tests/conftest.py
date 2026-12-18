"""Shared fixtures: a small synthetic dataset processed through screening and annotation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from design_emotion.data.synthetic import SyntheticSpec, generate
from design_emotion.utils.config import REPO_ROOT, load_config

SMALL = {"n_destinations": 14, "entries_mean": 40, "entries_min": 30, "entries_max": 50, "validation_n": 120}


def write_test_config(tmp: Path, **extra) -> Path:
    """Config inheriting the demo config, with data and outputs under ``tmp``."""
    cfg = {
        "base": str(REPO_ROOT / "configs" / "demo.yaml"),
        "data_root": str(tmp / "data"),
        "outputs": str(tmp / "outputs"),
        "synthetic": SMALL,
        "bootstrap": {"n": 8},
        "validation": {"n_sample": 120, "epi_per_group": 40, "probe_top_k": 10},
        **extra,
    }
    path = tmp / "test.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def small_raw(tmp_path_factory) -> dict:
    """Generate a small synthetic raw folder once per session."""
    tmp = tmp_path_factory.mktemp("small")
    counts = generate(tmp / "data", SyntheticSpec(seed=7, **SMALL))
    cfg_path = write_test_config(tmp)
    return {"tmp": tmp, "counts": counts, "cfg": load_config(cfg_path), "cfg_path": cfg_path}


@pytest.fixture(scope="session")
def processed(small_raw) -> dict:
    """Screen and annotate the small dataset in-process."""
    from design_emotion.annotation.llm import ReplayBackend, annotate
    from design_emotion.data.faces import usable_images
    from design_emotion.data.loaders import load_destinations, load_raw_posts
    from design_emotion.data.screening import build_entries, screen_posts
    from design_emotion.data.sites import select_destinations
    from design_emotion.utils.config import load_resource

    cfg = small_raw["cfg"]
    sites = select_destinations(load_destinations(cfg), **cfg["sites"])
    eligible = sites.loc[sites["eligible"]]
    retained, log = screen_posts(load_raw_posts(cfg), eligible, load_resource("screening"))
    entries = build_entries(retained)
    manifest = pd.read_csv(cfg["paths"]["image_manifest"], dtype={"post_id": str})
    usable, n_faces = usable_images(manifest, entries)
    backend = ReplayBackend(cfg["paths"]["replay_source"])
    codes, stats = annotate(entries, load_resource("codebook"), backend, small_raw["tmp"] / "cache.jsonl")
    annotated = entries.merge(codes, on="entry_id")
    return {"sites": sites, "entries": entries, "log": log, "usable": usable, "n_faces": n_faces, "annotated": annotated, "stats": stats}
