"""Synthetic data schema, site selection, screening, anonymization, and face screening."""

from __future__ import annotations

import pandas as pd
import pytest

from design_emotion.constructs import PLATFORMS
from design_emotion.data.loaders import RAW_POST_COLUMNS, load_annotated, load_raw_posts
from design_emotion.data.screening import classify_content, collection_record, make_author_codes, normalize_text
from design_emotion.data.sites import province_counts
from design_emotion.utils.config import load_resource
from design_emotion.utils.io import to_markdown


def test_raw_files_have_schema(small_raw):
    cfg = small_raw["cfg"]
    posts = load_raw_posts(cfg)
    assert set(RAW_POST_COLUMNS) <= set(posts.columns)
    assert set(posts["platform"]) <= set(PLATFORMS)
    for key in ("destinations", "image_manifest", "expert_ratings", "expert_groups", "coder_validation", "coder_epi", "coder_probes", "clip_scores"):
        assert pd.read_csv(cfg["paths"][key]).shape[0] > 0


def test_site_selection(processed):
    sites = processed["sites"]
    assert sites["eligible"].sum() == 14
    failing = sites.loc[~sites["eligible"]]
    assert len(failing) == 3
    assert (~failing[["crit_operation", "crit_record", "crit_posts"]]).sum().tolist() == [1, 1, 1]
    counts = province_counts(sites)
    assert counts["n"].sum() == 14


def test_screening_removes_only_junk(small_raw, processed):
    log = processed["log"]
    removed = log.loc[log["removal_reason"].notna()]
    assert removed["post_id"].str.startswith("Q").all()
    assert len(processed["entries"]) == small_raw["counts"]["genuine_posts"]
    assert set(removed["removal_reason"]) <= {"out_of_window", "transactional", "promotional", "duplicate", "unrelated"}


def test_classify_content_rules():
    rules = load_resource("screening")
    assert classify_content("订单已经付款，申请退款", "Town01", rules) == "transactional"
    assert classify_content("限时优惠券，加微信领取", "Town01", rules) == "promotional"
    assert classify_content("今天公司加班到很晚，好累", "Town01", rules) == "unrelated"
    assert classify_content("周末来村里走走，青石板路很有质感", "Town01", rules) is None
    assert normalize_text(" A b，c! ") == "abc"


def test_author_codes_are_consistent_and_opaque():
    ids = pd.Series(["u1", "u2", "u1"])
    codes = make_author_codes(ids, key=b"k" * 32)
    assert codes[0] == codes[2] and codes[0] != codes[1]
    assert not codes.str.contains("u1").any()
    assert make_author_codes(ids)[0] != make_author_codes(ids)[0]


def test_entries_and_images(processed):
    e = processed["entries"]
    assert {"entry_id", "author_code", "n_chars", "has_photo", "year"} <= set(e.columns)
    assert e["has_photo"].between(0, 1).all()
    usable = processed["usable"]
    assert usable["entry_id"].isin(e["entry_id"]).all()
    rec = collection_record(processed["log"], e, usable)
    assert rec.iloc[-1]["Retained"] == len(e)
    assert rec.iloc[-1]["Raw"] == rec.iloc[-1]["Removed"] + rec.iloc[-1]["Retained"]
    assert "| Platform |" in to_markdown(rec)


def test_missing_real_data_raises(tmp_path):
    cfg = {"paths": {"entries_annotated": str(tmp_path / "none.csv")}}
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_annotated(cfg)


def test_import_split_and_length_controls(processed):
    import importlib.util

    import numpy as np

    from design_emotion.estimation.design import length_control

    spec = importlib.util.spec_from_file_location("imp", "scripts/import_analysis_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    df = processed["annotated"].copy()
    df["D1_vis"] = np.where(df["has_photo"] == 1, 0.1, np.nan)
    df["D2_vis"] = df["D1_vis"]
    df["D3_vis"] = df["D1_vis"]
    parts = mod.split_table(df)
    assert len(parts["entries_annotated"]) == len(df)
    assert len(parts["visual_entry"]) == int(df["has_photo"].sum())
    with pytest.raises(ValueError, match="platform"):
        mod.split_table(df.assign(platform="other"))
    n = pd.Series([5.0, 50.0, 500.0])
    assert np.allclose(length_control(n, "ln"), np.log(n))
    assert abs(length_control(n, "z").mean()) < 1e-12 and length_control(n, "raw").equals(n)
    with pytest.raises(ValueError):
        length_control(pd.Series([0.0, 3.0]), "ln")
    with pytest.raises(ValueError):
        length_control(n, "cube")
