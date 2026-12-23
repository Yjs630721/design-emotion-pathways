"""Loaders for raw inputs and processed tables, with schema checks."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import ANNOTATED_VARS
from design_emotion.utils.io import read_csv

RAW_POST_COLUMNS = ("post_id", "platform", "destination_id", "user_id", "posted_at", "text", "photo_files")


def _check(df: pd.DataFrame, cols: tuple[str, ...] | list[str], name: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}; see data/README.md for the schema.")
    return df


def load_raw_posts(cfg: dict) -> pd.DataFrame:
    """Load the raw post export."""
    df = read_csv(cfg["paths"]["raw_posts"], dtype={"post_id": str, "destination_id": str, "user_id": str})
    df["photo_files"] = df["photo_files"].fillna("")
    return _check(df, RAW_POST_COLUMNS, "raw_posts.csv")


def load_destinations(cfg: dict) -> pd.DataFrame:
    """Load destination metadata."""
    df = read_csv(cfg["paths"]["destinations"], dtype={"destination_id": str})
    df["intervention_record"] = df["intervention_record"].fillna("")
    return df


def load_annotated(cfg: dict) -> pd.DataFrame:
    """Load the annotated entry table used by every model."""
    df = read_csv(cfg["paths"]["entries_annotated"], dtype={"entry_id": str, "destination_id": str})
    return _check(df, ["entry_id", "destination_id", "platform", "year", "n_chars", "has_photo", *ANNOTATED_VARS], "entries_annotated.csv")


def load_analysis_frame(cfg: dict, visual: bool = False, dictionary: bool = False) -> pd.DataFrame:
    """Annotated entries, optionally joined with entry-level visual scores and dictionary scores."""
    df = load_annotated(cfg)
    if visual:
        vis = read_csv(cfg["paths"]["visual_entry"], dtype={"entry_id": str})
        df = df.merge(vis, on="entry_id", how="left")
    if dictionary:
        dic = read_csv(cfg["paths"]["emotion_dictionary"], dtype={"entry_id": str})
        df = df.merge(dic, on="entry_id", how="left")
    return df
