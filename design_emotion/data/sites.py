"""Destination inclusion criteria."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = (
    "destination_id",
    "name",
    "province",
    "operation_start",
    "intervention_record",
    "n_public_posts",
    "onsite_photos",
)


def select_destinations(
    destinations: pd.DataFrame,
    reference_date: str,
    min_years: float = 3.0,
    min_posts: int = 100,
) -> pd.DataFrame:
    """Apply the four inclusion criteria jointly and return the table with flags.

    Criteria: continuous operation for at least ``min_years`` by ``reference_date``;
    a documented design-intervention record; at least ``min_posts`` public posts;
    obtainable on-site photographs.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in destinations.columns]
    if missing:
        raise ValueError(f"destinations table lacks columns: {missing}")
    df = destinations.copy()
    start = pd.to_datetime(df["operation_start"])
    years = (pd.Timestamp(reference_date) - start).dt.days / 365.25
    record = df["intervention_record"].fillna("").astype(str).str.strip()
    df["crit_operation"] = years >= min_years
    df["crit_record"] = record.str.len() > 0
    df["crit_posts"] = df["n_public_posts"] >= min_posts
    df["crit_photos"] = df["onsite_photos"].astype(bool)
    df["eligible"] = df[["crit_operation", "crit_record", "crit_posts", "crit_photos"]].all(axis=1)
    return df


def province_counts(eligible: pd.DataFrame) -> pd.DataFrame:
    """Count eligible destinations per provincial-level unit, largest first."""
    out = eligible.loc[eligible["eligible"]].groupby("province").size().rename("n").reset_index()
    return out.sort_values(["n", "province"], ascending=[False, True]).reset_index(drop=True)
