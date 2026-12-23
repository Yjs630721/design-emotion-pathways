"""Aggregation of independent annotation runs: mode for binary codes, median for graded scores."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import BINARY_VARS, GRADED_VARS


def aggregate_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Collapse long-format runs (``entry_id``, ``run``, variables) into one row per entry.

    Binary variables take the modal code (three runs never tie). Graded variables take the
    median; the share of entries where all runs differ is reported per graded variable.
    """
    grouped = runs.groupby("entry_id", sort=False)
    out = pd.DataFrame(index=grouped.size().index)
    stats: dict[str, float] = {}
    for v in BINARY_VARS:
        out[v] = (grouped[v].mean() > 0.5).astype(int)
    for v in GRADED_VARS:
        out[v] = grouped[v].median().round().astype(int)
        n_unique = grouped[v].nunique()
        n_runs = grouped[v].size()
        stats[f"all_differ_{v}"] = float(((n_unique == n_runs) & (n_runs > 1)).mean())
    out = out.rename_axis("entry_id").reset_index()
    return out, stats
