"""Split one merged, already-annotated analysis table into the processed files the models read.

Use this when the annotated entry table exists already (one row per entry with D1-D6, EPI,
the four outcomes, controls, and optionally D1_vis-D3_vis and *_dict columns). It writes
``entries_annotated.csv``, ``visual_entry.csv``, and ``emotion_dictionary.csv`` under the
processed folder of the chosen data root, after which run.py, robustness.py, make_tables.py,
and R/run_analysis.R can be run directly.

    python scripts/import_analysis_table.py --table path/to/table.csv --data real
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from design_emotion.constructs import ANNOTATED_VARS, OUTCOMES, PLATFORMS, VISUAL_DIMENSIONS
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.io import ensure_dir, read_csv

log = logging.getLogger("import_analysis_table")

BASE = ["entry_id", "destination_id", "platform", "year", "n_chars", "has_photo"]


def split_table(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Validate the merged table and split it into annotated, visual, and dictionary parts."""
    missing = [c for c in BASE + list(ANNOTATED_VARS) if c not in df.columns]
    if missing:
        raise ValueError(f"table lacks required columns: {missing}")
    if df["entry_id"].duplicated().any():
        raise ValueError("entry_id is not unique")
    bad = sorted(set(df["platform"].astype(str)) - set(PLATFORMS))
    if bad:
        raise ValueError(f"unknown platform values {bad}; expected {list(PLATFORMS)}")
    for v in ANNOTATED_VARS:
        if df[v].isna().any():
            raise ValueError(f"{v} has missing values")
    parts = {"entries_annotated": df[BASE + list(ANNOTATED_VARS)].copy()}
    vis_cols = [f"{d}_vis" for d in VISUAL_DIMENSIONS]
    if all(c in df.columns for c in vis_cols):
        parts["visual_entry"] = df.loc[df[vis_cols].notna().all(axis=1), ["entry_id", *vis_cols]].copy()
    dict_cols = [f"{o}_dict" for o in OUTCOMES]
    if all(c in df.columns for c in dict_cols):
        parts["emotion_dictionary"] = df[["entry_id", *dict_cols]].copy()
    return parts


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--table", required=True, help="merged analysis table (CSV)")
    args = p.parse_args()
    cfg, _ = setup(args)
    df = read_csv(args.table, dtype={"entry_id": str, "destination_id": str}, encoding="utf-8-sig")
    parts = split_table(df)
    for name, part in parts.items():
        path = Path(cfg["paths"][name])
        ensure_dir(path.parent)
        part.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", path, len(part))
    skipped = {"visual_entry", "emotion_dictionary"} - set(parts)
    if skipped:
        log.warning("not in the table, robustness checks needing them will fail: %s", sorted(skipped))
    log.info("%d entries in %d destinations imported", len(df), df["destination_id"].nunique())


if __name__ == "__main__":
    main()
