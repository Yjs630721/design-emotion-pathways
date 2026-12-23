"""Blind check of CLIP text probes on the highest- and lowest-scoring images."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import SHORT_NAMES, VISUAL_DIMENSIONS
from design_emotion.visual.lowlevel import FEATURES


def extremes(scores: pd.DataFrame, dim: str, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the ``k`` highest- and ``k`` lowest-scoring images for ``dim``."""
    ordered = scores.sort_values(dim, kind="mergesort")
    return ordered.tail(k), ordered.head(k)


def probe_check_table(
    scores: pd.DataFrame,
    salience: pd.DataFrame,
    lowlevel: pd.DataFrame,
    k: int = 20,
) -> pd.DataFrame:
    """Separation between top and bottom images, mean score, and correlation with low-level features.

    Args:
        scores: ``image_file`` plus one probe-score column per visual dimension.
        salience: ``image_file`` with ``coder1_<d>``, ``coder2_<d>`` (optionally ``consensus_<d>``).
        lowlevel: ``image_file`` plus low-level feature columns.
    """
    rows = []
    merged_ll = scores.merge(lowlevel, on="image_file", how="inner")
    for d in VISUAL_DIMENSIONS:
        top, bottom = extremes(scores, d, k)

        def share(sub: pd.DataFrame) -> float:
            j = sub[["image_file"]].merge(salience, on="image_file", how="left")
            col = j[f"consensus_{d}"] if f"consensus_{d}" in j else (j[f"coder1_{d}"] + j[f"coder2_{d}"]) / 2
            if col.isna().any():
                raise ValueError(f"missing salience judgments for {d}")
            return 100 * float(col.mean())

        corr = {f: merged_ll[d].corr(merged_ll[f], method="spearman") for f in FEATURES}
        top_share, bottom_share = share(top), share(bottom)
        rows.append(
            {
                "Dimension": f"{d} {SHORT_NAMES[d]}",
                "Top salient (%)": top_share,
                "Bottom salient (%)": bottom_share,
                "Separation (pp)": top_share - bottom_share,
                "Mean score": float(scores[d].mean()),
                **{f"rho {f}": v for f, v in corr.items()},
                "Max |rho|": max(abs(v) for v in corr.values()),
            }
        )
    return pd.DataFrame(rows)
