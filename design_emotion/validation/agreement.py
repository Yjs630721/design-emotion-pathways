"""Percent agreement and Cohen's kappa (unweighted and quadratic weighted)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from design_emotion.constructs import ANNOTATED_VARS, BINARY_VARS, var_label


def cohen_kappa(x: np.ndarray, y: np.ndarray, categories: list[int] | None = None, weights: str | None = None) -> float:
    """Cohen's kappa from the cross-table of two codings.

    Args:
        weights: ``None`` for unweighted kappa, ``"quadratic"`` for quadratic weights.
    """
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=int)
    cats = sorted(set(x) | set(y)) if categories is None else list(categories)
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    table = np.zeros((k, k))
    for a, b in zip(x, y):
        table[pos[a], pos[b]] += 1
    table /= table.sum()
    expected = np.outer(table.sum(1), table.sum(0))
    if weights is None:
        w = 1 - np.eye(k)
    elif weights == "quadratic":
        idx = np.arange(k)
        w = (idx[:, None] - idx[None, :]) ** 2 / max((k - 1) ** 2, 1)
    else:
        raise ValueError(f"unknown weights {weights!r}")
    denom = (w * expected).sum()
    if denom == 0:
        return 1.0
    return float(1 - (w * table).sum() / denom)


def percent_agreement(x: np.ndarray, y: np.ndarray) -> float:
    """Share of identical codes."""
    return float(np.mean(np.asarray(x) == np.asarray(y)))


def reliability_table(model: pd.DataFrame, coders: pd.DataFrame) -> pd.DataFrame:
    """Model-vs-consensus agreement and kappa, plus coder-vs-coder kappa, for every annotated variable.

    Args:
        model: entry table with ``entry_id`` and one column per annotated variable.
        coders: ``entry_id`` plus ``consensus_<v>``, ``coder1_<v>``, ``coder2_<v>`` per variable.
    """
    m = coders.merge(model[["entry_id", *ANNOTATED_VARS]], on="entry_id", how="inner")
    rows = []
    for v in ANNOTATED_VARS:
        binary = v in BINARY_VARS
        cats = [0, 1] if binary else [0, 1, 2, 3]
        w = None if binary else "quadratic"
        rows.append(
            {
                "Variable": var_label(v),
                "Agreement": 100 * percent_agreement(m[v], m[f"consensus_{v}"]),
                "Model kappa": cohen_kappa(m[v], m[f"consensus_{v}"], cats, w),
                "Coder kappa": cohen_kappa(m[f"coder1_{v}"], m[f"coder2_{v}"], cats, w),
                "Weighting": "unweighted" if binary else "quadratic",
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n"] = len(m)
    return out
