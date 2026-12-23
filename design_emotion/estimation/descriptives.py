"""Descriptive statistics and Spearman correlations among the emotional dimensions."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import BINARY_VARS, OUTCOMES, var_label


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD, min, max for every annotated variable, with the lower-triangular Spearman matrix of the outcomes."""
    rho = df[list(OUTCOMES)].corr(method="spearman")
    rows = []
    for v in BINARY_VARS:
        rows.append({"Variable": var_label(v), "Mean": df[v].mean(), "SD": df[v].std(), "Min": df[v].min(), "Max": df[v].max()})
    for i, o in enumerate(OUTCOMES, start=1):
        row = {"Variable": f"{i}. {var_label(o)}", "Mean": df[o].mean(), "SD": df[o].std(), "Min": df[o].min(), "Max": df[o].max()}
        for j, o2 in enumerate(OUTCOMES, start=1):
            row[str(j)] = rho.loc[o, o2] if j <= i else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("Min", "Max"):
        out[c] = out[c].astype(int)
    return out


def merge_check(df: pd.DataFrame, threshold: float = 0.85) -> dict:
    """Largest off-diagonal Spearman correlation among outcomes and whether it reaches the merge threshold."""
    rho = df[list(OUTCOMES)].corr(method="spearman")
    pairs = [(rho.loc[a, b], a, b) for i, a in enumerate(OUTCOMES) for b in OUTCOMES[i + 1 :]]
    top = max(pairs)
    return {"max_rho": float(top[0]), "pair": [top[1], top[2]], "merge": bool(top[0] >= threshold)}
