"""Variance inflation factors."""

from __future__ import annotations

import numpy as np


def vif(X: np.ndarray, names: list[str], targets: list[str]) -> dict[str, float]:
    """VIF of each target column against all other non-intercept columns.

    Computed as the diagonal of the inverse correlation matrix of the non-intercept columns.
    """
    cols = [i for i, n in enumerate(names) if n != "Intercept"]
    R = np.corrcoef(X[:, cols], rowvar=False)
    inv = np.linalg.inv(R)
    pos = {names[c]: k for k, c in enumerate(cols)}
    return {t: float(inv[pos[t], pos[t]]) for t in targets}
