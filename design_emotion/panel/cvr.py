"""Content validity ratio (CVR) with an exact binomial critical value, and group agreement."""

from __future__ import annotations

import pandas as pd
from scipy.stats import binom


def code_rating(rating: int) -> str:
    """Map a 7-point relevance rating to essential (6-7), useful (4-5), or not necessary (1-3)."""
    if rating >= 6:
        return "essential"
    if rating >= 4:
        return "useful"
    return "not_necessary"


def cvr(n_essential: int, n_panel: int) -> float:
    """Lawshe's content validity ratio, (n_e - N/2) / (N/2)."""
    half = n_panel / 2
    return (n_essential - half) / half


def critical_cvr(n_panel: int, alpha: float = 0.05) -> float:
    """Exact one-sided binomial critical CVR: smallest n_e with P(X >= n_e | N, 0.5) <= alpha."""
    for n_e in range(n_panel + 1):
        if binom.sf(n_e - 1, n_panel, 0.5) <= alpha:
            return cvr(n_e, n_panel)
    return 1.0


def cvr_table(ratings: pd.DataFrame, alpha: float = 0.05) -> tuple[pd.DataFrame, float]:
    """Compute CVR per candidate from long ratings (``expert_id``, ``candidate``, ``rating``)."""
    n_panel = ratings["expert_id"].nunique()
    coded = ratings.assign(code=ratings["rating"].map(code_rating))
    n_ess = coded.loc[coded["code"] == "essential"].groupby("candidate").size()
    out = pd.DataFrame({"candidate": sorted(ratings["candidate"].unique(), key=lambda c: (c[0] != "D", c))})
    out["n_essential"] = out["candidate"].map(n_ess).fillna(0).astype(int)
    out["cvr"] = out["n_essential"].map(lambda k: cvr(k, n_panel))
    crit = critical_cvr(n_panel, alpha)
    out["retained"] = out["cvr"] >= crit - 1e-12
    return out, crit


def retention_margin(table: pd.DataFrame) -> tuple[float, float]:
    """Return (max CVR among discarded, min CVR among retained): any critical value in between retains the same set."""
    disc = table.loc[~table["retained"], "cvr"]
    ret = table.loc[table["retained"], "cvr"]
    return (float(disc.max()) if len(disc) else float("-inf"), float(ret.min()) if len(ret) else float("inf"))


def group_agreement(votes: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    """Modal group and share of experts choosing it for each dimension (``dimension``, ``group`` votes)."""
    rows = []
    for dim, grp in votes.groupby("dimension"):
        counts = grp["group"].value_counts()
        rows.append(
            {
                "dimension": dim,
                "group": counts.index[0],
                "agreement": counts.iloc[0] / counts.sum(),
            }
        )
    out = pd.DataFrame(rows)
    out["classified"] = out["agreement"] >= threshold
    return out
