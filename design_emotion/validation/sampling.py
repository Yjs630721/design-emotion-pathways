"""Sampling designs for the human-coded validation sets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_sample(entries: pd.DataFrame, n: int, strata: str = "destination_id", seed: int = 0) -> pd.DataFrame:
    """Draw ``n`` entries with allocation proportional to stratum size (largest-remainder rounding)."""
    if n > len(entries):
        raise ValueError(f"cannot draw {n} from {len(entries)} entries")
    rng = np.random.default_rng(seed)
    sizes = entries.groupby(strata).size()
    quota = sizes / sizes.sum() * n
    alloc = np.floor(quota).astype(int)
    remainder = n - int(alloc.sum())
    if remainder > 0:
        order = (quota - alloc).sort_values(ascending=False).index[:remainder]
        alloc.loc[order] += 1
    parts = []
    for key, k in alloc.items():
        grp = entries.loc[entries[strata] == key]
        idx = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
        parts.append(grp.iloc[np.sort(idx)])
    return pd.concat(parts).reset_index(drop=True)


def epi_check_sample(annotated: pd.DataFrame, n_per_group: int, mediator: str = "EPI", seed: int = 0) -> pd.DataFrame:
    """Draw ``n_per_group`` entries annotated present and absent, then shuffle for blind coding."""
    rng = np.random.default_rng(seed)
    parts = []
    for val in (1, 0):
        grp = annotated.loc[annotated[mediator] == val]
        if len(grp) < n_per_group:
            raise ValueError(f"only {len(grp)} entries with {mediator}={val}")
        parts.append(grp.iloc[rng.choice(len(grp), size=n_per_group, replace=False)])
    out = pd.concat(parts)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)
