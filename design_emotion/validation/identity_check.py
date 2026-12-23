"""Blind construct validation of expressed place identity on four criteria."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import EPI_CRITERIA, EPI_CRITERIA_NAMES, MEDIATOR
from design_emotion.validation.agreement import cohen_kappa


def _met(df: pd.DataFrame, c: str) -> pd.Series:
    if f"consensus_{c}" in df.columns:
        return df[f"consensus_{c}"].astype(float)
    return (df[f"coder1_{c}"] + df[f"coder2_{c}"]) / 2.0


def identity_validation_table(sample: pd.DataFrame, judgments: pd.DataFrame) -> pd.DataFrame:
    """Share of present / absent entries judged to meet each criterion, separation, and coder kappa.

    Args:
        sample: drawn entries with ``entry_id`` and the model's ``EPI`` code.
        judgments: ``entry_id`` with ``coder1_<c>``, ``coder2_<c>`` (and optionally ``consensus_<c>``).
    """
    m = sample[["entry_id", MEDIATOR]].merge(judgments, on="entry_id", how="left")
    missing = m[[f"coder1_{c}" for c in EPI_CRITERIA]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} drawn entries lack coder judgments")
    rows = []
    for c in EPI_CRITERIA:
        met = _met(m, c)
        present = 100 * met[m[MEDIATOR] == 1].mean()
        absent = 100 * met[m[MEDIATOR] == 0].mean()
        rows.append(
            {
                "Criterion": EPI_CRITERIA_NAMES[c],
                "Present": present,
                "Absent": absent,
                "Separation (pp)": present - absent,
                "Coder kappa": cohen_kappa(m[f"coder1_{c}"], m[f"coder2_{c}"], [0, 1]),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n_present"] = int((m[MEDIATOR] == 1).sum())
    out.attrs["n_absent"] = int((m[MEDIATOR] == 0).sum())
    return out
