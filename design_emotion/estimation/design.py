"""Fixed-effect design matrices with the control set used by every model."""

from __future__ import annotations

import numpy as np
import pandas as pd


LENGTH_TRANSFORMS = ("ln", "logz", "z", "raw")


def length_control(n_chars: pd.Series, how: str = "ln") -> pd.Series:
    """Entry-length control: ``ln`` = ln(characters); ``logz`` = standardized ln(1 + characters);
    ``z`` = standardized characters; ``raw`` = characters."""
    x = n_chars.astype(float)
    if how == "ln":
        if (x <= 0).any():
            raise ValueError("ln length needs every entry to have at least one character; use logz")
        return np.log(x)
    if how == "logz":
        x = np.log1p(x)
    elif how == "raw":
        return x
    elif how != "z":
        raise ValueError(f"length_transform must be one of {LENGTH_TRANSFORMS}, got {how!r}")
    sd = x.std()
    return (x - x.mean()) / (sd if sd > 0 else 1.0)


def control_columns(df: pd.DataFrame, controls: dict) -> pd.DataFrame:
    """Build control columns: entry length, photo flag, year and platform dummies.

    Columns that are constant in ``df`` (for example platform dummies in a one-platform
    subsample) are dropped so the design stays full rank.
    """
    out = pd.DataFrame(index=df.index)
    if controls.get("length", True):
        out["length"] = length_control(df["n_chars"], controls.get("length_transform", "ln"))
    if controls.get("photo", True):
        out["has_photo"] = df["has_photo"].astype(float)
    for col in ("year", "platform"):
        if controls.get(col, True):
            levels = sorted(df[col].astype(str).unique())
            for lev in levels[1:]:
                out[f"{col}_{lev}"] = (df[col].astype(str) == lev).astype(float)
    keep = [c for c in out.columns if out[c].nunique() > 1]
    return out[keep]


def build_design(df: pd.DataFrame, predictors: list[str], controls: dict) -> tuple[np.ndarray, list[str]]:
    """Return ``[intercept, predictors..., controls...]`` as an array and its column names."""
    ctrl = control_columns(df, controls)
    parts = [pd.Series(1.0, index=df.index, name="Intercept")]
    parts += [df[p].astype(float).rename(p) for p in predictors]
    mat = pd.concat(parts + [ctrl], axis=1)
    return mat.to_numpy(float), list(mat.columns)
