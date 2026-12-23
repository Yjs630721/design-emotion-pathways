"""Robustness checks: sample restrictions and measure substitutions compared with the main model."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from design_emotion.constructs import DIMENSIONS
from design_emotion.estimation.mediation import ModelSpec, fit_mediation


def apply_check(df: pd.DataFrame, spec: ModelSpec, check: dict) -> tuple[pd.DataFrame, ModelSpec]:
    """Restrict the sample and substitute measures as described by one check config.

    Supported keys: ``platform`` (keep one platform), ``require`` (keep rows where every listed
    column is non-missing), ``dimension_columns`` and ``outcome_columns`` (column substitutions).
    """
    sub = df
    if "platform" in check:
        sub = sub.loc[sub["platform"] == check["platform"]]
    for col in check.get("require", []) or []:
        sub = sub.loc[sub[col].notna()]
    new = copy.deepcopy(spec)
    new.dim_cols.update(check.get("dimension_columns", {}) or {})
    new.out_cols.update(check.get("outcome_columns", {}) or {})
    return sub.copy(), new


def compare_to_main(main: pd.DataFrame, check: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Sign agreement of the 24 direct effects and dimensions whose unadjusted significance changes."""
    key = ["outcome", "dimension"]
    m = main[key + ["direct", "p"]].merge(check[key + ["direct", "p"]], on=key, suffixes=("_main", "_check"))
    agree = int((np.sign(m["direct_main"]) == np.sign(m["direct_check"])).sum())
    m["sig_change"] = (m["p_main"] < alpha) != (m["p_check"] < alpha)
    changed = [d for d in DIMENSIONS if m.loc[m["dimension"] == d, "sig_change"].any()]
    return {"sign_agree": agree, "n_coef": len(m), "changed": changed, "detail": m}


def run_checks(df: pd.DataFrame, spec: ModelSpec, checks: list[dict], main_effects: pd.DataFrame, alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit every check and summarize it against the main model.

    Returns a per-check summary table, a per-dimension count of significance changes, and the
    full effect tables keyed by check name.
    """
    rows, effects = [], {}
    change_count = {d: 0 for d in DIMENSIONS}
    for check in checks:
        sub, cspec = apply_check(df, spec, check)
        fit = fit_mediation(sub, cspec)
        effects[check["name"]] = fit.effects
        cmp_ = compare_to_main(main_effects, fit.effects, alpha)
        for d in cmp_["changed"]:
            change_count[d] += 1
        rows.append(
            {
                "Check": check["label"],
                "n": int(fit.a_model.n_obs),
                "Destinations": int(fit.a_model.n_groups),
                "Sign agreement": f"{cmp_['sign_agree']}/{cmp_['n_coef']}",
                "Significance changes": ", ".join(cmp_["changed"]) or "none",
            }
        )
    per_dim = pd.DataFrame({"dimension": list(change_count), "checks_with_change": list(change_count.values()), "of": len(checks)})
    return pd.DataFrame(rows), per_dim, effects


def long_effects(effects: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-check effect tables for export."""
    parts = [e.assign(check=name) for name, e in effects.items()]
    cols = ["check", "outcome", "dimension", "direct", "direct_se", "p", "p_adj"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)

