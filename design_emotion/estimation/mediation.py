"""Two-level mediation: path a (logit), path b and direct effects (linear), indirect a*b."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from design_emotion.constructs import DIMENSIONS, GROUPS, MEDIATOR, OUTCOMES
from design_emotion.estimation.design import build_design
from design_emotion.estimation.mixed_linear import LMMResult, fit_lmm
from design_emotion.estimation.mixed_logit import GLMMResult, fit_glmm_logit
from design_emotion.estimation.multiplicity import holm
from design_emotion.estimation.vif import vif


@dataclass
class ModelSpec:
    """Variables and estimation options for one mediation run."""

    dim_cols: dict[str, str] = field(default_factory=lambda: {d: d for d in DIMENSIONS})
    out_cols: dict[str, str] = field(default_factory=lambda: {o: o for o in OUTCOMES})
    mediator: str = MEDIATOR
    cluster: str = "destination_id"
    controls: dict = field(default_factory=lambda: {"length": True, "length_transform": "ln", "photo": True, "year": True, "platform": True})
    lmm_method: str = "reml"
    gh_nodes: int = 30
    level: float = 0.95

    @classmethod
    def from_config(cls, cfg: dict) -> "ModelSpec":
        m = cfg.get("model", {})
        spec = cls()
        spec.dim_cols.update(m.get("dimension_columns", {}) or {})
        spec.out_cols.update(m.get("outcome_columns", {}) or {})
        spec.controls.update(m.get("controls", {}) or {})
        spec.lmm_method = m.get("lmm_method", spec.lmm_method)
        spec.gh_nodes = int(m.get("gh_nodes", spec.gh_nodes))
        spec.level = float(m.get("level", spec.level))
        return spec


@dataclass
class MediationFit:
    """All coefficients needed for the path and effect tables."""

    path_a: pd.DataFrame
    path_b: pd.DataFrame
    effects: pd.DataFrame
    a_model: GLMMResult
    outcome_models: dict[str, LMMResult]


def _predictor_names(spec: ModelSpec) -> list[str]:
    return [spec.dim_cols[d] for d in DIMENSIONS]


def prepare_frame(df: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    """Drop rows with missing model variables and z-standardize continuous predictors."""
    cols = _predictor_names(spec) + [spec.mediator, *spec.out_cols.values(), spec.cluster, "n_chars", "has_photo", "year", "platform"]
    out = df.dropna(subset=cols).copy()
    for c in _predictor_names(spec):
        if set(pd.unique(out[c])) - {0, 1, 0.0, 1.0}:
            out[c] = (out[c] - out[c].mean()) / out[c].std()
    return out


def fit_path_a(df: pd.DataFrame, spec: ModelSpec, start: np.ndarray | None = None, compute_se: bool = True) -> GLMMResult:
    """Two-level logistic regression of the mediator on the six dimensions and controls."""
    X, names = build_design(df, _predictor_names(spec), spec.controls)
    return fit_glmm_logit(df[spec.mediator].to_numpy(float), X, df[spec.cluster].to_numpy(), names, spec.gh_nodes, start=start, compute_se=compute_se)


def fit_outcome(df: pd.DataFrame, outcome_col: str, spec: ModelSpec, with_dims: bool = True, method: str | None = None) -> LMMResult:
    """Random-intercept linear model of one outcome on the dimensions, the mediator, and controls."""
    preds = (_predictor_names(spec) if with_dims else []) + [spec.mediator]
    X, names = build_design(df, preds, spec.controls)
    return fit_lmm(df[outcome_col].to_numpy(float), X, df[spec.cluster].to_numpy(), names, method or spec.lmm_method)


def indirect_delta(a: float, se_a: float, b: float, se_b: float, level: float = 0.95) -> tuple[float, float, float, float]:
    """Indirect effect a*b with first-order delta SE sqrt(b^2 SE_a^2 + a^2 SE_b^2) (cov(a, b) = 0)."""
    ab = a * b
    se = float(np.sqrt(b**2 * se_a**2 + a**2 * se_b**2))
    z = norm.ppf(0.5 + level / 2)
    return ab, se, ab - z * se, ab + z * se


def fit_mediation(df: pd.DataFrame, spec: ModelSpec) -> MediationFit:
    """Fit path a once and one outcome model per outcome; assemble path and effect tables."""
    df = prepare_frame(df, spec)
    a_model = fit_path_a(df, spec)
    a_rows = []
    for d in DIMENSIONS:
        est, se, p = a_model.coef(spec.dim_cols[d])
        a_rows.append({"dimension": d, "coef": est, "se": se, "p": p})
    path_a = pd.DataFrame(a_rows)

    X_full, names_full = build_design(df, _predictor_names(spec) + [spec.mediator], spec.controls)
    vifs = vif(X_full, names_full, _predictor_names(spec))

    b_rows, eff_rows, models = [], [], {}
    for o in OUTCOMES:
        res = fit_outcome(df, spec.out_cols[o], spec)
        models[o] = res
        b, se_b, p_b = res.coef(spec.mediator)
        b_rows.append({"outcome": o, "coef": b, "se": se_b, "p": p_b})
        direct = [res.coef(spec.dim_cols[d]) for d in DIMENSIONS]
        p_adj = holm(np.array([x[2] for x in direct]))
        for k, d in enumerate(DIMENSIONS):
            a, se_a = path_a.loc[k, "coef"], path_a.loc[k, "se"]
            ab, se_ab, lo, hi = indirect_delta(a, se_a, b, se_b, spec.level)
            eff_rows.append(
                {
                    "outcome": o,
                    "dimension": d,
                    "group": GROUPS[d],
                    "direct": direct[k][0],
                    "direct_se": direct[k][1],
                    "p": direct[k][2],
                    "p_adj": p_adj[k],
                    "indirect": ab,
                    "indirect_se": se_ab,
                    "ci_low": lo,
                    "ci_high": hi,
                    "vif": vifs[spec.dim_cols[d]],
                }
            )
    return MediationFit(path_a, pd.DataFrame(b_rows), pd.DataFrame(eff_rows), a_model, models)


def lrt_full_vs_partial(df: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    """Likelihood ratio of partial (direct paths free) vs full mediation (direct paths fixed at zero).

    Both specifications are fitted by ML. Rows per outcome and a pooled row summing the four
    statistics; the pooled row is a descriptive contrast because the outcomes share entries.
    ``n_params`` counts the fixed effects and the two variance components of the partial model.
    """
    df = prepare_frame(df, spec)
    rows = []
    for o in OUTCOMES:
        partial = fit_outcome(df, spec.out_cols[o], spec, with_dims=True, method="ml")
        full = fit_outcome(df, spec.out_cols[o], spec, with_dims=False, method="ml")
        stat = 2 * (partial.loglik - full.loglik)
        dof = len(DIMENSIONS)
        rows.append({"outcome": o, "loglik_partial": partial.loglik, "loglik_full": full.loglik, "chi2": stat, "df": dof, "p": chi2.sf(stat, dof), "n_params": len(partial.params) + 2, "n_obs": partial.n_obs})
    out = pd.DataFrame(rows)
    pooled = {"outcome": "pooled", "loglik_partial": out["loglik_partial"].sum(), "loglik_full": out["loglik_full"].sum(), "chi2": out["chi2"].sum(), "df": int(out["df"].sum())}
    pooled["p"] = chi2.sf(pooled["chi2"], pooled["df"])
    return pd.concat([out, pd.DataFrame([pooled])], ignore_index=True)


def icc_table(df: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    """Intraclass correlations from unconditional (intercept-only) models.

    Outcomes use the ML linear model; the mediator uses the logistic model on the latent scale.
    """
    df = prepare_frame(df, spec)
    g = df[spec.cluster].to_numpy()
    ones = np.ones((len(df), 1))
    rows = []
    for o in OUTCOMES:
        res = fit_lmm(df[spec.out_cols[o]].to_numpy(float), ones, g, ["Intercept"], "ml")
        rows.append({"variable": o, "between_var": res.tau2, "within_var": res.sigma2, "icc": res.icc, "scale": "observed"})
    m = fit_glmm_logit(df[spec.mediator].to_numpy(float), ones, g, ["Intercept"], spec.gh_nodes)
    rows.append({"variable": spec.mediator, "between_var": m.sigma**2, "within_var": np.pi**2 / 3, "icc": m.icc_latent, "scale": "latent"})
    return pd.DataFrame(rows)
