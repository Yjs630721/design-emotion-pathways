"""Group means of path coefficients and effects, ratios, and destination-cluster bootstrap BC intervals."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import norm

from design_emotion.constructs import DIMENSIONS, GROUPS, NARRATIVE, OUTCOMES, SENSORY
from design_emotion.estimation.mediation import MediationFit, ModelSpec, fit_outcome, fit_path_a, prepare_frame

log = logging.getLogger(__name__)

STAT_NAMES = ["diff_a"] + [f"diff_direct_{o}" for o in OUTCOMES] + [f"diff_indirect_{o}" for o in OUTCOMES]


def group_means(fit: MediationFit) -> pd.DataFrame:
    """Per-outcome group means of indirect and direct effects, with the ratios that favor each group."""
    e = fit.effects
    rows = []
    for o in OUTCOMES:
        sub = e.loc[e["outcome"] == o]
        ind = sub.groupby("group")["indirect"].mean()
        dirc = sub.groupby("group")["direct"].mean()
        rows.append(
            {
                "outcome": o,
                "indirect_narrative": ind[NARRATIVE],
                "indirect_sensory": ind[SENSORY],
                "indirect_ratio": ind[NARRATIVE] / ind[SENSORY],
                "direct_sensory": dirc[SENSORY],
                "direct_narrative": dirc[NARRATIVE],
                "direct_ratio": dirc[SENSORY] / dirc[NARRATIVE],
            }
        )
    return pd.DataFrame(rows)


def group_statistics(a: np.ndarray, b: dict[str, float], direct: dict[str, np.ndarray]) -> np.ndarray:
    """Statistic vector: narrative-minus-sensory mean a; sensory-minus-narrative mean direct; narrative-minus-sensory mean indirect."""
    narr = np.array([GROUPS[d] == NARRATIVE for d in DIMENSIONS])
    diff_a = a[narr].mean() - a[~narr].mean()
    diff_dir = [direct[o][~narr].mean() - direct[o][narr].mean() for o in OUTCOMES]
    diff_ind = [diff_a * b[o] for o in OUTCOMES]
    return np.array([diff_a, *diff_dir, *diff_ind])


def statistics_from_fit(fit: MediationFit) -> np.ndarray:
    """Group statistics from a fitted mediation model."""
    a = fit.path_a["coef"].to_numpy()
    b = dict(zip(fit.path_b["outcome"], fit.path_b["coef"]))
    direct = {o: fit.effects.loc[fit.effects["outcome"] == o, "direct"].to_numpy() for o in OUTCOMES}
    return group_statistics(a, b, direct)


def _refit_statistics(df: pd.DataFrame, spec: ModelSpec, start: np.ndarray | None = None) -> np.ndarray:
    try:
        a_model = fit_path_a(df, spec, start=start, compute_se=False)
    except ValueError:
        a_model = fit_path_a(df, spec, compute_se=False)
    a = np.array([a_model.coef(spec.dim_cols[d])[0] for d in DIMENSIONS])
    b, direct = {}, {}
    for o in OUTCOMES:
        res = fit_outcome(df, spec.out_cols[o], spec)
        b[o] = res.coef(spec.mediator)[0]
        direct[o] = np.array([res.coef(spec.dim_cols[d])[0] for d in DIMENSIONS])
    return group_statistics(a, b, direct)


def _same_design(sample: pd.DataFrame, df: pd.DataFrame, spec: ModelSpec) -> bool:
    """True when the resample keeps every control level, so the full-sample fit is a valid start."""
    from design_emotion.estimation.design import control_columns

    return list(control_columns(sample, spec.controls).columns) == list(control_columns(df, spec.controls).columns)


_BOOT: dict = {}


def _boot_init(df: pd.DataFrame, spec: ModelSpec, start: np.ndarray) -> None:
    """Worker initializer: keep the prepared data and starting values in process memory."""
    clusters = df[spec.cluster].unique()
    _BOOT.update(
        df=df,
        spec=spec,
        start=start,
        clusters=clusters,
        by_cluster={c: df.loc[df[spec.cluster] == c] for c in clusters},
    )


def _boot_one(seed_seq: np.random.SeedSequence) -> np.ndarray | None:
    """One destination-level resample; returns the statistic vector or None if a fit fails."""
    df, spec, clusters = _BOOT["df"], _BOOT["spec"], _BOOT["clusters"]
    rng = np.random.default_rng(seed_seq)
    draw = rng.choice(clusters, size=len(clusters), replace=True)
    parts = []
    for k, c in enumerate(draw):
        part = _BOOT["by_cluster"][c].copy()
        part[spec.cluster] = f"{c}#{k}"
        parts.append(part)
    sample = pd.concat(parts, ignore_index=True)
    try:
        return _refit_statistics(sample, spec, _BOOT["start"] if _same_design(sample, df, spec) else None)
    except (np.linalg.LinAlgError, ValueError) as exc:
        log.warning("bootstrap resample failed: %s", exc)
        return None


def cluster_bootstrap(df: pd.DataFrame, spec: ModelSpec, n_boot: int, seed: int, n_jobs: int = 1) -> tuple[np.ndarray, int]:
    """Resample destinations with replacement and refit path a and the four outcome models.

    Duplicated destinations receive distinct cluster labels. Each resample draws from its own
    seed spawned from ``seed``, so results do not depend on ``n_jobs``. Resamples whose fits
    fail are dropped and counted.
    """
    df = prepare_frame(df, spec)
    full = fit_path_a(df, spec, compute_se=False)
    start = np.concatenate([full.params, [np.log(max(full.sigma, 1e-3))]])
    seeds = np.random.SeedSequence(seed).spawn(n_boot)
    step = max(1, n_boot // 10)
    results = []
    if n_jobs > 1:
        import multiprocessing as mp

        with mp.get_context().Pool(n_jobs, initializer=_boot_init, initargs=(df, spec, start)) as pool:
            for r, res in enumerate(pool.imap(_boot_one, seeds, chunksize=8)):
                results.append(res)
                if (r + 1) % step == 0:
                    log.info("bootstrap %d/%d", r + 1, n_boot)
    else:
        _boot_init(df, spec, start)
        for r, sq in enumerate(seeds):
            results.append(_boot_one(sq))
            if (r + 1) % step == 0:
                log.info("bootstrap %d/%d", r + 1, n_boot)
    stats = [x for x in results if x is not None]
    return np.array(stats), len(results) - len(stats)


def bc_interval(estimate: float, boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Bias-corrected percentile interval."""
    boot = np.asarray(boot)
    prop = np.clip(np.mean(boot < estimate), 1 / (len(boot) + 1), len(boot) / (len(boot) + 1))
    z0 = norm.ppf(prop)
    z = norm.ppf(0.5 + level / 2)
    lo, hi = norm.cdf(2 * z0 - z), norm.cdf(2 * z0 + z)
    return float(np.quantile(boot, lo)), float(np.quantile(boot, hi))


def group_difference_table(fit: MediationFit, boot: np.ndarray, level: float = 0.95) -> pd.DataFrame:
    """Point estimates and BC intervals of every group statistic; flags intervals excluding zero."""
    est = statistics_from_fit(fit)
    rows = []
    for k, name in enumerate(STAT_NAMES):
        lo, hi = bc_interval(est[k], boot[:, k], level)
        rows.append({"statistic": name, "estimate": est[k], "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(rows)
    out.attrs["n_boot"] = len(boot)
    return out


def hypothesis_summary(fit: MediationFit, diffs: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Evaluate H1-H4 from the fitted coefficients and bootstrap intervals."""
    e = fit.effects
    h1 = bool((fit.path_a["coef"] > 0).all() and (fit.path_a["p"] < alpha).all() and (fit.path_b["coef"] > 0).all() and (fit.path_b["p"] < alpha).all())
    d = diffs.set_index("statistic")
    h2 = [o for o in OUTCOMES if d.loc[f"diff_direct_{o}", "estimate"] > 0 and d.loc[f"diff_direct_{o}", "excludes_zero"]]
    h3 = [o for o in OUTCOMES if d.loc[f"diff_indirect_{o}", "estimate"] > 0 and d.loc[f"diff_indirect_{o}", "excludes_zero"]]
    gm = group_means(fit).set_index("outcome")
    first = OUTCOMES[0]
    h4 = bool(gm["indirect_narrative"].idxmax() == first and gm["direct_sensory"].idxmin() == first)
    n_sig = int((e["p_adj"] < alpha).sum())
    rows = [
        {"hypothesis": "H1", "supported": h1, "detail": "all a and b positive and significant" if h1 else "not all a and b positive and significant"},
        {"hypothesis": "H2", "supported": len(h2) == len(OUTCOMES), "detail": f"supported on {len(h2)}/{len(OUTCOMES)}: {', '.join(h2) or 'none'}"},
        {"hypothesis": "H3", "supported": len(h3) == len(OUTCOMES), "detail": f"supported on {len(h3)}/{len(OUTCOMES)}: {', '.join(h3) or 'none'}"},
        {"hypothesis": "H4", "supported": h4, "detail": f"read from group means; ordering anchored on {first}"},
        {"hypothesis": "direct effects", "supported": None, "detail": f"{n_sig}/{len(e)} significant after Holm within outcome"},
    ]
    return pd.DataFrame(rows)
