"""Logistic random-intercept model by maximum marginal likelihood with Gauss-Hermite quadrature.

Model: logit P(y_ij = 1 | u_j) = x_ij' beta + u_j, u_j ~ N(0, sigma^2).
The cluster likelihood integral over u_j is evaluated with K Gauss-Hermite nodes; the gradient
is analytic, and standard errors come from a finite-difference Hessian of that gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp
from scipy.stats import norm


@dataclass
class GLMMResult:
    """Fitted random-intercept logistic model."""

    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    sigma: float
    loglik: float
    n_obs: int
    n_groups: int
    converged: bool

    @property
    def bse(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def pvalues(self) -> np.ndarray:
        return 2 * norm.sf(np.abs(self.params / self.bse))

    @property
    def icc_latent(self) -> float:
        """Latent-scale intraclass correlation, sigma^2 / (sigma^2 + pi^2 / 3)."""
        return self.sigma**2 / (self.sigma**2 + np.pi**2 / 3)

    def coef(self, name: str) -> tuple[float, float, float]:
        """Return (estimate, standard error, two-sided Wald p) for ``name``."""
        i = self.names.index(name)
        return float(self.params[i]), float(self.bse[i]), float(self.pvalues[i])


def _logit_start(y: np.ndarray, X: np.ndarray, iters: int = 25) -> np.ndarray:
    """Ordinary logistic regression by IRLS, used for starting values."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ beta)
        w = np.clip(p * (1 - p), 1e-9, None)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def fit_glmm_logit(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    names: list[str] | None = None,
    n_nodes: int = 30,
    start: np.ndarray | None = None,
    compute_se: bool = True,
) -> GLMMResult:
    """Fit the random-intercept logistic model; parameters are (beta, log sigma).

    Args:
        start: optional starting vector (beta, log sigma), e.g. from a previous fit.
        compute_se: skip the Hessian when only point estimates are needed (bootstrap refits).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    _, idx = np.unique(np.asarray(groups), return_inverse=True)
    J = int(idx.max()) + 1
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    logw = np.log(weights) - 0.5 * np.log(np.pi)

    G = sparse.csr_matrix((np.ones(n), (idx, np.arange(n))), shape=(J, n))

    def cluster_sum(a: np.ndarray) -> np.ndarray:
        return np.asarray(G @ a)

    def value_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta, log_s = theta[:p], theta[p]
        s = np.exp(log_s)
        u = np.sqrt(2.0) * s * nodes
        eta = (X @ beta)[:, None] + u[None, :]
        ll_ik = y[:, None] * log_expit(eta) + (1 - y)[:, None] * log_expit(-eta)
        L = cluster_sum(ll_ik) + logw[None, :]
        lj = logsumexp(L, axis=1)
        omega = np.exp(L - lj[:, None])
        resid = y[:, None] - expit(eta)
        wres = (omega[idx] * resid)
        g_beta = X.T @ wres.sum(1)
        g_logs = float((wres * u[None, :]).sum())
        return -float(lj.sum()), -np.concatenate([g_beta, [g_logs]])

    theta0 = np.asarray(start, dtype=float) if start is not None else np.concatenate([_logit_start(y, X), [np.log(0.5)]])
    theta0[p] = np.clip(theta0[p], -7.0, 2.5)
    # log sigma is bounded (sigma in [9e-4, 20]) so a degenerate resample cannot overflow.
    bounds = [(None, None)] * p + [(-7.0, 3.0)]
    opt = minimize(
        value_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
        options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 1000, "maxcor": 20},
    )
    theta = opt.x
    if not compute_se:
        nan = np.full((p, p), np.nan)
        return GLMMResult(list(names) if names is not None else [f"x{k}" for k in range(p)], theta[:p], nan, float(np.exp(theta[p])), float(-opt.fun), n, J, bool(opt.success))
    H = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        h = 1e-5 * max(1.0, abs(theta[k]))
        tp, tm = theta.copy(), theta.copy()
        tp[k] += h
        tm[k] -= h
        H[:, k] = (value_grad(tp)[1] - value_grad(tm)[1]) / (2 * h)
    H = 0.5 * (H + H.T)
    cov_full = np.linalg.inv(H)
    return GLMMResult(
        names=list(names) if names is not None else [f"x{k}" for k in range(p)],
        params=theta[:p],
        cov=cov_full[:p, :p],
        sigma=float(np.exp(theta[p])),
        loglik=float(-opt.fun),
        n_obs=n,
        n_groups=J,
        converged=bool(opt.success or np.max(np.abs(opt.jac)) < 1e-3),
    )
