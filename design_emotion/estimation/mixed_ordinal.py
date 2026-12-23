"""Cumulative-logit (proportional odds) random-intercept model by Gauss-Hermite quadrature.

Model: P(y_ij <= k | u_j) = logistic(theta_k - x_ij' beta - u_j), u_j ~ N(0, sigma^2),
with ordered thresholds theta_0 < ... < theta_{K-2}. The design ``X`` must not contain an
intercept column (the thresholds take its place). Thresholds are parameterized as
theta_0 and log increments so the ordering always holds. The gradient is analytic; standard
errors come from a finite-difference Hessian of the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp
from scipy.stats import norm


@dataclass
class OrdinalResult:
    """Fitted random-intercept cumulative-logit model."""

    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    thresholds: np.ndarray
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

    def coef(self, name: str) -> tuple[float, float, float]:
        """Return (estimate, standard error, two-sided Wald p) for ``name``."""
        i = self.names.index(name)
        return float(self.params[i]), float(self.bse[i]), float(self.pvalues[i])

    def contrast(self, weights: dict[str, float]) -> tuple[float, float, float]:
        """Wald test of a linear combination sum_k w_k beta_k: (estimate, SE, two-sided p)."""
        w = np.zeros(len(self.names))
        for k, v in weights.items():
            w[self.names.index(k)] = v
        est = float(w @ self.params)
        se = float(np.sqrt(w @ self.cov @ w))
        return est, se, float(2 * norm.sf(abs(est / se)))


def _thresholds(raw: np.ndarray) -> np.ndarray:
    return raw[0] + np.concatenate([[0.0], np.cumsum(np.exp(raw[1:]))])


def fit_ordinal_glmm(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    names: list[str] | None = None,
    n_nodes: int = 30,
) -> OrdinalResult:
    """Fit the model; ``y`` holds integer categories 0..K-1, ``X`` has no intercept column."""
    y = np.asarray(y, dtype=int)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    K = int(y.max()) + 1
    if y.min() != 0 or len(np.unique(y)) != K:
        raise ValueError("y must take every value 0..K-1")
    _, idx = np.unique(np.asarray(groups), return_inverse=True)
    J = int(idx.max()) + 1
    G = sparse.csr_matrix((np.ones(n), (idx, np.arange(n))), shape=(J, n))
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    logw = np.log(weights) - 0.5 * np.log(np.pi)
    top, bottom = y == K - 1, y == 0

    def value_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta, raw, log_s = theta[:p], theta[p : p + K - 1], theta[-1]
        th = _thresholds(raw)
        s = np.exp(log_s)
        u = np.sqrt(2.0) * s * nodes
        eta = (X @ beta)[:, None] + u[None, :]
        th_up = np.where(top, np.inf, th[np.minimum(y, K - 2)])[:, None]
        th_lo = np.where(bottom, -np.inf, th[np.maximum(y - 1, 0)])[:, None]
        z_up, z_lo = th_up - eta, th_lo - eta
        logF_up = np.where(np.isinf(z_up), 0.0, log_expit(np.where(np.isinf(z_up), 0.0, z_up)))
        logF_lo = np.where(np.isinf(z_lo), -np.inf, log_expit(np.where(np.isinf(z_lo), 0.0, z_lo)))
        diff = np.minimum(logF_lo - logF_up, -1e-12)
        logp = logF_up + np.log1p(-np.exp(diff))
        P = np.exp(logp)
        F_up = np.where(np.isinf(z_up), 1.0, expit(np.where(np.isinf(z_up), 0.0, z_up)))
        F_lo = np.where(np.isinf(z_lo), 0.0, expit(np.where(np.isinf(z_lo), 0.0, z_lo)))
        f_up, f_lo = F_up * (1 - F_up), F_lo * (1 - F_lo)
        L = np.asarray(G @ logp) + logw[None, :]
        lj = logsumexp(L, axis=1)
        omega = np.exp(L - lj[:, None])[idx]
        g_eta = -(f_up - f_lo) / P
        g_beta = X.T @ (omega * g_eta).sum(1)
        g_logs = float((omega * g_eta * u[None, :]).sum())
        w_up = (omega * f_up / P).sum(1)
        w_lo = (omega * f_lo / P).sum(1)
        g_th = np.zeros(K - 1)
        np.add.at(g_th, np.minimum(y, K - 2)[~top], w_up[~top])
        np.add.at(g_th, np.maximum(y - 1, 0)[~bottom], -w_lo[~bottom])
        g_raw = np.empty(K - 1)
        g_raw[0] = g_th.sum()
        for j in range(1, K - 1):
            g_raw[j] = np.exp(raw[j]) * g_th[j:].sum()
        return -float(lj.sum()), -np.concatenate([g_beta, g_raw, [g_logs]])

    cum = np.array([np.mean(y <= k) for k in range(K - 1)])
    th0 = np.log(cum / (1 - cum))
    raw0 = np.concatenate([[th0[0]], np.log(np.maximum(np.diff(th0), 1e-2))])
    theta0 = np.concatenate([np.zeros(p), raw0, [np.log(0.3)]])
    bounds = [(None, None)] * (p + K - 1) + [(-7.0, 3.0)]
    opt = minimize(value_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 2000, "maxcor": 20})
    theta = opt.x
    m = len(theta)
    H = np.zeros((m, m))
    for k in range(m):
        h = 1e-5 * max(1.0, abs(theta[k]))
        tp, tm = theta.copy(), theta.copy()
        tp[k] += h
        tm[k] -= h
        H[:, k] = (value_grad(tp)[1] - value_grad(tm)[1]) / (2 * h)
    cov = np.linalg.inv(0.5 * (H + H.T))
    return OrdinalResult(
        names=list(names) if names is not None else [f"x{k}" for k in range(p)],
        params=theta[:p],
        cov=cov[:p, :p],
        thresholds=_thresholds(theta[p : p + K - 1]),
        sigma=float(np.exp(theta[-1])),
        loglik=float(-opt.fun),
        n_obs=n,
        n_groups=J,
        converged=bool(opt.success or np.max(np.abs(opt.jac)) < 1e-3),
    )
