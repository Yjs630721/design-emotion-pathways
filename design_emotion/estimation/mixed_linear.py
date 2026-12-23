"""Linear random-intercept model fitted by profile likelihood (ML or REML).

Model: y_ij = x_ij' beta + u_j + e_ij, u_j ~ N(0, tau^2), e_ij ~ N(0, sigma^2).
With lambda = tau^2 / sigma^2 the within-cluster precision is
V_j^{-1} = sigma^{-2} (I - c_j 1 1'), c_j = lambda / (1 + n_j lambda), so every quantity
is computed from cluster sums and the likelihood is profiled over lambda alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm


@dataclass
class LMMResult:
    """Fitted random-intercept linear model."""

    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    sigma2: float
    tau2: float
    loglik: float
    method: str
    n_obs: int
    n_groups: int
    extra: dict = field(default_factory=dict)

    @property
    def bse(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def zvalues(self) -> np.ndarray:
        return self.params / self.bse

    @property
    def pvalues(self) -> np.ndarray:
        return 2 * norm.sf(np.abs(self.zvalues))

    @property
    def icc(self) -> float:
        return self.tau2 / (self.tau2 + self.sigma2)

    def coef(self, name: str) -> tuple[float, float, float]:
        """Return (estimate, standard error, two-sided Wald p) for ``name``."""
        i = self.names.index(name)
        return float(self.params[i]), float(self.bse[i]), float(self.pvalues[i])


def _cluster_index(groups: np.ndarray) -> tuple[np.ndarray, int]:
    _, idx = np.unique(groups, return_inverse=True)
    return idx, int(idx.max()) + 1


def _gls_pieces(lam: float, X: np.ndarray, y: np.ndarray, idx: np.ndarray, J: int, sums: dict):
    n_j = sums["n"]
    c = lam / (1.0 + n_j * lam)
    sx, sy = sums["sx"], sums["sy"]
    XtWX = sums["XtX"] - (sx * c[:, None]).T @ sx
    XtWy = sums["Xty"] - (sx * (c * sy)[:, None]).sum(0)
    beta = np.linalg.solve(XtWX, XtWy)
    r = y - X @ beta
    sr = np.bincount(idx, weights=r, minlength=J)
    Q = float(r @ r - (c * sr**2).sum())
    logdet = float(np.log1p(n_j * lam).sum())
    return beta, XtWX, Q, logdet


def fit_lmm(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    names: list[str] | None = None,
    method: str = "reml",
    log_lambda_bounds: tuple[float, float] = (-18.0, 6.0),
) -> LMMResult:
    """Fit the random-intercept model.

    Args:
        y: outcome, shape (n,).
        X: fixed-effect design including the intercept column, shape (n, p).
        groups: cluster labels, shape (n,).
        method: ``"reml"`` or ``"ml"``.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    idx, J = _cluster_index(np.asarray(groups))
    sums = {
        "n": np.bincount(idx, minlength=J).astype(float),
        "sx": np.vstack([np.bincount(idx, weights=X[:, k], minlength=J) for k in range(p)]).T,
        "sy": np.bincount(idx, weights=y, minlength=J),
        "XtX": X.T @ X,
        "Xty": X.T @ y,
    }
    if method not in ("ml", "reml"):
        raise ValueError("method must be 'ml' or 'reml'")

    def negloglik(theta: float) -> float:
        lam = float(np.exp(theta))
        _, XtWX, Q, logdet = _gls_pieces(lam, X, y, idx, J, sums)
        if method == "ml":
            s2 = Q / n
            return 0.5 * (n * np.log(2 * np.pi * s2) + logdet + n)
        s2 = Q / (n - p)
        _, ld = np.linalg.slogdet(XtWX)
        return 0.5 * ((n - p) * np.log(2 * np.pi * s2) + logdet + ld + (n - p))

    opt = minimize_scalar(negloglik, bounds=log_lambda_bounds, method="bounded", options={"xatol": 1e-8})
    lam = float(np.exp(opt.x))
    beta, XtWX, Q, _ = _gls_pieces(lam, X, y, idx, J, sums)
    s2 = Q / (n if method == "ml" else n - p)
    cov = s2 * np.linalg.inv(XtWX)
    return LMMResult(
        names=list(names) if names is not None else [f"x{k}" for k in range(p)],
        params=beta,
        cov=cov,
        sigma2=float(s2),
        tau2=float(lam * s2),
        loglik=float(-opt.fun),
        method=method,
        n_obs=n,
        n_groups=J,
    )
