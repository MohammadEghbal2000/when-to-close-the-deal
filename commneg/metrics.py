"""Calibration, discrimination and the constrained logistic gate fit.

Rounds within one negotiation are correlated, so every confidence interval
resamples NEGOTIATIONS (cluster bootstrap), never single rounds.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, beta as beta_dist


def ece_equal_mass(conf, y, bins=10):
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    order = np.argsort(conf, kind="stable")
    parts = np.array_split(order, bins)
    return float(sum(len(p) / len(conf) * abs(conf[p].mean() - y[p].mean()) for p in parts if len(p)))


def overconfidence_gap(conf, y):
    return float(np.mean(conf) - np.mean(y))


def auc(score, y):
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap(groups, stat_fn, n_boot=1000, seed=0):
    """groups: list of per-negotiation arrays/tuples; stat_fn(list_of_groups) -> float."""
    rng = np.random.default_rng(seed)
    G = len(groups)
    vals = [stat_fn([groups[i] for i in rng.integers(G, size=G)]) for _ in range(n_boot)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def fit_logistic(X, y, nonneg=None, l2=1e-4):
    """Max-likelihood logistic regression with optional sign constraints.
    X must include an intercept column. nonneg: list of bools per column (True -> coef >= 0)."""
    X, y = np.asarray(X, float), np.asarray(y, float)

    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - y * z) / len(y) + l2 * b[1:] @ b[1:])

    def grad(b):
        p = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (p - y) / len(y)
        g[1:] += 2 * l2 * b[1:]
        return g

    bounds = [(0, None) if (nonneg and nonneg[j]) else (None, None) for j in range(X.shape[1])]
    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B", bounds=bounds)
    return res.x


def clopper_pearson_upper(k, n, alpha=0.05):
    """One-sided upper (1-alpha) bound on a binomial rate."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1 - alpha, k + 1, n - k))


def risk_controlled_threshold(conf, err, max_risk=0.10, alpha=0.05, min_n=30):
    """Smallest tau such that the upper (1-alpha) bound of the error rate among
    rounds with conf >= tau is <= max_risk (Geifman & El-Yaniv 2017 style)."""
    conf, err = np.asarray(conf), np.asarray(err)
    for tau in np.unique(np.round(conf, 3)):
        sel = conf >= tau
        n = int(sel.sum())
        if n < min_n:
            break
        if clopper_pearson_upper(int(err[sel].sum()), n, alpha) <= max_risk:
            return float(tau)
    return 1.01        # no threshold achieves the risk target -> never full mode
