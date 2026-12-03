"""Performance measures (pre-specified in PROTOCOL.md).

All measures are computed on independent TEST data in which every landmark
outcome is fully observed (complete follow-up), so no censoring adjustment is
needed and no test information is ever used for fitting.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

NB_THRESHOLDS = (0.10, 0.15, 0.20)
PRIMARY_THRESHOLD = 0.15


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def scaled_brier(y, p) -> float:
    """1 - Brier / Brier(null model predicting the observed prevalence)."""
    ref = np.mean(y) * (1 - np.mean(y))
    return float(1 - brier(y, p) / ref) if ref > 0 else np.nan


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logistic_fit(y, lp, offset=False):
    """Maximum likelihood logistic regression of y on lp.
    offset=False -> returns (intercept, slope)   [calibration slope]
    offset=True  -> returns intercept with lp as offset   [calibration-in-the-large]"""
    if offset:
        def nll(a):
            eta = a[0] + lp
            return np.sum(np.logaddexp(0, eta) - y * eta)
        return float(minimize(nll, x0=[0.0], method="BFGS").x[0])

    def nll(b):
        eta = b[0] + b[1] * lp
        return np.sum(np.logaddexp(0, eta) - y * eta)
    res = minimize(nll, x0=[0.0, 1.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def calibration(y, p) -> dict:
    lp = _logit(p)
    if y.sum() == 0 or y.sum() == len(y):
        return {"cal_intercept": np.nan, "cal_slope": np.nan, "oe_ratio": np.nan}
    a = _logistic_fit(y, lp, offset=True)
    _, b = _logistic_fit(y, lp, offset=False)
    return {"cal_intercept": a, "cal_slope": b, "oe_ratio": float(np.mean(y) / np.mean(p))}


def net_benefit(y, p, thr) -> float:
    n = len(y)
    pos = p >= thr
    tp = np.sum(pos & (y == 1))
    fp = np.sum(pos & (y == 0))
    return float(tp / n - fp / n * thr / (1 - thr))


def all_metrics(y, p, g) -> dict:
    """Overall metrics + minority-group (g == 1) metrics."""
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(g)
    out = {"n": len(y), "prevalence": float(np.mean(y)), "mean_risk": float(np.mean(p)),
           "auc": auc(y, p), "brier": brier(y, p), "scaled_brier": scaled_brier(y, p)}
    out.update(calibration(y, p))
    for t in NB_THRESHOLDS:
        out[f"nb_{int(t * 100)}"] = net_benefit(y, p, t)
    for grp, mask in (("min", g == 1), ("maj", g == 0)):
        out[f"auc_{grp}"] = auc(y[mask], p[mask])
        c = calibration(y[mask], p[mask])
        out[f"cal_intercept_{grp}"] = c["cal_intercept"]
        out[f"cal_slope_{grp}"] = c["cal_slope"]
        out[f"oe_{grp}"] = c["oe_ratio"]
    return out
