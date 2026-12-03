"""Prediction methods compared in the simulation study.

Every method exposes the same interface:

    fit(train)            -> fitted object (uses TRAINING data only)
    predict(fitted, test_landmark_frames) -> {s: risk array aligned with frame rows}

Methods
    static_cox     Cox PH fitted once at baseline (X, G, first biomarker value).
                   Risk in (s, s+w] given survival to s = 1 - S(s+w|z)/S(s|z).
    lm_cox_bio     Landmark Cox, one model per landmark: X, G, last value, recent slope.
    lm_cox_full    lm_cox_bio + visit-process features (visits in last year,
                   time since last visit)  -> can exploit informative presence.
    gbm_bio        Gradient boosting (IPCW-weighted classification of the window
                   outcome) with the bio features.
    gbm_full       Same with the full feature set.
    joint_bayes    Bayesian shared-random-effects joint model (Stan), see joint.py.
    oracle         Landmark Cox using the TRUE hidden state at s (reference ceiling,
                   not a competitor: eta is never observed in practice).
"""
from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError, ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .features import BIO_FEATURES, FULL_FEATURES, STATIC_FEATURES

COX_PENALIZER = 1e-4   # tiny ridge, only for numerical stability; fixed in the protocol
GBM_LEARNING_RATE = 0.05
GBM_DEPTHS = [2, 3]
GBM_ITERS = [100, 250]          # evaluated from ONE fit per depth via staged predictions:
                                # without row subsampling boosting is deterministic, so the
                                # 100-iteration model is exactly the first 100 iterations of the 250 one.
GBM_MIN_LEAF = 20
GBM_GRID = [{"learning_rate": GBM_LEARNING_RATE, "max_depth": d, "max_iter": it, "min_samples_leaf": GBM_MIN_LEAF}
            for d, it in product(GBM_DEPTHS, GBM_ITERS)]
GBM_INNER_FOLDS = 3


# --------------------------------------------------------------------------- Cox
COX_FALLBACKS: list[str] = []   # every use of the fallback is recorded and reported


def _fit_cox(df: pd.DataFrame, cols: list[str], duration: str, event: str) -> CoxPHFitter:
    """Cox PH by Newton-Raphson, with a guarded fallback.

    Two failure modes were seen in the final runs (see DEVIATIONS.md):
      * Newton-Raphson raises ConvergenceError (NaN step), and
      * Newton-Raphson silently diverges and only WARNS ("failed to converge"),
        returning absurd coefficients (log-likelihood -37,419 instead of -1,768).
    In both cases the fit is redone with lifelines' documented remedy, a smaller step.
    The step size changes only the path, not the maximum-likelihood estimate
    (tests/test_correctness.py::test_cox_fallback_same_estimate).  If the fallback
    also fails, the error is raised: a failed fit is never silently used.
    """
    data = df[cols + [duration, event]]

    def attempt(**fit_options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cph = CoxPHFitter(penalizer=COX_PENALIZER)
            cph.fit(data, duration_col=duration, event_col=event, **fit_options)
        bad = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        return cph, bad

    try:
        cph, bad = attempt()
        if not bad:
            return cph
        reason = "warning"
    except ConvergenceError:
        reason = "error"
    cph, bad = attempt(fit_options={"step_size": 0.1, "max_steps": 1000})
    if bad:
        raise ConvergenceError(f"Cox fit did not converge even with step_size=0.1 ({cols})")
    COX_FALLBACKS.append(f"{reason}: {len(cols)} covariates, n={len(df)}")
    return cph


def _surv_at(cph: CoxPHFitter, X: pd.DataFrame, times: list[float]) -> np.ndarray:
    sf = cph.predict_survival_function(X, times=times)
    return sf.to_numpy()  # (len(times), n)


def fit_static_cox(base_train: pd.DataFrame) -> CoxPHFitter:
    return _fit_cox(base_train, STATIC_FEATURES, "T_obs", "delta")


def predict_static_cox(cph: CoxPHFitter, lm_test: dict[float, pd.DataFrame], w: float) -> dict[float, np.ndarray]:
    out = {}
    for s, df in lm_test.items():
        S = _surv_at(cph, df[STATIC_FEATURES], [s, s + w])
        out[s] = np.clip(1.0 - S[1] / np.maximum(S[0], 1e-12), 1e-6, 1 - 1e-6)
    return out


def fit_lm_cox(lm_train: dict[float, pd.DataFrame], cols: list[str]) -> dict[float, CoxPHFitter]:
    return {s: _fit_cox(df, cols, "lm_time", "lm_event") for s, df in lm_train.items()}


def predict_lm_cox(models: dict[float, CoxPHFitter], lm_test: dict[float, pd.DataFrame],
                   cols: list[str], w: float) -> dict[float, np.ndarray]:
    out = {}
    for s, df in lm_test.items():
        S = _surv_at(models[s], df[cols], [w])[0]
        out[s] = np.clip(1.0 - S, 1e-6, 1 - 1e-6)
    return out


# --------------------------------------------------------------------------- GBM with IPCW
def censoring_km(base_train: pd.DataFrame) -> KaplanMeierFitter:
    """Kaplan-Meier estimate of the censoring distribution (training data only)."""
    km = KaplanMeierFitter()
    km.fit(base_train["T_obs"], event_observed=1 - base_train["delta"])
    return km


def ipcw_rows(df: pd.DataFrame, km: KaplanMeierFitter, s: float, w: float) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Binary window outcome with inverse-probability-of-censoring weights.

    Rows censored inside (s, s+w] have unknown outcome and are dropped; the
    remaining rows are up-weighted by 1 / P(still uncensored | uncensored at s).
    Valid because censoring is independent of covariates in the DGM.
    """
    full_window = df["lm_time"] >= w - 1e-12
    event = df["lm_event"] == 1
    keep = (event | full_window).to_numpy()
    d = df.loc[keep].reset_index(drop=True)
    Gs = float(km.predict(s))
    t_eval = np.where(d["lm_event"] == 1, s + d["lm_time"] - 1e-9, s + w)
    Gt = km.predict(t_eval).to_numpy()
    wts = Gs / np.maximum(Gt, 1e-3)
    return d, d["lm_event"].to_numpy(), wts


def _weighted_logloss(y, p, wts):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.sum(wts * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(wts))


def fit_gbm(lm_train: dict[float, pd.DataFrame], km: KaplanMeierFitter, cols: list[str], w: float,
            seed: int) -> dict[float, HistGradientBoostingClassifier]:
    """Per-landmark gradient boosting; hyper-parameters tuned by grouped inner CV
    on the TRAINING landmark set only (folds grouped by patient id)."""
    models = {}
    for s, df in lm_train.items():
        d, y, wts = ipcw_rows(df, km, s, w)
        X = d[cols].to_numpy()
        gkf = GroupKFold(n_splits=GBM_INNER_FOLDS)
        losses = {(dep, it): [] for dep in GBM_DEPTHS for it in GBM_ITERS}
        for tr, va in gkf.split(X, y, groups=d["id"].to_numpy()):
            for dep in GBM_DEPTHS:
                m = HistGradientBoostingClassifier(random_state=seed, early_stopping=False,
                                                   learning_rate=GBM_LEARNING_RATE, max_depth=dep,
                                                   max_iter=max(GBM_ITERS), min_samples_leaf=GBM_MIN_LEAF)
                m.fit(X[tr], y[tr], sample_weight=wts[tr])
                for it_done, proba in enumerate(m.staged_predict_proba(X[va]), start=1):
                    if it_done in GBM_ITERS:
                        losses[(dep, it_done)].append(_weighted_logloss(y[va], proba[:, 1], wts[va]))
        (bd, bi) = min(losses, key=lambda k: np.mean(losses[k]))
        best = {"learning_rate": GBM_LEARNING_RATE, "max_depth": bd, "max_iter": bi, "min_samples_leaf": GBM_MIN_LEAF}
        m = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **best)
        m.fit(X, y, sample_weight=wts)
        m.chosen_config_ = best
        models[s] = m
    return models


def predict_gbm(models, lm_test, cols) -> dict[float, np.ndarray]:
    return {s: np.clip(models[s].predict_proba(df[cols].to_numpy())[:, 1], 1e-6, 1 - 1e-6)
            for s, df in lm_test.items()}
