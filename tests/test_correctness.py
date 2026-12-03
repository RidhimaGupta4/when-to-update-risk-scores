"""Checks that the simulator and the performance measures are computed correctly."""
from dataclasses import replace

import numpy as np
from sklearn.metrics import roc_auc_score

from dynpred.dgm import DGMParams, simulate
from dynpred.metrics import auc, calibration, net_benefit


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500) + 0.3 * y
    assert abs(auc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_calibration_of_perfect_predictions():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    c = calibration(y, p)
    assert abs(c["cal_slope"] - 1) < 0.03
    assert abs(c["cal_intercept"]) < 0.02
    assert abs(c["oe_ratio"] - 1) < 0.02


def test_net_benefit_treat_none_is_zero():
    y = np.array([0, 1, 0, 1])
    assert net_benefit(y, np.zeros(4), 0.2) == 0.0


def test_event_time_inversion_matches_exponential():
    # kappa = 1, alpha = 0, no covariate effects -> constant hazard lam -> T ~ Exp(lam)
    p = replace(DGMParams(), kappa=1.0, alpha=0.0, gX=0.0, gG=0.0, lam=0.2, dropout_rate=0.0)
    d = simulate(40_000, p, np.random.default_rng(2), censor=False)
    surv_3 = np.mean(d.patients["T_event"] > 3.0)
    assert abs(surv_3 - np.exp(-0.2 * 3.0)) < 0.01


def test_minority_group_is_measured_less():
    d = simulate(4000, DGMParams(), np.random.default_rng(3), censor=False)
    v = d.visits[d.visits["t"] <= 3].groupby("id").size()
    g = d.patients.set_index("id")["G"]
    assert v[g == 1].mean() < 0.7 * v[g == 0].mean()


def test_informative_visits_follow_hidden_state():
    p = replace(DGMParams(), visit_regime="informative")
    d = simulate(3000, p, np.random.default_rng(4), censor=False)
    k = int(round(2.0 / 0.01))
    eta2 = d.eta_grid[:, k]
    n_vis = d.visits[(d.visits["t"] > 1.5) & (d.visits["t"] <= 2.5)].groupby("id").size().reindex(range(3000), fill_value=0)
    alive = d.patients["T_event"].to_numpy() > 2.5
    assert np.corrcoef(eta2[alive], n_vis.to_numpy()[alive])[0, 1] > 0.2


def test_staged_gbm_equals_separate_fit():
    """Justifies evaluating the 100-iteration grid point from the 250-iteration fit."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(5)
    X = rng.normal(size=(600, 4)); y = (rng.random(600) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    w = rng.uniform(1, 2, 600)
    a = HistGradientBoostingClassifier(max_iter=250, max_depth=3, learning_rate=0.05, early_stopping=False,
                                       random_state=0).fit(X, y, sample_weight=w)
    b = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05, early_stopping=False,
                                       random_state=0).fit(X, y, sample_weight=w)
    staged = list(a.staged_predict_proba(X))[99][:, 1]
    np.testing.assert_allclose(staged, b.predict_proba(X)[:, 1], rtol=1e-10, atol=1e-12)


def test_cox_fallback_same_estimate():
    """A smaller Newton step converges to the same maximum-likelihood estimate."""
    import warnings
    from lifelines import CoxPHFitter
    from dynpred.features import landmark_frame, FULL_FEATURES
    d = simulate(1500, replace(DGMParams(), visit_regime="informative"), np.random.default_rng(9))
    lm = landmark_frame(d.patients, d.visits, 2.0, 2.0)
    data = lm[FULL_FEATURES + ["lm_time", "lm_event"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = CoxPHFitter(penalizer=1e-4).fit(data, "lm_time", "lm_event").params_
        b = CoxPHFitter(penalizer=1e-4).fit(data, "lm_time", "lm_event",
                                            fit_options={"step_size": 0.1, "max_steps": 1000}).params_
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-4)  # optimiser stopping tolerance


def test_silent_cox_divergence_is_caught():
    """Regression test: lifelines once diverged with only a WARNING (absurd coefficients,
    log-likelihood -37,419).  The guarded fitter must detect it and fall back."""
    import yaml
    from dynpred import methods as M
    from dynpred.features import FULL_FEATURES
    from dynpred.simulation import _landmarks, scenario_params
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/protocol.yaml").read_text())
    s_tr = np.random.SeedSequence([20261203, 3, 89]).spawn(4)[0]
    tr = simulate(2000, scenario_params(cfg, "linear", "informative"), np.random.default_rng(s_tr))
    df = _landmarks(tr, [1.0], 2.0)[1.0]
    M.COX_FALLBACKS.clear()
    cph = M._fit_cox(df, FULL_FEATURES, "lm_time", "lm_event")
    assert len(M.COX_FALLBACKS) == 1
    assert cph.log_likelihood_ > -2000 and np.all(np.abs(cph.params_.to_numpy()) < 5)
