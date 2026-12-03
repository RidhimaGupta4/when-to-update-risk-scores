"""Automated guards against data leakage and statistical errors.

Each test encodes one rule from PROTOCOL.md section 6 ("Leakage and overfitting rules").
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dynpred.dgm import DGMParams, simulate
from dynpred.features import FULL_FEATURES, landmark_frame
from dynpred import methods as M

S, W = 2.0, 2.0


@pytest.fixture(scope="module")
def sim():
    return simulate(400, replace(DGMParams(), sd_ou=0.6, visit_regime="informative"), np.random.default_rng(7))


def _perturb_future(visits, s):
    v = visits.copy()
    future = v["t"] > s
    v.loc[future, "y"] = v.loc[future, "y"] + 100.0       # wildly change every future value
    extra = v[future].copy()
    extra["t"] = extra["t"] + 0.001                        # and add extra future visits
    return pd.concat([v, extra]).sort_values(["id", "t"]).reset_index(drop=True)


def test_features_ignore_measurements_after_landmark(sim):
    a = landmark_frame(sim.patients, sim.visits, S, W)
    b = landmark_frame(sim.patients, _perturb_future(sim.visits, S), S, W)
    pd.testing.assert_frame_equal(a[FULL_FEATURES + ["y0"]], b[FULL_FEATURES + ["y0"]])


def test_landmark_set_is_only_patients_at_risk(sim):
    df = landmark_frame(sim.patients, sim.visits, S, W)
    T = sim.patients.set_index("id").loc[df["id"], "T_obs"].to_numpy()
    assert np.all(T > S)
    n_risk = int((sim.patients["T_obs"] > S).sum())
    assert len(df) == n_risk


def test_outcome_only_from_window(sim):
    df = landmark_frame(sim.patients, sim.visits, S, W)
    P = sim.patients.set_index("id").loc[df["id"]]
    expected = ((P["delta"] == 1) & (P["T_obs"] <= S + W)).astype(int).to_numpy()
    assert np.array_equal(df["lm_event"].to_numpy(), expected)
    assert np.all((df["lm_time"] > 0) & (df["lm_time"] <= W + 1e-12))


def test_outcome_columns_never_in_feature_lists():
    for cols in (M.BIO_FEATURES, M.FULL_FEATURES, M.STATIC_FEATURES):
        assert not {"lm_time", "lm_event", "T_obs", "T_event", "delta", "eta_true"} & set(cols)


def test_test_data_fully_followed_up():
    d = simulate(300, DGMParams(), np.random.default_rng(1), censor=False)
    # every patient is either an observed event or followed to the end (8y > s + w = 5y)
    assert np.all((d.patients["delta"] == 1) | (d.patients["T_obs"] >= 8.0 - 1e-9))


def test_ipcw_drops_unknown_outcomes_and_weights_valid(sim):
    df = landmark_frame(sim.patients, sim.visits, S, W)
    km = M.censoring_km(sim.patients)   # fitted on the same (training) cohort only
    d, y, w = M.ipcw_rows(df, km, S, W)
    censored_in_window = (df["lm_event"] == 0) & (df["lm_time"] < W - 1e-12)
    assert len(d) == len(df) - int(censored_in_window.sum())
    assert np.all(w >= 1.0 - 1e-9)


def test_joint_prediction_ignores_future_measurements(sim):
    pytest.importorskip("numpyro")
    from dynpred.joint import predict_joint
    rng = np.random.default_rng(0)
    # a fake posterior with plausible values (prediction logic only; no fitting needed)
    k = 20
    draws = {"beta0": np.zeros(k), "betaX": np.full(k, 0.4), "beta_t": np.full(k, 0.15),
             "sigma_e": np.full(k, 0.5), "log_lambda": np.full(k, -3.5), "kappa": np.full(k, 1.2),
             "gX": np.full(k, 0.3), "gG": np.full(k, 0.3), "alpha": np.full(k, 0.8),
             "Sigma_b": np.tile(np.diag([0.64, 0.0625]), (k, 1, 1))}
    lm = {S: landmark_frame(sim.patients, sim.visits, S, W)}
    a = predict_joint(draws, lm, sim.visits, W, np.random.default_rng(3))
    b = predict_joint(draws, lm, _perturb_future(sim.visits, S), W, np.random.default_rng(3))
    np.testing.assert_allclose(a[S], b[S])
    assert rng is not None


def test_slope_is_stable_for_near_simultaneous_visits():
    from dynpred.features import _history_summary
    t = np.array([0.0, 0.5, 1.0, 1.9990, 1.9995])
    y = np.array([0.0, 0.1, 0.2, 0.3, 5.0])
    out = _history_summary(t, y, 2.0)
    assert abs(out["slope_y"]) < 10            # would be about 9400 per year without the span rule
