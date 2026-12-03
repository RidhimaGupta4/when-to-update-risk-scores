"""One repetition of one scenario: simulate -> fit (training only) -> predict -> score (test only)."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import methods as M
from .dgm import DGMParams, simulate, true_eta_at
from .features import BIO_FEATURES, FULL_FEATURES, baseline_frame, landmark_frame
from .metrics import all_metrics

ORACLE_FEATURES = ["X", "G", "eta_true"]


def scenario_params(cfg: dict, trajectory: str, visits: str) -> DGMParams:
    p = DGMParams()
    p = replace(p, **cfg["factors"]["trajectory"][trajectory])
    p = replace(p, **cfg["factors"]["visits"][visits])
    return p


def _landmarks(sim, landmarks, w, with_oracle=True):
    frames = {}
    for s in landmarks:
        df = landmark_frame(sim.patients, sim.visits, s, w)
        if with_oracle:
            eta = true_eta_at(sim, s)
            df["eta_true"] = eta[df["id"].to_numpy()]
        frames[s] = df
    return frames


def run_rep(cfg: dict, trajectory: str, visits: str, n_train: int, rep: int, seed_seq: np.random.SeedSequence,
            include_bayes: bool, only_bayes: bool = False, bayes_engine: str = "numpyro") -> pd.DataFrame:
    """Return one row per (test_set, method, landmark) with all performance measures."""
    landmarks, w = cfg["landmarks"], cfg["window"]
    p_train = scenario_params(cfg, trajectory, visits)
    other = "informative" if visits == "regular" else "regular"
    p_transport = replace(p_train, visit_regime=other)

    s_train, s_test, s_transport, s_fit = seed_seq.spawn(4)
    train = simulate(n_train, p_train, np.random.default_rng(s_train), censor=True)
    tests = {
        "internal": simulate(cfg["sample_sizes"]["test"], p_train, np.random.default_rng(s_test), censor=False),
        "transport": simulate(cfg["sample_sizes"]["test"], p_transport, np.random.default_rng(s_transport), censor=False),
    }

    base_tr = baseline_frame(train.patients, train.visits)
    lm_tr = _landmarks(train, landmarks, w)
    lm_te = {k: _landmarks(v, landmarks, w) for k, v in tests.items()}
    fit_seed = int(s_fit.generate_state(1)[0] % (2**31 - 1))
    timings, preds, extra = {}, {k: {} for k in tests}, {}

    if only_bayes:      # same data and seeds; core methods already scored in the core run
        assert include_bayes
    M.COX_FALLBACKS.clear()
    t0 = time.time()
    cox_static = M.fit_static_cox(base_tr) if not only_bayes else None
    for k in tests:
        if not only_bayes:
            preds[k]["static_cox"] = M.predict_static_cox(cox_static, lm_te[k], w)
    timings["static_cox"] = time.time() - t0

    core_cox = () if only_bayes else (("lm_cox_bio", BIO_FEATURES), ("lm_cox_full", FULL_FEATURES),
                                      ("oracle", ORACLE_FEATURES))
    for name, cols in core_cox:
        t0 = time.time()
        mods = M.fit_lm_cox(lm_tr, cols)
        for k in tests:
            preds[k][name] = M.predict_lm_cox(mods, lm_te[k], cols, w)
        timings[name] = time.time() - t0

    km = M.censoring_km(base_tr)
    core_gbm = () if only_bayes else (("gbm_bio", BIO_FEATURES), ("gbm_full", FULL_FEATURES))
    for name, cols in core_gbm:
        t0 = time.time()
        mods = M.fit_gbm(lm_tr, km, cols, w, seed=fit_seed)
        extra[name] = {s: m.chosen_config_ for s, m in mods.items()}
        for k in tests:
            preds[k][name] = M.predict_gbm(mods, lm_te[k], cols)
        timings[name] = time.time() - t0

    diag = {}
    if include_bayes:
        from .joint import fit_joint, fit_joint_stan, predict_joint
        t0 = time.time()
        fitter = fit_joint_stan if bayes_engine == "stan" else fit_joint
        draws = fitter(train.patients, train.visits, seed=fit_seed)
        diag = draws["diagnostics"]
        rng_pred = np.random.default_rng(fit_seed + 1)
        for k, sim in tests.items():
            preds[k]["joint_bayes"] = predict_joint(draws, lm_te[k], sim.visits, w, rng_pred)
        timings["joint_bayes"] = time.time() - t0

    n_fallback = len(M.COX_FALLBACKS)
    M.COX_FALLBACKS.clear()
    rows = []
    for k in tests:
        for method, by_s in preds[k].items():
            for s in landmarks:
                df = lm_te[k][s]
                m = all_metrics(df["lm_event"].to_numpy(), by_s[s], df["G"].to_numpy())
                rows.append({"trajectory": trajectory, "visits": visits, "n_train": n_train, "rep": rep,
                             "test_set": k, "method": method, "landmark": s,
                             "fit_seconds": timings[method], "cox_step_fallbacks": n_fallback, **m,
                             **({f"stan_{a}": b for a, b in diag.items()} if method == "joint_bayes" else {})})
    return pd.DataFrame(rows)
