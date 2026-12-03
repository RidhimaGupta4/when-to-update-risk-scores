"""Landmark data sets and features.

LEAKAGE RULE (enforced here and tested in tests/test_leakage.py):
    A prediction made at landmark time s may use
        * baseline covariates X, G
        * biomarker measurements taken at times t <= s
        * the fact that the patient is still event-free at s
    and NOTHING else.  In particular: no measurement after s, no information on
    censoring after s, and no use of the outcome window (s, s+w].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BIO_FEATURES = ["X", "G", "last_y", "slope_y"]
VISIT_FEATURES = ["n_visits_1y", "time_since_last"]
FULL_FEATURES = BIO_FEATURES + VISIT_FEATURES
STATIC_FEATURES = ["X", "G", "y0"]
MIN_SLOPE_SPAN = 0.25   # years (3 months); fixed in the protocol


def _history_summary(t: np.ndarray, y: np.ndarray, s: float) -> dict:
    keep = t <= s
    t, y = t[keep], y[keep]
    if t.size == 0:  # cannot happen in the DGM (visit at t=0 always) but kept for safety
        return {"last_y": np.nan, "slope_y": 0.0, "n_visits_1y": 0, "time_since_last": np.nan, "y0": np.nan}
    # Recent slope: OLS over the last (up to) 4 values; if they span < MIN_SLOPE_SPAN,
    # extend back to earlier values until they do.  Without this rule, two
    # measurements taken almost at the same moment (common under informative
    # visiting) give absurd slopes (found in development: -1622 per year).
    k = min(4, t.size)
    while k < t.size and (t[-1] - t[-k]) < MIN_SLOPE_SPAN:
        k += 1
    tt, yy = t[-k:], y[-k:]
    if k >= 2 and (tt[-1] - tt[0]) >= MIN_SLOPE_SPAN:
        slope = float(np.polyfit(tt, yy, 1)[0])
    else:
        slope = 0.0
    return {
        "last_y": float(y[-1]),
        "slope_y": slope,
        "n_visits_1y": int(np.sum(t > s - 1.0)),
        "time_since_last": float(s - t[-1]),
        "y0": float(y[0]),
    }


def landmark_frame(patients: pd.DataFrame, visits: pd.DataFrame, s: float, w: float) -> pd.DataFrame:
    """Build the landmark data set at time s with prediction window w.

    Rows: patients still event-free AND uncensored at s (T_obs > s).
    Outcome columns (never used as features):
        lm_time  = min(T_obs, s + w) - s     time from landmark, administratively censored at w
        lm_event = 1 if the event happens in (s, s + w] and is observed
    """
    at_risk = patients[patients["T_obs"] > s]
    vis = visits[visits["id"].isin(at_risk["id"])]
    groups = {pid: (g["t"].to_numpy(), g["y"].to_numpy()) for pid, g in vis.groupby("id", sort=False)}
    rows = []
    for r in at_risk.itertuples(index=False):
        t, y = groups.get(r.id, (np.array([]), np.array([])))
        feats = _history_summary(t, y, s)
        end = min(r.T_obs, s + w)
        rows.append({"id": r.id, "X": r.X, "G": r.G, **feats,
                     "lm_time": end - s,
                     "lm_event": int(r.delta == 1 and r.T_obs <= s + w)})
    return pd.DataFrame(rows)


def baseline_frame(patients: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with baseline-only covariates (for the static model)."""
    y0 = visits[visits["t"] == 0.0].set_index("id")["y"]
    out = patients[["id", "X", "G", "T_obs", "delta"]].copy()
    out["y0"] = out["id"].map(y0).to_numpy()
    return out
