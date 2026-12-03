"""Data-generating mechanism (DGM) for the simulation study.

Each simulated patient has a hidden health state eta_i(t) that drifts over time.
The hidden state drives (i) the hazard of the clinical event and (ii), in the
"informative" visit regime, how often the patient is measured.

    eta_i(t) = b0 + bX * X_i + u0_i + (b_t + u1_i) * t + z_i(t)

    (u0_i, u1_i) ~ N(0, diag(sd_u0^2, sd_u1^2))           random intercept / slope
    z_i(t)       ~ Ornstein-Uhlenbeck(theta, sd_ou)         0 in the "linear" scenario

    hazard_i(t) = lam * kappa * t^(kappa-1) * exp(gX*X_i + gG*G_i + alpha*eta_i(t))

    Y_ij = eta_i(t_ij) + eps_ij,  eps_ij ~ N(0, sd_eps^2)   noisy biomarker

Visit (measurement) process
    regular     : every `visit_gap` years (doubled for the minority group), small jitter
    informative : Poisson process, intensity = base_rate * exp(psi * (eta_i(t) - c)),
                  halved for the minority group (less access to care)

Everything is simulated on a fine time grid (dt = 0.01 years) so that the
non-linear (OU) scenario is handled exactly like the linear one.  Event times are
drawn by inverting the cumulative hazard on that grid.

The true hidden state at any time is returned so that an *oracle* reference
model (which knows eta_i(s)) can be fitted.  The oracle is a ceiling, never a
competitor: no real analyst observes eta.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DT = 0.01
T_MAX = 8.0


@dataclass(frozen=True)
class DGMParams:
    # hidden state
    b0: float = 0.0
    bX: float = 0.4
    b_t: float = 0.15
    sd_u0: float = 0.8
    sd_u1: float = 0.25
    ou_theta: float = 1.0
    sd_ou: float = 0.0          # 0 -> linear trajectories; >0 -> non-linear drift
    sd_eps: float = 0.5
    # event model
    lam: float = 0.03
    kappa: float = 1.2
    gX: float = 0.3
    gG: float = 0.3
    alpha: float = 0.8
    # population
    p_minority: float = 0.15
    # visits
    visit_regime: str = "regular"    # "regular" | "informative"
    visit_gap: float = 0.5           # regular regime, majority group
    visit_jitter: float = 0.05
    base_rate: float = 2.0           # informative regime, visits per year at eta = c
    psi: float = 1.0                 # strength of informative visiting
    psi_centre: float = 0.5
    minority_access: float = 0.5     # minority group visit-rate multiplier
    # censoring (training data only; test data are followed up completely)
    dropout_rate: float = 0.05
    admin_censor: float = T_MAX


@dataclass
class SimData:
    patients: pd.DataFrame          # one row per patient
    visits: pd.DataFrame            # one row per measurement
    eta_grid: np.ndarray = field(repr=False)   # (n, n_grid) true hidden state
    grid: np.ndarray = field(repr=False)


def _ou_paths(rng: np.random.Generator, n: int, n_grid: int, theta: float, sd: float) -> np.ndarray:
    """Exact discretisation of a stationary Ornstein-Uhlenbeck process."""
    if sd <= 0:
        return np.zeros((n, n_grid))
    phi = np.exp(-theta * DT)
    innov_sd = sd * np.sqrt(1.0 - phi ** 2)
    z = np.empty((n, n_grid))
    z[:, 0] = rng.normal(0.0, sd, n)
    shocks = rng.normal(0.0, innov_sd, (n, n_grid - 1))
    for k in range(1, n_grid):
        z[:, k] = phi * z[:, k - 1] + shocks[:, k - 1]
    return z


def simulate(n: int, p: DGMParams, rng: np.random.Generator, *, censor: bool = True) -> SimData:
    """Simulate `n` patients.

    censor=True  -> training-style data (random dropout + administrative censoring)
    censor=False -> test-style data (complete follow-up to T_MAX, so every landmark
                    outcome is fully observed and evaluation needs no censoring model)
    """
    grid = np.arange(0.0, T_MAX + DT / 2, DT)
    n_grid = grid.size

    X = rng.normal(0.0, 1.0, n)
    G = (rng.random(n) < p.p_minority).astype(int)
    u0 = rng.normal(0.0, p.sd_u0, n)
    u1 = rng.normal(0.0, p.sd_u1, n)
    z = _ou_paths(rng, n, n_grid, p.ou_theta, p.sd_ou)

    eta = (p.b0 + p.bX * X + u0)[:, None] + (p.b_t + u1)[:, None] * grid[None, :] + z

    # ---- event times by inversion of the cumulative hazard -------------------
    t_safe = np.maximum(grid, 1e-8)
    log_h = (np.log(p.lam) + np.log(p.kappa) + (p.kappa - 1.0) * np.log(t_safe))[None, :] \
        + (p.gX * X + p.gG * G)[:, None] + p.alpha * eta
    h = np.exp(log_h)
    h[:, 0] = 0.0 if p.kappa > 1 else h[:, 0]
    cumH = np.concatenate([np.zeros((n, 1)), np.cumsum(0.5 * (h[:, 1:] + h[:, :-1]) * DT, axis=1)], axis=1)
    E = rng.exponential(1.0, n)
    hit = cumH >= E[:, None]
    has_event = hit.any(axis=1)
    k_hit = np.where(has_event, hit.argmax(axis=1), n_grid - 1)
    # linear interpolation within the grid cell
    k0 = np.maximum(k_hit - 1, 0)
    H0, H1 = cumH[np.arange(n), k0], cumH[np.arange(n), k_hit]
    frac = np.where(H1 > H0, (E - H0) / np.maximum(H1 - H0, 1e-12), 0.0)
    T_event = np.where(has_event, grid[k0] + np.clip(frac, 0, 1) * DT, np.inf)

    # ---- censoring -----------------------------------------------------------
    if censor:
        C = np.minimum(rng.exponential(1.0 / p.dropout_rate, n) if p.dropout_rate > 0 else np.full(n, np.inf),
                       p.admin_censor)
    else:
        C = np.full(n, T_MAX)
    T_obs = np.minimum(T_event, C)
    delta = (T_event <= C).astype(int)

    # ---- visit times ---------------------------------------------------------
    rows_id, rows_t = [], []
    for i in range(n):
        end = T_obs[i]
        times = [0.0]
        if p.visit_regime == "regular":
            gap = p.visit_gap / (p.minority_access if G[i] == 1 else 1.0)
            k = 1
            while True:
                t = k * gap + rng.uniform(-p.visit_jitter, p.visit_jitter)
                if t >= end:
                    break
                times.append(t)
                k += 1
        elif p.visit_regime == "informative":
            mult = p.minority_access if G[i] == 1 else 1.0
            rate_path = p.base_rate * mult * np.exp(p.psi * (eta[i] - p.psi_centre))
            lam_max = rate_path.max()
            # thinning on [0, end)
            t = 0.0
            while True:
                t += rng.exponential(1.0 / lam_max)
                if t >= end:
                    break
                k = min(int(round(t / DT)), n_grid - 1)
                if rng.random() < rate_path[k] / lam_max:
                    times.append(t)
        else:
            raise ValueError(p.visit_regime)
        rows_id.extend([i] * len(times))
        rows_t.extend(times)

    rows_id = np.asarray(rows_id)
    rows_t = np.asarray(rows_t)
    k_idx = np.clip(np.round(rows_t / DT).astype(int), 0, n_grid - 1)
    eta_at = eta[rows_id, k_idx]
    y = eta_at + rng.normal(0.0, p.sd_eps, rows_t.size)

    patients = pd.DataFrame({"id": np.arange(n), "X": X, "G": G, "T_event": T_event,
                             "T_obs": T_obs, "delta": delta})
    visits = pd.DataFrame({"id": rows_id, "t": rows_t, "y": y}).sort_values(["id", "t"]).reset_index(drop=True)
    return SimData(patients=patients, visits=visits, eta_grid=eta, grid=grid)


def true_eta_at(sim: SimData, s: float) -> np.ndarray:
    """True hidden state of every patient at time s (used only by the oracle)."""
    k = int(round(s / DT))
    return sim.eta_grid[:, k]
