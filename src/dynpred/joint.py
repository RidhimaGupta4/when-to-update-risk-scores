"""Bayesian joint model: fitting (NumPyro / NUTS) and dynamic prediction.

Dynamic prediction for a NEW patient at landmark s uses only
    * their baseline covariates,
    * their biomarker values measured at t <= s,
    * the fact that they are event-free at s.

For each posterior draw theta of the population parameters:
    1. p(b | y_{<=s}, theta) is Gaussian (linear mixed model)  -> exact proposal
    2. sample b^(k) from it, weight by S(s | b^(k), theta)       (conditioning on T > s)
    3. risk = sum_k w_k [1 - exp(-(H(s+w) - H(s)))] / sum_k w_k
and the final prediction averages over posterior draws (posterior predictive risk).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GL_K = 15
GL_X, GL_W = np.polynomial.legendre.leggauss(GL_K)

# Fixed in the protocol
CHAINS = 2
ITER_WARMUP = 400
ITER_SAMPLING = 400
PRED_DRAWS = 50
IS_SAMPLES = 40
TARGET_ACCEPT = 0.9

GLOBAL_PARAMS = ["beta0", "betaX", "beta_t", "sigma_e", "log_lambda", "kappa", "gX", "gG", "alpha"]


def joint_model(id_, t_obs, y, X, G, T, delta):
    """NumPyro joint model.

    Longitudinal: y_ij ~ N(m_i(t_ij), sigma_e),  m_i(t) = beta0 + betaX X_i + b0_i + (beta_t + b1_i) t
    Survival:     h_i(t) = lambda kappa t^(kappa-1) exp(gX X_i + gG G_i + alpha m_i(t))  (Weibull)
    Cumulative hazard by 15-point Gauss-Legendre quadrature.

    Correctly specified in the 'linear' scenarios; MIS-specified in the 'non-linear'
    scenarios (true state has OU drift) and whenever visits are informative (the
    visit process is ignored).  Deliberate: the study must not be rigged.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    N = X.shape[0]
    beta0 = numpyro.sample("beta0", dist.Normal(0, 2))
    betaX = numpyro.sample("betaX", dist.Normal(0, 2))
    beta_t = numpyro.sample("beta_t", dist.Normal(0, 1))
    sigma_e = numpyro.sample("sigma_e", dist.HalfNormal(1))
    sigma_b = numpyro.sample("sigma_b", dist.HalfNormal(1).expand([2]).to_event(1))
    L_b = numpyro.sample("L_b", dist.LKJCholesky(2, 2.0))
    z_b = numpyro.sample("z_b", dist.Normal(0, 1).expand([N, 2]).to_event(2))
    log_lambda = numpyro.sample("log_lambda", dist.Normal(-3, 2))
    kappa = numpyro.sample("kappa", dist.LogNormal(0, 0.5))
    gX = numpyro.sample("gX", dist.Normal(0, 1))
    gG = numpyro.sample("gG", dist.Normal(0, 1))
    alpha = numpyro.sample("alpha", dist.Normal(0, 1))

    A = sigma_b[:, None] * L_b                     # diag(sigma_b) @ L_b
    b = z_b @ A.T                                   # (N, 2) non-centred random effects
    numpyro.deterministic("Sigma_b", A @ A.T)

    mu = beta0 + betaX * X[id_] + b[id_, 0] + (beta_t + b[id_, 1]) * t_obs
    numpyro.sample("y", dist.Normal(mu, sigma_e), obs=y)

    lin = gX * X + gG * G
    int0 = beta0 + betaX * X + b[:, 0]
    slope = beta_t + b[:, 1]
    tk = 0.5 * T[:, None] * (jnp.asarray(GL_X)[None, :] + 1.0)
    tk = jnp.maximum(tk, 1e-10)
    hk = jnp.exp(log_lambda + jnp.log(kappa) + (kappa - 1) * jnp.log(tk) + lin[:, None]
                 + alpha * (int0[:, None] + slope[:, None] * tk))
    cumhaz = 0.5 * T * (hk @ jnp.asarray(GL_W))
    log_h_T = log_lambda + jnp.log(kappa) + (kappa - 1) * jnp.log(T) + lin + alpha * (int0 + slope * T)
    numpyro.factor("surv", jnp.sum(delta * log_h_T - cumhaz))


def fit_joint(patients: pd.DataFrame, visits: pd.DataFrame, seed: int) -> dict:
    """Fit by NUTS (training data only).  Returns posterior draws + convergence diagnostics."""
    import jax
    import jax.numpy as jnp
    from numpyro.diagnostics import summary
    from numpyro.infer import MCMC, NUTS

    assert np.all(patients["id"].to_numpy() == np.arange(len(patients))), "ids must be 0..N-1"
    args = dict(
        id_=jnp.asarray(visits["id"].to_numpy()), t_obs=jnp.asarray(visits["t"].to_numpy()),
        y=jnp.asarray(visits["y"].to_numpy()), X=jnp.asarray(patients["X"].to_numpy()),
        G=jnp.asarray(patients["G"].to_numpy(float)), T=jnp.asarray(patients["T_obs"].to_numpy()),
        delta=jnp.asarray(patients["delta"].to_numpy(float)))
    mcmc = MCMC(NUTS(joint_model, target_accept_prob=TARGET_ACCEPT), num_warmup=ITER_WARMUP,
                num_samples=ITER_SAMPLING, num_chains=CHAINS,
                chain_method="parallel" if jax.local_device_count() >= CHAINS else "sequential",
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **args)
    grouped = mcmc.get_samples(group_by_chain=True)
    flat = mcmc.get_samples()
    summ = summary({k: grouped[k] for k in GLOBAL_PARAMS}, group_by_chain=True)
    draws = {k: np.asarray(flat[k]) for k in GLOBAL_PARAMS}
    draws["Sigma_b"] = np.asarray(flat["Sigma_b"])
    draws["diagnostics"] = {
        "max_rhat_global": float(max(np.max(v["r_hat"]) for v in summ.values())),
        "min_ess_bulk_global": float(min(np.min(v["n_eff"]) for v in summ.values())),
        "divergences": int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"]))),
    }
    return draws


def _cumhaz(a_lo, a_hi, lin, int0, slope, log_lambda, kappa, alpha):
    """Integral of the hazard over [a_lo, a_hi] (broadcast arrays) by Gauss-Legendre."""
    half = 0.5 * (a_hi - a_lo)
    mid = 0.5 * (a_hi + a_lo)
    tot = 0.0
    for xk, wk in zip(GL_X, GL_W):
        tk = np.maximum(mid + half * xk, 1e-10)
        tot = tot + wk * np.exp(log_lambda + np.log(kappa) + (kappa - 1) * np.log(tk) + lin
                                + alpha * (int0 + slope * tk))
    return half * tot


def predict_joint(draws: dict, lm_test: dict[float, pd.DataFrame], visits_test: pd.DataFrame,
                  w: float, rng: np.random.Generator) -> dict[float, np.ndarray]:
    n_draws_total = draws["beta0"].shape[0]
    sel = rng.choice(n_draws_total, size=min(PRED_DRAWS, n_draws_total), replace=False)
    out = {}
    for s, df in lm_test.items():
        ids = df["id"].to_numpy()
        v = visits_test[visits_test["id"].isin(ids) & (visits_test["t"] <= s)]   # LEAKAGE GUARD: t <= s
        agg = v.assign(ty=v["t"] * v["y"], tt=v["t"] ** 2).groupby("id").agg(
            n=("y", "size"), St=("t", "sum"), Stt=("tt", "sum"), Sy=("y", "sum"), Sty=("ty", "sum"))
        agg = agg.reindex(ids)
        n, St, Stt, Sy, Sty = (agg[c].to_numpy(float) for c in ["n", "St", "Stt", "Sy", "Sty"])
        X = df["X"].to_numpy(float)
        Gv = df["G"].to_numpy(float)
        risk_acc = np.zeros(len(df))
        for d in sel:
            b0, bX, bt = draws["beta0"][d], draws["betaX"][d], draws["beta_t"][d]
            se2 = draws["sigma_e"][d] ** 2
            Sig = draws["Sigma_b"][d]
            P = np.linalg.inv(Sig)
            c = b0 + bX * X
            Sr = Sy - n * c - bt * St
            Str = Sty - c * St - bt * Stt
            # posterior precision  Q = P + Z'Z / se2   (2x2 per patient)
            q11 = P[0, 0] + n / se2
            q12 = P[0, 1] + St / se2
            q22 = P[1, 1] + Stt / se2
            det = q11 * q22 - q12 ** 2
            v11, v12, v22 = q22 / det, -q12 / det, q11 / det
            r1, r2 = Sr / se2, Str / se2
            m1 = v11 * r1 + v12 * r2
            m2 = v12 * r1 + v22 * r2
            # Cholesky of V
            l11 = np.sqrt(v11)
            l21 = v12 / l11
            l22 = np.sqrt(np.maximum(v22 - l21 ** 2, 1e-12))
            z = rng.standard_normal((len(df), IS_SAMPLES, 2))
            bb0 = m1[:, None] + l11[:, None] * z[..., 0]
            bb1 = m2[:, None] + l21[:, None] * z[..., 0] + l22[:, None] * z[..., 1]
            lin = (draws["gX"][d] * X + draws["gG"][d] * Gv)[:, None]
            int0 = c[:, None] + bb0
            slope = bt + bb1
            ll, kap, al = draws["log_lambda"][d], draws["kappa"][d], draws["alpha"][d]
            H_s = _cumhaz(0.0, s, lin, int0, slope, ll, kap, al)
            H_win = _cumhaz(s, s + w, lin, int0, slope, ll, kap, al)
            logw = -H_s
            logw -= logw.max(axis=1, keepdims=True)
            wts = np.exp(logw)
            wts /= wts.sum(axis=1, keepdims=True)
            risk_acc += np.sum(wts * (1.0 - np.exp(-H_win)), axis=1)
        out[s] = np.clip(risk_acc / len(sel), 1e-6, 1 - 1e-6)
    return out


STAN_FILE = __import__("pathlib").Path(__file__).resolve().parents[2] / "stan" / "joint_model.stan"
_STAN_MODEL = None


def fit_joint_stan(patients: pd.DataFrame, visits: pd.DataFrame, seed: int) -> dict:
    """Same model as `joint_model`, fitted with Stan (CmdStan via cmdstanpy).
    Same sampler settings: NUTS, 2 chains x (400 warmup + 400 draws), target acceptance 0.9."""
    global _STAN_MODEL
    import logging

    import cmdstanpy
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    if _STAN_MODEL is None:
        _STAN_MODEL = cmdstanpy.CmdStanModel(stan_file=str(STAN_FILE))
    assert np.all(patients["id"].to_numpy() == np.arange(len(patients))), "ids must be 0..N-1"
    data = {"N": len(patients), "M": len(visits), "id": (visits["id"].to_numpy() + 1).astype(int),
            "t_obs": visits["t"].to_numpy(), "y": visits["y"].to_numpy(), "X": patients["X"].to_numpy(),
            "G": patients["G"].to_numpy(float), "T": patients["T_obs"].to_numpy(),
            "delta": patients["delta"].to_numpy(float), "K": GL_K, "gl_x": GL_X, "gl_w": GL_W}
    fit = _STAN_MODEL.sample(data=data, chains=CHAINS, parallel_chains=CHAINS, iter_warmup=ITER_WARMUP,
                             iter_sampling=ITER_SAMPLING, seed=seed, adapt_delta=TARGET_ACCEPT,
                             show_progress=False, show_console=False)
    draws = {k: fit.stan_variable(k) for k in GLOBAL_PARAMS}
    draws["Sigma_b"] = fit.stan_variable("Sigma_b")
    # convergence diagnostics computed with the SAME function as the NumPyro fits (comparable numbers)
    from numpyro.diagnostics import summary
    grouped = {k: fit.stan_variable(k).reshape(CHAINS, ITER_SAMPLING) for k in GLOBAL_PARAMS}
    summ = summary(grouped, group_by_chain=True)
    div = fit.method_variables()["divergent__"]
    draws["diagnostics"] = {
        "max_rhat_global": float(max(np.max(v["r_hat"]) for v in summ.values())),
        "min_ess_bulk_global": float(min(np.min(v["n_eff"]) for v in summ.values())),
        "divergences": int(np.sum(div)),
    }
    return draws


# ------------------------------------------------------------------------------- Stan engine
from pathlib import Path as _Path

STAN_FILE = _Path(__file__).resolve().parents[2] / "stan" / "joint_model.stan"
_STAN_MODEL = None


def _stan_model():
    global _STAN_MODEL
    if _STAN_MODEL is None:
        import logging

        import cmdstanpy
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        _STAN_MODEL = cmdstanpy.CmdStanModel(stan_file=str(STAN_FILE))
    return _STAN_MODEL


def fit_joint_stan(patients: pd.DataFrame, visits: pd.DataFrame, seed: int) -> dict:
    """Same model, priors, quadrature and NUTS settings as fit_joint, run in CmdStan."""
    from cmdstanpy import from_csv  # noqa: F401  (ensures cmdstanpy is importable)
    assert np.all(patients["id"].to_numpy() == np.arange(len(patients))), "ids must be 0..N-1"
    data = {"N": len(patients), "M": len(visits), "id": (visits["id"].to_numpy() + 1).astype(int),
            "t_obs": visits["t"].to_numpy(), "y": visits["y"].to_numpy(), "X": patients["X"].to_numpy(),
            "G": patients["G"].to_numpy(float), "T": patients["T_obs"].to_numpy(),
            "delta": patients["delta"].to_numpy(float), "K": GL_K, "gl_x": GL_X, "gl_w": GL_W}
    fit = _stan_model().sample(data=data, chains=CHAINS, parallel_chains=CHAINS, iter_warmup=ITER_WARMUP,
                               iter_sampling=ITER_SAMPLING, seed=seed, adapt_delta=TARGET_ACCEPT,
                               show_progress=False, show_console=False)
    draws = {k: np.asarray(fit.stan_variable(k)) for k in GLOBAL_PARAMS}
    draws["Sigma_b"] = np.asarray(fit.stan_variable("Sigma_b"))
    summ = fit.summary()
    rhat = [c for c in summ.columns if c.lower().replace("-", "_").startswith("r_hat")][0]
    ess = [c for c in summ.columns if "ess_bulk" in c.lower()][0]
    g = summ.loc[GLOBAL_PARAMS]
    div = fit.method_variables()["divergent__"]
    draws["diagnostics"] = {"max_rhat_global": float(g[rhat].max()), "min_ess_bulk_global": float(g[ess].min()),
                            "divergences": int(np.sum(div))}
    return draws
