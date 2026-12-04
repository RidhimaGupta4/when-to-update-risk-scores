"""Build the interactive results dashboard: docs/index.html (self-contained, GitHub Pages ready).

Every number shown is read from results/tables/*.csv and results/realdata/*.csv by this script.
Nothing is typed in by hand, so the dashboard cannot drift from the analysis.

    python scripts/build_dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, RD, OUT = ROOT / "results" / "tables", ROOT / "results" / "realdata", ROOT / "docs"


def _clean(df: pd.DataFrame) -> list[dict]:
    df = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(df.to_json(orient="records", double_precision=5))


def build_data() -> dict:
    summ = pd.read_csv(TAB / "sim_summary.csv")
    keep = ["trajectory", "visits", "n_train", "test_set", "landmark", "method", "n_reps"]
    meas = ["auc", "cal_slope", "cal_intercept", "cal_intercept_min", "nb_15", "brier", "oe_min", "auc_min"]
    summ = summ[keep + [f"{m}_{s}" for m in meas for s in ("mean", "mcse")]]
    paired = pd.read_csv(TAB / "sim_paired_vs_static.csv")
    bp = pd.read_csv(TAB / "sim_bayes_paired.csv")
    paired = pd.concat([paired, bp[bp.reference == "static_cox"]], ignore_index=True)
    pk = ["auc", "nb_15", "cal_slope", "brier"]
    paired = paired[keep + [f"{m}_{s}" for m in pk for s in ("mean", "mcse")]]
    diag = pd.read_csv(TAB / "stan_diagnostics.csv")
    svn = pd.read_csv(TAB / "stan_vs_numpyro.csv") if (TAB / "stan_vs_numpyro.csv").exists() else pd.DataFrame()
    audit = pd.read_csv(ROOT / "results" / "sim" / "final" / "cox_convergence_audit.csv")

    real = {}
    for d, e in (("A", "B"), ("B", "A")):
        internal = pd.read_csv(RD / f"internal_cv_{d}.csv")
        external = pd.read_csv(RD / f"external_{d}_to_{e}.csv")
        real[f"{d}to{e}"] = {"internal": _clean(internal), "external": _clean(external)}
    cohort = pd.concat([pd.read_csv(RD / "cohort_A_B.csv")], ignore_index=True)

    core_reps = int(summ[summ.method == "static_cox"].n_reps.max())
    return {
        "sim": _clean(summ), "paired": _clean(paired), "diag": _clean(diag), "svn": _clean(svn),
        "real": real, "cohort": _clean(cohort),
        "meta": {"core_reps": core_reps, "joint_fits": int(len(diag)), "joint_flagged": int(diag.flagged.sum()),
                 "cox_audit_reps": int((audit.n_fallbacks > 0).sum()), "n_audit": int(len(audit)),
                 "protocol_lock": (ROOT / "protocol.lock").read_text().split()[0][:12]},
    }



def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def build_real_curves() -> dict:
    """EXPLORATORY (not pre-registered): calibration curves (10 risk-decile bins, Wilson 95% CIs) and
    decision curves over thresholds suited to a 1-2% event rate, from the saved external predictions."""
    out = {"calib": [], "dca": []}
    thresholds = np.round(np.arange(0.0025, 0.0501, 0.0025), 4)
    for d, e in (("A", "B"), ("B", "A")):
        pr = pd.read_csv(RD / f"external_predictions_{d}_to_{e}.csv.gz")
        for (lm, m), g in pr.groupby(["landmark", "method"]):
            g = g.sort_values("p")
            bins = np.array_split(np.arange(len(g)), 10)
            for b, idx in enumerate(bins):
                sub = g.iloc[idx]
                k, n = int(sub.y.sum()), len(sub)
                lo, hi = wilson(k, n)
                out["calib"].append({"dir": f"{d}to{e}", "landmark": int(lm), "method": m, "bin": b + 1,
                                     "pred": float(sub.p.mean()), "obs": k / n, "lo": lo, "hi": hi, "n": n, "events": k})
            y, p_ = g.y.to_numpy(), g.p.to_numpy()
            N, prev = len(y), y.mean()
            for t in thresholds:
                pos = p_ >= t
                tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
                out["dca"].append({"dir": f"{d}to{e}", "landmark": int(lm), "method": m, "t": float(t),
                                   "nb": float(tp / N - fp / N * t / (1 - t)),
                                   "all": float(prev - (1 - prev) * t / (1 - t))})
    return out


def build_patients() -> dict:
    """Synthetic patients from the study's own simulator (dgm.py), for the 'What models see' explorer.
    Same seed for both visit policies, so the SAME biology is shown under two measurement policies."""
    import sys
    from dataclasses import replace
    sys.path.insert(0, str(ROOT / "src"))
    from dynpred.dgm import DGMParams, simulate
    out = {}
    for regime in ("regular", "informative"):
        sim = simulate(400, replace(DGMParams(), sd_ou=0.6, visit_regime=regime), np.random.default_rng(2026), censor=False)
        P = sim.patients
        if regime == "regular":   # choose patients once (biology identical across regimes)
            ev = P[(P.delta == 1) & (P.T_event > 2.2) & (P.T_event < 6.5)]
            ev = pd.concat([ev[ev.G == 0].head(3), ev[ev.G == 1].head(1)])
            ne = P[P.T_event > 8]
            ne = pd.concat([ne[ne.G == 0].head(3), ne[ne.G == 1].head(1)])
            chosen = list(ev.id) + list(ne.id)
        step = 5   # every 0.05 years
        pts = []
        for i in chosen:
            r = P.loc[i]
            end = min(float(r.T_obs), 8.0)
            k_end = int(round(end / 0.01))
            grid = sim.grid[:k_end + 1:step]
            eta = sim.eta_grid[int(i), :k_end + 1:step]
            v = sim.visits[sim.visits.id == i]
            pts.append({"id": int(i), "X": round(float(r.X), 3), "G": int(r.G),
                        "T": None if not np.isfinite(r.T_event) else round(float(r.T_event), 3),
                        "grid": [round(float(t), 2) for t in grid], "eta": [round(float(x), 3) for x in eta],
                        "vt": [round(float(t), 3) for t in v.t], "vy": [round(float(y), 3) for y in v.y]})
        out[regime] = pts
    return out


TEMPLATE = (Path(__file__).resolve().parent / "dashboard_template.html").read_text()


def main():
    data = build_data()
    bp = pd.read_csv(TAB / "sim_bayes_paired.csv")
    data["curves"] = build_real_curves()
    data["patients"] = build_patients()
    data["jl"] = _clean(bp[bp.reference == "lm_cox_bio"][["trajectory", "visits", "n_train", "test_set", "landmark", "n_reps",
                                                          "auc_mean", "auc_mcse", "cal_slope_mean", "cal_slope_mcse"]])
    OUT.mkdir(exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (OUT / "index.html").write_text(html)
    print(f"docs/index.html written ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
