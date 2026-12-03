"""Audit: which final repetitions contained a Cox fit that did not converge cleanly?

Re-simulates each repetition's TRAINING data from its seed (no test data, no scoring) and
refits every Cox model with the guarded fitter.  Repetitions where the fallback fires are
listed in results/sim/final/cox_convergence_audit.csv and must be rerun; every other
repetition is unaffected by the fix (all of its fits converged with the default step).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from run_simulation import scenarios  # noqa: E402


def scan(cfg, root, idx, traj, vis, n, rep):
    from dynpred import methods as M
    from dynpred.dgm import simulate
    from dynpred.features import BIO_FEATURES, FULL_FEATURES, baseline_frame
    from dynpred.simulation import ORACLE_FEATURES, _landmarks, scenario_params
    s_tr = np.random.SeedSequence([root, idx, rep]).spawn(4)[0]
    train = simulate(n, scenario_params(cfg, traj, vis), np.random.default_rng(s_tr), censor=True)
    M.COX_FALLBACKS.clear()
    M.fit_static_cox(baseline_frame(train.patients, train.visits))
    lm = _landmarks(train, cfg["landmarks"], cfg["window"])
    for cols in (BIO_FEATURES, FULL_FEATURES, ORACLE_FEATURES):
        M.fit_lm_cox(lm, cols)
    return {"trajectory": traj, "visits": vis, "n_train": n, "rep": rep, "n_fallbacks": len(M.COX_FALLBACKS),
            "detail": "; ".join(M.COX_FALLBACKS)}


def main():
    cfg = yaml.safe_load((ROOT / "config/protocol.yaml").read_text())
    root = cfg["seeds"]["final_root"]
    tasks = [(idx, t, v, n, r) for idx, (t, v, n) in enumerate(scenarios(cfg)) for r in range(cfg["repetitions"]["core"])]
    rows = Parallel(n_jobs=1, verbose=0)(delayed(scan)(cfg, root, *t) for t in tasks)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "sim" / "final" / "cox_convergence_audit.csv"
    df.to_csv(out, index=False)
    bad = df[df.n_fallbacks > 0]
    print(f"{len(bad)} of {len(df)} repetitions had a non-converged Cox fit:")
    print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
