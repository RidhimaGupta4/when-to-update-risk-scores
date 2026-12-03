"""Cross-check: refit the Bayesian joint model in Stan (CmdStan) on the SAME final seeds and data
as the NumPyro fits, and compare fit by fit.

Subset (fixed before running): repetitions 0-1 of every n = 500 scenario and repetition 0 of every
n = 2000 scenario (12 fits).  `--all` refits all 100 (about 8-10 h on 2 CPU cores).

    CMDSTAN=/path/to/cmdstan-2.40.0 python scripts/run_stan_crosscheck.py [--all]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from run_simulation import check_lock, scenarios  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    check_lock()
    cfg = yaml.safe_load((ROOT / "config/protocol.yaml").read_text())
    root = cfg["seeds"]["final_root"]
    out = ROOT / "results" / "sim" / "final" / "stan"
    out.mkdir(parents=True, exist_ok=True)
    from dynpred.simulation import run_rep
    tasks = []
    for idx, (traj, vis, n) in enumerate(scenarios(cfg)):
        R = cfg["repetitions"]["bayes"][f"n{n}"] if args.all else (2 if n == 500 else 1)
        tasks += [(idx, traj, vis, n, r) for r in range(R)]
    tasks.sort(key=lambda t: t[3])   # smaller fits first
    for k, (idx, traj, vis, n, rep) in enumerate(tasks):
        f = out / f"{traj}_{vis}_n{n}_rep{rep:03d}.csv"
        if f.exists():
            continue
        df = run_rep(cfg, traj, vis, n, rep, np.random.SeedSequence([root, idx, rep]), True, only_bayes=True,
                     bayes_engine="stan")
        df["method"] = "joint_bayes_stan"
        df.to_csv(f, index=False)
        print(f"[{k + 1}/{len(tasks)}] {f.name}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
