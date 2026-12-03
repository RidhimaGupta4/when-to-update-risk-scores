"""Run the simulation study.

    python scripts/run_simulation.py --mode dev   --part core  --reps 5
    python scripts/run_simulation.py --mode final --part core  --jobs 2
    python scripts/run_simulation.py --mode final --part bayes

--mode final refuses to run unless the protocol files match protocol.lock, and uses
the FINAL root seed, which was never used during development.
Results are written one file per repetition, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

LOCKED_FILES = ["config/protocol.yaml", "PROTOCOL.md"]


def protocol_hash() -> str:
    h = hashlib.sha256()
    for f in LOCKED_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def check_lock():
    lock = (ROOT / "protocol.lock").read_text().split()[0]
    cur = protocol_hash()
    if lock != cur:
        sys.exit(f"Protocol changed after locking (lock {lock[:12]}, now {cur[:12]}). Final run refused.")
    return cur


def scenarios(cfg):
    """Fixed scenario order -> fixed scenario index -> fixed seeds."""
    return list(product(cfg["factors"]["trajectory"], cfg["factors"]["visits"], cfg["sample_sizes"]["train"]))


def one(cfg, root, idx, traj, vis, n, rep, include_bayes, out_file):
    from dynpred.simulation import run_rep
    ss = np.random.SeedSequence([root, idx, rep])
    df = run_rep(cfg, traj, vis, n, rep, ss, include_bayes, only_bayes=include_bayes)
    if include_bayes:
        df = df[df["method"] == "joint_bayes"]
    df.to_csv(out_file, index=False)
    return out_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], required=True)
    ap.add_argument("--part", choices=["core", "bayes"], required=True)
    ap.add_argument("--reps", type=int, default=None, help="dev mode only")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config/protocol.yaml").read_text())
    if args.mode == "final":
        h = check_lock()
        if args.reps is not None:
            sys.exit("--reps is not allowed in final mode: the protocol fixes the number of repetitions.")
        root = cfg["seeds"]["final_root"]
        print(f"Protocol lock OK ({h[:12]}). Final root seed {root}.")
    else:
        root = cfg["seeds"]["development_root"]

    out_dir = ROOT / "results" / "sim" / args.mode / args.part
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for idx, (traj, vis, n) in enumerate(scenarios(cfg)):
        if args.part == "core":
            R = cfg["repetitions"]["core"]
        else:
            R = cfg["repetitions"]["bayes"][f"n{n}"]
        if args.reps is not None:
            R = min(R, args.reps)
        for rep in range(R):
            f = out_dir / f"{traj}_{vis}_n{n}_rep{rep:03d}.csv"
            if not f.exists():
                tasks.append((idx, traj, vis, n, rep, f))
    print(f"{len(tasks)} repetitions to run ({args.part}, {args.mode}).", flush=True)

    if args.part == "bayes":
        import gc

        import jax
        for k, (idx, traj, vis, n, rep, f) in enumerate(tasks):
            one(cfg, root, idx, traj, vis, n, rep, True, f)
            jax.clear_caches()   # each data size triggers a new compilation; without this,
            gc.collect()         # compiled programs accumulate until memory runs out (seen once)
            print(f"[{k + 1}/{len(tasks)}] {f.name}", flush=True)
    else:
        from joblib import Parallel, delayed
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(one)(cfg, root, idx, traj, vis, n, rep, False, f) for idx, traj, vis, n, rep, f in tasks)
    print("done")


if __name__ == "__main__":
    main()
