"""Summarise the final simulation runs: means, Monte Carlo SEs, paired differences.

Outputs (results/tables/):
    sim_summary.csv          mean and MCSE of every measure, every scenario x test set x method x landmark
    sim_paired_vs_static.csv paired differences against static_cox (within repetition), with MCSE
    sim_bayes_paired.csv     joint model vs the other methods on the SAME repetitions
    stan_diagnostics.csv     convergence diagnostics of every joint-model fit
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np 
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "sim" / "final"
OUT = ROOT / "results" / "tables"
KEYS = ["trajectory", "visits", "n_train", "test_set", "landmark"]
MEASURES = ["auc", "brier", "scaled_brier", "cal_intercept", "cal_slope", "oe_ratio", "nb_10", "nb_15", "nb_20",
            "auc_min", "cal_intercept_min", "cal_slope_min", "oe_min", "cal_intercept_maj"]
MAX_RHAT = 1.05


def load(part: str) -> pd.DataFrame:
    files = sorted((FINAL / part).glob("*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def mean_mcse(df: pd.DataFrame, by: list[str], measures: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    m = g[measures].mean().add_suffix("_mean")
    se = (g[measures].std(ddof=1) / np.sqrt(g[measures].count())).add_suffix("_mcse")
    n = g.size().rename("n_reps")
    return pd.concat([n, m, se], axis=1).reset_index()


def paired(df: pd.DataFrame, ref: str, measures: list[str]) -> pd.DataFrame:
    idx = KEYS + ["rep"]
    base = df[df["method"] == ref].set_index(idx)[measures]
    rows = []
    for meth, d in df[df["method"] != ref].groupby("method"):
        diff = d.set_index(idx)[measures] - base.reindex(d.set_index(idx).index)
        diff["method"] = meth
        rows.append(diff.reset_index())
    dd = pd.concat(rows)
    out = mean_mcse(dd, KEYS + ["method"], measures)
    out.insert(len(KEYS) + 1, "reference", ref)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = load("core")
    bayes = load("bayes")
    if core.empty:
        sys.exit("No final core results yet.")
    print(f"core rows {len(core)}, repetitions per scenario: "
          f"{core.groupby(['trajectory', 'visits', 'n_train']).rep.nunique().to_dict()}")

    allres = pd.concat([core, bayes], ignore_index=True) if not bayes.empty else core
    summ = mean_mcse(allres, KEYS + ["method"], MEASURES)
    summ.to_csv(OUT / "sim_summary.csv", index=False)
    paired(core, "static_cox", MEASURES).to_csv(OUT / "sim_paired_vs_static.csv", index=False)

    if not bayes.empty:
        diag_cols = [c for c in bayes.columns if c.startswith("stan_")]
        diag = bayes.groupby(["trajectory", "visits", "n_train", "rep"])[diag_cols].first().reset_index()
        diag["flagged"] = diag["stan_max_rhat_global"] > MAX_RHAT
        diag.to_csv(OUT / "stan_diagnostics.csv", index=False)
        print(f"joint-model fits: {len(diag)}, flagged (R-hat > {MAX_RHAT}): {int(diag.flagged.sum())}, "
              f"total divergences: {int(diag.stan_divergences.sum())}")
        # paired comparison on the SAME repetitions the joint model was run on
        reps = bayes[["trajectory", "visits", "n_train", "rep"]].drop_duplicates()
        sub = core.merge(reps, on=["trajectory", "visits", "n_train", "rep"])
        both = pd.concat([sub, bayes], ignore_index=True)
        pb = []
        for ref in ["static_cox", "lm_cox_bio", "gbm_full"]:
            p = paired(both, ref, MEASURES)
            pb.append(p[p["method"] == "joint_bayes"])
        pd.concat(pb).to_csv(OUT / "sim_bayes_paired.csv", index=False)
        # sensitivity: excluding flagged fits
        ok = diag[~diag.flagged][["trajectory", "visits", "n_train", "rep"]]
        both_ok = both.merge(ok, on=["trajectory", "visits", "n_train", "rep"])
        p = paired(both_ok, "lm_cox_bio", MEASURES)
        p[p["method"] == "joint_bayes"].to_csv(OUT / "sim_bayes_paired_sensitivity_unflagged.csv", index=False)
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
