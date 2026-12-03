"""Fit-by-fit comparison of the Stan and NumPyro joint-model results on identical seeds and data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "sim" / "final"
K = ["trajectory", "visits", "n_train", "rep", "test_set", "landmark"]
M = ["auc", "cal_slope", "cal_intercept", "brier", "nb_15"]


def main():
    stan = pd.concat(pd.read_csv(f) for f in sorted((FINAL / "stan").glob("*.csv")))
    num = pd.concat(pd.read_csv(f) for f in sorted((FINAL / "bayes").glob("*.csv")))
    j = stan.merge(num, on=K, suffixes=("_stan", "_numpyro"))
    rows = j[K + [f"{m}_{e}" for m in M for e in ("stan", "numpyro")]
             + ["stan_max_rhat_global_stan", "stan_max_rhat_global_numpyro",
                "stan_divergences_stan", "stan_divergences_numpyro"]]
    out = ROOT / "results" / "tables" / "stan_vs_numpyro.csv"
    rows.to_csv(out, index=False)
    fits = j.groupby(["trajectory", "visits", "n_train", "rep"]).first().reset_index()
    print(f"{len(fits)} fits compared, {len(j)} scored cells")
    for m in M:
        d = (j[f"{m}_stan"] - j[f"{m}_numpyro"]).abs()
        print(f"{m:14s} max |Stan - NumPyro| = {d.max():.4f}   median = {d.median():.4f}")
    print(fits[["trajectory", "visits", "n_train", "rep", "stan_max_rhat_global_stan", "stan_max_rhat_global_numpyro",
                "stan_divergences_stan", "stan_divergences_numpyro"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
