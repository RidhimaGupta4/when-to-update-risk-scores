"""Part B: PhysioNet 2019 real-data check.

Download (42 MB, CC BY 4.0) from https://physionet.org/content/challenge-2019/1.0.0/
then, for example:

    # 1. development only: internal (grouped, nested) cross-validation inside set A
    python scripts/run_realdata.py --dev-dir data/training_setA --dev-tag A

    # 2. the ONE locked external evaluation on set B
    python scripts/run_realdata.py --dev-dir data/training_setA --dev-tag A \
                                   --ext-dir data/training_setB --ext-tag B --final

    # 3. secondary analysis: reverse direction (B -> A)
    python scripts/run_realdata.py --dev-dir data/training_setB --dev-tag B \
                                   --ext-dir data/training_setA --ext-tag A --final

The external set is read ONLY with --final, and only once per direction: a flag file
records the evaluation and a second attempt is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from dynpred.metrics import all_metrics, auc, calibration, net_benefit  # noqa: E402
from dynpred.realdata import (BIO_COLS, FULL_COLS, LANDMARKS, WINDOW, Preprocessor,  # noqa: E402
                              landmark_set, load_set, static_features)

SEED = 20261203
LOGIT_C = [0.01, 0.1, 1.0]
GBM_DEPTHS, GBM_ITERS, GBM_LR, GBM_MIN_LEAF = [2, 3], [100, 250], 0.05, 20
INNER_FOLDS, OUTER_FOLDS, N_BOOT = 3, 5, 1000
METHODS = {
    "static_logistic": ("logit", "static"),
    "lm_logistic_bio": ("logit", "bio"),
    "lm_logistic_full": ("logit", "full"),
    "gbm_bio": ("gbm", "bio"),
    "gbm_full": ("gbm", "full"),
}


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def features(df_raw, lm, kind):
    if kind == "static":
        return static_features(df_raw, lm)
    return lm[BIO_COLS if kind == "bio" else FULL_COLS].reset_index(drop=True)


def fit_model(model, X, y, groups):
    """Hyper-parameters tuned by grouped inner CV on the development data only."""
    gkf = GroupKFold(n_splits=INNER_FOLDS)
    if model == "logit":
        scores = {c: [] for c in LOGIT_C}
        for tr, va in gkf.split(X, y, groups):
            for c in LOGIT_C:
                m = LogisticRegression(C=c, max_iter=3000).fit(X[tr], y[tr])
                scores[c].append(_ll(y[va], m.predict_proba(X[va])[:, 1]))
        best = min(scores, key=lambda c: np.mean(scores[c]))
        m = LogisticRegression(C=best, max_iter=3000).fit(X, y)
        m.chosen_ = {"C": best}
        return m
    scores = {(d, i): [] for d in GBM_DEPTHS for i in GBM_ITERS}
    for tr, va in gkf.split(X, y, groups):
        for d in GBM_DEPTHS:
            m = HistGradientBoostingClassifier(learning_rate=GBM_LR, max_depth=d, max_iter=max(GBM_ITERS),
                                               min_samples_leaf=GBM_MIN_LEAF, early_stopping=False,
                                               random_state=SEED).fit(X[tr], y[tr])
            for k, pr in enumerate(m.staged_predict_proba(X[va]), start=1):
                if k in GBM_ITERS:
                    scores[(d, k)].append(_ll(y[va], pr[:, 1]))
    d, it = min(scores, key=lambda k: np.mean(scores[k]))
    m = HistGradientBoostingClassifier(learning_rate=GBM_LR, max_depth=d, max_iter=it, min_samples_leaf=GBM_MIN_LEAF,
                                       early_stopping=False, random_state=SEED).fit(X, y)
    m.chosen_ = {"max_depth": d, "max_iter": it}
    return m


def fit_predict(dev_raw, dev_lm, test_raw, test_lm, method):
    model, kind = METHODS[method]
    Xd, Xt = features(dev_raw, dev_lm, kind), features(test_raw, test_lm, kind)
    pre = Preprocessor().fit(Xd)                       # development statistics only
    m = fit_model(model, pre.transform(Xd), dev_lm["y"].to_numpy(), dev_lm["pid"].to_numpy())
    return np.clip(m.predict_proba(pre.transform(Xt))[:, 1], 1e-6, 1 - 1e-6), m.chosen_


def score(y, p, female):
    m = all_metrics(y, p, female)
    return {k.replace("_min", "_female").replace("_maj", "_male"): v for k, v in m.items()}


def bootstrap(y, p, rng, n_boot):
    n = len(y)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)                      # one row per patient -> patient-level resampling
        yy, pp = y[i], p[i]
        c = calibration(yy, pp)
        out.append({"auc": auc(yy, pp), "cal_slope": c["cal_slope"], "cal_intercept": c["cal_intercept"],
                    "nb_15": net_benefit(yy, pp, 0.15)})
    b = pd.DataFrame(out)
    return {f"{k}_lo": float(b[k].quantile(0.025)) for k in b} | {f"{k}_hi": float(b[k].quantile(0.975)) for k in b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", required=True)
    ap.add_argument("--dev-tag", required=True)
    ap.add_argument("--ext-dir")
    ap.add_argument("--ext-tag")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "realdata"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="only lowered by the smoke test")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    dev = load_set(args.dev_dir, args.dev_tag)
    dev_lms = {s: landmark_set(dev, s) for s in LANDMARKS}
    cohort = [{"set": args.dev_tag, "landmark": s, "n_at_risk": len(d), "events": int(d["y"].sum()),
               "risk": float(d["y"].mean())} for s, d in dev_lms.items()]
    print(f"Loaded development set {args.dev_tag}: {dev['pid'].nunique()} stays ({time.time() - t0:.0f}s)")

    # ---- internal validation: outer grouped CV inside the development hospital -----------
    rows = []
    for s, lm in dev_lms.items():
        lm = lm.reset_index(drop=True)
        gkf = GroupKFold(n_splits=OUTER_FOLDS)
        for method in METHODS:
            oof = np.zeros(len(lm))
            for tr, va in gkf.split(lm, lm["y"], lm["pid"]):
                ltr, lva = lm.iloc[tr].reset_index(drop=True), lm.iloc[va].reset_index(drop=True)
                oof[va], _ = fit_predict(dev, ltr, dev, lva, method)
            rows.append({"direction": f"{args.dev_tag}->{args.dev_tag} (CV)", "landmark": s, "method": method,
                         **score(lm["y"].to_numpy(), oof, (lm["Gender"] == 0).to_numpy())})
        print(f"  internal CV, landmark {s}h done")
    pd.DataFrame(rows).to_csv(out / f"internal_cv_{args.dev_tag}.csv", index=False)

    if not args.final:
        pd.DataFrame(cohort).to_csv(out / f"cohort_{args.dev_tag}.csv", index=False)
        print("Development stage finished. External set NOT read (use --final once).")
        return

    # ---- the single locked external evaluation ------------------------------------------
    flag = out / f"EXTERNAL_EVALUATED_{args.dev_tag}_to_{args.ext_tag}.json"
    if flag.exists():
        sys.exit(f"{flag.name} exists: the external evaluation {args.dev_tag}->{args.ext_tag} was already run. Refused.")
    ext = load_set(args.ext_dir, args.ext_tag)
    ext_lms = {s: landmark_set(ext, s) for s in LANDMARKS}
    cohort += [{"set": args.ext_tag, "landmark": s, "n_at_risk": len(d), "events": int(d["y"].sum()),
                "risk": float(d["y"].mean())} for s, d in ext_lms.items()]
    pd.DataFrame(cohort).to_csv(out / f"cohort_{args.dev_tag}_{args.ext_tag}.csv", index=False)
    rng = np.random.default_rng(SEED)
    rows, chosen, preds = [], {}, []
    for s in LANDMARKS:
        for method in METHODS:
            p, ch = fit_predict(dev, dev_lms[s].reset_index(drop=True), ext, ext_lms[s].reset_index(drop=True), method)
            chosen[f"{method}@{s}"] = ch
            y = ext_lms[s]["y"].to_numpy()
            rows.append({"direction": f"{args.dev_tag}->{args.ext_tag}", "landmark": s, "method": method,
                         **score(y, p, (ext_lms[s]["Gender"] == 0).to_numpy()), **bootstrap(y, p, rng, args.n_boot)})
            preds.append(pd.DataFrame({"pid": ext_lms[s]["pid"], "landmark": s, "method": method, "y": y, "p": p}))
        print(f"  external, landmark {s}h done")
    pd.DataFrame(rows).to_csv(out / f"external_{args.dev_tag}_to_{args.ext_tag}.csv", index=False)
    pd.concat(preds).to_csv(out / f"external_predictions_{args.dev_tag}_to_{args.ext_tag}.csv.gz", index=False)
    flag.write_text(json.dumps({"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "chosen_hyperparameters": chosen,
                                "window_hours": WINDOW, "landmarks": LANDMARKS}, indent=2))
    print(f"External evaluation written; {flag.name} created. Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
