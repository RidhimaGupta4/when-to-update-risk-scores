"""Part B figure: internal (cross-validated, development hospital) vs external (locked hospital).

Run only after `run_realdata.py --final`.  Reads results/realdata/*.csv.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import BLUE, GREY, INK, INK2, ORANGE, _save, _title  # noqa: E402

RD = Path(os.environ.get("REALDATA_DIR", ROOT / "results" / "realdata"))
METHODS = [("static_logistic", "Admission score (hour 6)", GREY), ("lm_logistic_bio", "Landmark logistic · bio", BLUE),
           ("lm_logistic_full", "Landmark logistic · full", BLUE), ("gbm_bio", "Boosting · bio", ORANGE),
           ("gbm_full", "Boosting · full", ORANGE)]


def main(dev="A", ext="B"):
    internal = pd.read_csv(RD / f"internal_cv_{dev}.csv")
    external = pd.read_csv(RD / f"external_{dev}_to_{ext}.csv")
    lms = sorted(external.landmark.unique())
    fig, axes = plt.subplots(2, len(lms), figsize=(12, 6.4), sharey=True)
    for j, s in enumerate(lms):
        for i, (val, xl, ref) in enumerate((("auc", "AUC", None), ("cal_slope", "Calibration slope", 1.0))):
            ax = axes[i, j]
            for k, (m, lab, c) in enumerate(METHODS):
                a = internal[(internal.landmark == s) & (internal.method == m)][val]
                b = external[(external.landmark == s) & (external.method == m)]
                if a.empty or b.empty:
                    continue
                xb = b[val].iloc[0]
                ax.plot([b[f"{val}_lo"].iloc[0], b[f"{val}_hi"].iloc[0]], [k, k], color=c, lw=1.6)
                ax.annotate("", xy=(xb, k), xytext=(a.iloc[0], k),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, shrinkA=4, shrinkB=4))
                ax.plot(a.iloc[0], k, "o", ms=6.5, mfc="white", mec=c, mew=1.6)
                ax.plot(xb, k, "o", ms=6.5, mfc=c, mec=c)
            if ref is not None:
                ax.axvline(ref, color=INK2, lw=1, ls=(0, (3, 3)))
                ax.set_xlim(0, 2.0)   # wider intervals are clipped; exact values are in the CSV
                ax.text(1.0, 1.01, "axis clipped at 0-2", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
            ax.set_yticks(range(len(METHODS)))
            ax.set_yticklabels([l for _, l, _ in METHODS])
            ax.set_ylim(len(METHODS) - 0.5, -0.5)
            ax.set_xlabel(xl)
            if i == 0:
                ax.set_title(f"ICU hour {s}", loc="left")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7,
                    label=f"Hospital {dev} (cross-validated)"),
         plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=7, label=f"Hospital {ext} (locked, evaluated once)"),
         plt.Line2D([], [], color=INK2, lw=1.4, label="95% patient-bootstrap CI (external)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    _title(fig, "Real data: does the simulation's lesson hold in a hospital the model never saw?",
           "PhysioNet/CinC 2019 · predicting a sepsis label in the next 12 ICU hours · "
           "'full' adds how often labs were measured")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    _save(fig, f"fig7_realdata_{dev}_to_{ext}")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("A", "B")))
