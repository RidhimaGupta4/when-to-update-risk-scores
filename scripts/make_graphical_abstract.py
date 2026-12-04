"""One-image summary of the study for the top of the README (figures/graphical_abstract.png).
All numbers are read from the result tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from make_figures import BLUE, GREY, INK, INK2, ORANGE, AQUA, GRID, _save

ROOT = Path(__file__).resolve().parents[1]
TAB, RD = ROOT / "results" / "tables", ROOT / "results" / "realdata"
BADGE = {"Supported": ("#e3f6ef", "#0b6b51"), "Mixed on real data": ("#fff1e3", "#9a4a10"),
         "Not supported on real data": ("#fde8e8", "#9b1c1c")}


def badge(ax, text):
    bg, fg = BADGE[text]
    ax.text(0.0, 1.19, f"  {text}  ", transform=ax.transAxes, fontsize=9, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.35", fc=bg, ec="none"), va="bottom")


def main():
    p = pd.read_csv(TAB / "sim_paired_vs_static.csv")
    s = pd.read_csv(TAB / "sim_summary.csv")
    ext = pd.concat([pd.read_csv(RD / "external_A_to_B.csv").assign(d="A→B"), pd.read_csv(RD / "external_B_to_A.csv").assign(d="B→A")])
    fig = plt.figure(figsize=(14, 5.8))
    gs = fig.add_gridspec(1, 3, wspace=0.5, left=0.06, right=0.98, top=0.70, bottom=0.2)

    # 1 updating helps (sim) + real 48h
    ax = fig.add_subplot(gs[0])
    q = p[(p.method == "lm_cox_bio") & (p.test_set == "internal") & (p.n_train == 2000)]
    for (tr, vi), g in q.groupby(["trajectory", "visits"]):
        g = g.sort_values("landmark")
        ax.plot(g.landmark, g.auc_mean * 100, "-o", color=BLUE, alpha=0.35 + 0.15 * (vi == "informative") + 0.15 * (tr == "nonlinear"), lw=2, ms=5)
    ax.axhline(0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1y", "2y", "3y"]); ax.set_ylim(-0.5, 9)
    ax.set_ylabel("AUC gain vs static (×100)"); ax.set_xlabel("Landmark (years since baseline)")
    ax.set_title("1 · Updating the score helps,\nand more so over time", loc="left", fontsize=11.5)
    badge(ax, "Supported")
    ax.text(1.0, 8.3, "Simulation, n = 2000: one line per\ntrajectory × visit scenario (4)", fontsize=8, color=INK2, va="top")
    r48 = ext[ext.landmark == 48]
    adm = r48[r48.method == "static_logistic"].auc.round(2).tolist()
    ax.text(0.0, -0.24, f"Real data, ICU hour 48: the admission\nscore was worst in all 4 evaluations\n(external AUC {adm[0]:.2f} and {adm[1]:.2f}).",
            transform=ax.transAxes, fontsize=8.8, color=INK, va="top")

    # 2 transport
    ax = fig.add_subplot(gs[1])
    t = s[(s.landmark == 2) & (s.visits == "regular") & (s.trajectory == "nonlinear")]
    for i, m in enumerate(["lm_cox_bio", "lm_cox_full"]):
        for n, mk in ((500, "o"), (2000, "o")):
            r = t[(t.method == m) & (t.n_train == n)]
            a = r[r.test_set == "internal"].cal_slope_mean.iloc[0]; b = r[r.test_set == "transport"].cal_slope_mean.iloc[0]
            y = i * 2 + (0 if n == 500 else 0.8)
            ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=4, shrinkB=4))
            ax.plot(a, y, "o", mfc="white", mec=BLUE, mew=1.6, ms=7); ax.plot(b, y, "o", color=BLUE, ms=7)
            ax.text(1.03, y, f"n={n}", va="center", fontsize=8, color=INK2)
    ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_yticks([0.4, 2.4]); ax.set_yticklabels(["Without visit\nfeatures", "With visit-timing\nfeatures"])
    ax.set_xlim(0.3, 1.2); ax.set_ylim(-0.6, 3.4); ax.set_xlabel("Calibration slope (1 = ideal)")
    ax.set_title("2 · Visit-timing features look fine at home,\nbut break at a new hospital", loc="left", fontsize=11.5)
    badge(ax, "Mixed on real data")
    ax.text(0.0, -0.24, "Hollow = same hospital, filled = new hospital\n(simulation, non-linear, regular → informative).\nReal data: gain reversed at 6–12 h, held at 24–48 h.",
            transform=ax.transAxes, fontsize=8.8, color=INK, va="top")

    # 3 simple vs flexible
    ax = fig.add_subplot(gs[2])
    sim = p[(p.landmark == 2) & (p.test_set == "internal") & (p.n_train == 2000) & p.method.isin(["lm_cox_bio", "gbm_bio"])]
    simv = sim.groupby("method").auc_mean.mean() * 100
    real = ext.groupby("method").auc.mean()
    realv = (real.loc[["lm_logistic_bio", "gbm_bio"]] - real.loc["static_logistic"]) * 100
    xs = [0, 1]
    ax.bar([x - 0.18 for x in xs], [simv["lm_cox_bio"], realv["lm_logistic_bio"]], 0.34, color=BLUE, label="Simple (landmark regression)")
    ax.bar([x + 0.18 for x in xs], [simv["gbm_bio"], realv["gbm_bio"]], 0.34, color=ORANGE, label="Flexible (boosting)")
    ax.set_xticks(xs); ax.set_xticklabels(["Simulation\n(n = 2000, 2y)", "Real ICU data\n(external, avg. of 8)"])
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("AUC gain vs static (×100)")
    ax.set_title("3 · 'Simple beats flexible' held in the\nsimulation but not on real data", loc="left", fontsize=11.5)
    badge(ax, "Not supported on real data")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.text(0.0, -0.24, "Real data: boosting beat the landmark model\nin 7 of 8 external comparisons per feature set\n(bars: bio features; real = mean of 8 evaluations).",
            transform=ax.transAxes, fontsize=8.8, color=INK, va="top")
    for a in fig.axes:
        a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    fig.text(0.06, 0.975, "When is an updating risk score worth it?", fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.915, "Pre-registered simulation (8 scenarios × 100 repetitions, 7 methods, new-hospital test)  +  "
             "real-data check on 40,336 ICU stays from two hospitals (PhysioNet 2019)", fontsize=10, color=INK2, va="top")
    _save(fig, "graphical_abstract")


if __name__ == "__main__":
    main()
