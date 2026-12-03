"""Publication figures for the simulation study (reads results/tables/*.csv).

Visual encoding, identical in every figure
    colour        = model family   (grey static Cox, blue landmark Cox, orange boosting,
                                    aqua Bayesian joint model, black oracle)
    y-axis label  = the exact method (bio / full feature set is written in the label)
    marker fill   = training size  (hollow n = 500, filled n = 2000)
    error bars    = ±1.96 Monte Carlo SE
Palette validated with the dataviz validator (CVD-safe, 3 hues + neutrals); because two
hues are below 3:1 contrast on white, every mark is also labelled in text.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TAB = ROOT / "results" / "tables"
FIG = ROOT / "figures"

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
METHODS = [  # order top -> bottom in every dot plot
    ("static_cox", "Static Cox (baseline only)", GREY),
    ("lm_cox_bio", "Landmark Cox · bio", BLUE),
    ("lm_cox_full", "Landmark Cox · full", BLUE),
    ("gbm_bio", "Boosting · bio", ORANGE),
    ("gbm_full", "Boosting · full", ORANGE),
    ("joint_bayes", "Bayesian joint model", AQUA),
    ("oracle", "Oracle (true state, ceiling)", INK),
]
LABEL = {m: l for m, l, _ in METHODS}
COLOUR = {m: c for m, _, c in METHODS}
SCEN_TITLE = {("linear", "regular"): "Linear trajectories · regular visits",
              ("linear", "informative"): "Linear trajectories · informative visits",
              ("nonlinear", "regular"): "Non-linear trajectories · regular visits",
              ("nonlinear", "informative"): "Non-linear trajectories · informative visits"}
LANDMARK = 2.0

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "axes.grid.axis": "x",
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False, "text.color": INK,
})


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)
    print("saved", name)


def _title(fig, title, subtitle):
    fig.text(0.01, 1.0, title, fontsize=13, fontweight="bold", color=INK, va="bottom")
    fig.text(0.01, 0.985, subtitle, fontsize=9, color=INK2, va="top")


def _legend_fill(ax_or_fig, loc="lower center", bbox=(0.5, -0.04)):
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="Training n = 500"),
         plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=7, label="Training n = 2000"),
         plt.Line2D([], [], color=INK2, lw=1.2, label="±1.96 Monte Carlo SE")]
    ax_or_fig.legend(handles=h, loc=loc, bbox_to_anchor=bbox, ncol=3, fontsize=8.5)


def dot_panel(ax, d, value, mcse, methods, zero=None, xlabel="", show_y=True):
    """One dot-plot panel: methods on the y-axis, n = 500 hollow, n = 2000 filled."""
    ys = {m: i for i, m in enumerate(methods)}
    for n, off, filled in ((500, 0.17, False), (2000, -0.17, True)):
        dn = d[d["n_train"] == n].set_index("method")
        for m in methods:
            if m not in dn.index or pd.isna(dn.loc[m, value]):
                continue
            x, e, c = dn.loc[m, value], 1.96 * dn.loc[m, mcse], COLOUR[m]
            y = ys[m] + off
            ax.plot([x - e, x + e], [y, y], color=c, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(x, y, "o", ms=6.5, mfc=c if filled else "white", mec=c, mew=1.6, zorder=3)
    if zero is not None:
        ax.axvline(zero, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([LABEL[m] for m in methods] if show_y else [])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xlabel(xlabel)


# ----------------------------------------------------------------------------------------
def fig_data_generation():
    """What the simulated data look like: hidden state, measurements, events."""
    from dynpred.dgm import DGMParams, simulate
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, regime, title in ((axes[0], "regular", "Regular visits: measured every 6 months"),
                              (axes[1], "informative", "Informative visits: sicker → measured more")):
        p = replace(DGMParams(), sd_ou=0.6, visit_regime=regime)
        sim = simulate(400, p, np.random.default_rng(42), censor=False)
        P = sim.patients
        # two patients with an event before 5y and two without, same seed in both panels
        ev = P[(P.delta == 1) & (P.T_obs < 5) & (P.T_obs > 2.5) & (P.G == 0)].head(2)
        ne = P[(P.T_obs >= 6) & (P.G == 0)].head(2)
        for (_, r), c in zip(pd.concat([ev, ne]).iterrows(), [ORANGE, ORANGE, BLUE, BLUE]):
            k_end = int(min(r.T_obs, 6) / 0.01)
            ax.plot(sim.grid[:k_end], sim.eta_grid[int(r.id), :k_end], color=c, lw=1.6, alpha=0.9)
            v = sim.visits[(sim.visits.id == r.id) & (sim.visits.t <= min(r.T_obs, 6))]
            ax.plot(v.t, v.y, "o", ms=4.2, mfc="white", mec=c, mew=1.2)
            if r.delta == 1 and r.T_obs <= 6:
                ax.plot(r.T_obs, sim.eta_grid[int(r.id), k_end - 1], "X", ms=9, color=c, mec=SURF, mew=1)
        for s in (1, 2, 3):
            ax.axvline(s, color=GRID, lw=1.2, zorder=0)
            ax.text(s, 1.0, f"landmark {s}y", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left", pad=16)
        ax.set_xlabel("Years since baseline")
        ax.grid(axis="y", color=GRID)
        ax.set_xlim(0, 6)
    axes[0].set_ylabel("Hidden health state (higher = sicker)")
    h = [plt.Line2D([], [], color=ORANGE, lw=1.6, label="Patient who has the event"),
         plt.Line2D([], [], color=BLUE, lw=1.6, label="Patient without event (to 6y)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Noisy measurement"),
         plt.Line2D([], [], marker="X", ls="", color=INK, label="Event")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    _title(fig, "The simulated world", "Same patients' biology, two measurement policies. Lines = true (hidden) state; "
           "dots = what a model actually sees.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "fig1_simulated_data")


def fig_gain(paired, summ):
    """Paired gain in AUC over the static score, every scenario, internal test, landmark 2y."""
    methods = [m for m, _, _ in METHODS if m != "static_cox"]
    d = paired[(paired.test_set == "internal") & (paired.landmark == LANDMARK)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title) in zip(axes.flat, SCEN_TITLE.items()):
        dd = d[(d.trajectory == key[0]) & (d.visits == key[1])]
        dot_panel(ax, dd, "auc_mean", "auc_mcse", methods, zero=0, show_y=ax in axes[:, 0],
                  xlabel="Gain in AUC over the static score" if ax in axes[1] else "")
        ax.set_title(title, loc="left")
    _legend_fill(fig, bbox=(0.5, -0.03))
    _title(fig, "Does updating the risk score help?",
           "Paired difference in AUC vs the baseline-only Cox model · predicting events in the next 2 years at the "
           "2-year landmark · internal test set · joint model paired on its own 20/5-repetition subset")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(fig, "fig2_gain_from_updating")


def fig_transport(summ):
    """Calibration slope: same hospital vs new hospital with the other visit policy."""
    methods = [m for m, _, _ in METHODS]
    d = summ[(summ.landmark == LANDMARK) & (summ.n_train == 2000)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title) in zip(axes.flat, SCEN_TITLE.items()):
        dd = d[(d.trajectory == key[0]) & (d.visits == key[1])]
        other = "regular" if key[1] == "informative" else "informative"
        ys = {m: i for i, m in enumerate(methods)}
        for m in methods:
            a = dd[(dd.method == m) & (dd.test_set == "internal")]
            b = dd[(dd.method == m) & (dd.test_set == "transport")]
            if a.empty or b.empty:
                continue
            xa, xb, c, y = a.cal_slope_mean.iloc[0], b.cal_slope_mean.iloc[0], COLOUR[m], ys[m]
            ax.annotate("", xy=(xb, y), xytext=(xa, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=4, shrinkB=4, mutation_scale=11))
            ax.plot(xa, y, "o", ms=6.5, mfc="white", mec=c, mew=1.6, zorder=3)
            ax.plot(xb, y, "o", ms=6.5, mfc=c, mec=c, zorder=3)
        ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([LABEL[m] for m in methods] if ax in axes[:, 0] else [])
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.set_title(f"{title}\n→ new hospital: {other} visits", loc="left", fontsize=9.5)
        if ax in axes[1]:
            ax.set_xlabel("Calibration slope (1 = ideal; < 1 = too extreme, > 1 = too timid)")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="Same hospital (internal test)"),
         plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=7, label="New hospital (transport test)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=2)
    _title(fig, "What breaks when the measurement policy changes?",
           "Calibration slope at the 2-year landmark, training n = 2000 · arrows go from the training hospital to a "
           "hospital with the other visit policy · joint model on its 5-repetition subset")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(fig, "fig3_transport")


def fig_minority(summ):
    """Calibration-in-the-large in the under-measured minority group, by training size."""
    methods = [m for m, _, _ in METHODS]
    d = summ[(summ.landmark == LANDMARK) & (summ.test_set == "internal")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title) in zip(axes.flat, SCEN_TITLE.items()):
        dd = d[(d.trajectory == key[0]) & (d.visits == key[1])]
        dot_panel(ax, dd, "cal_intercept_min_mean", "cal_intercept_min_mcse", methods, zero=0,
                  show_y=ax in axes[:, 0],
                  xlabel="")
        ax.set_title(title, loc="left")
    fig.supxlabel("Calibration-in-the-large, minority group (0 = ideal; > 0 = risk under-estimated)", y=0.035,
                  fontsize=9, color=INK2)
    _legend_fill(fig, bbox=(0.5, -0.03))
    _title(fig, "Is the under-measured minority group served as well?",
           "Minority group (15% of patients, measured half as often) · internal test · 2-year landmark")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(fig, "fig4_minority_calibration")


def fig_net_benefit(paired):
    # joint model excluded: only 5 repetitions at n = 2000, so an unpaired visual comparison with the
    # 100-repetition methods would mislead; its paired comparison is in Fig. 6 / sim_bayes_paired.csv
    methods = [m for m, _, _ in METHODS if m not in ("static_cox", "joint_bayes")]
    d = paired[(paired.landmark == LANDMARK) & (paired.n_train == 2000)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title) in zip(axes.flat, SCEN_TITLE.items()):
        dd = d[(d.trajectory == key[0]) & (d.visits == key[1])].copy()
        # reuse the dot panel: internal = hollow (as "500" slot), transport = filled (as "2000" slot)
        dd["n_train"] = dd["test_set"].map({"internal": 500, "transport": 2000})
        dd[["nb_15_mean", "nb_15_mcse"]] = dd[["nb_15_mean", "nb_15_mcse"]] * 1000
        dot_panel(ax, dd, "nb_15_mean", "nb_15_mcse", methods, zero=0, show_y=ax in axes[:, 0],
                  xlabel="")
        ax.set_title(title, loc="left")
    fig.supxlabel("Extra true positives per 1,000 patients, net of false alarms (vs static)", y=0.035,
                  fontsize=9, color=INK2)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="Same hospital"),
         plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=7, label="New hospital"),
         plt.Line2D([], [], color=INK2, lw=1.2, label="±1.96 Monte Carlo SE")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3)
    _title(fig, "Is the gain clinically useful?",
           "Paired difference in net benefit at a 15% risk threshold vs the static score · training n = 2000 · "
           "2-year landmark · joint model: paired comparison in Fig. 6")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(fig, "fig5_net_benefit")


def fig_overview(paired):
    """Results at a glance: every scenario x method x landmark, internal and transport."""
    methods = [m for m, _, _ in METHODS if m != "static_cox"]
    d = paired[paired.n_train == 2000]
    cols = []
    for ts in ("internal", "transport"):
        for (tr, vi) in SCEN_TITLE:
            for s in (1.0, 2.0, 3.0):
                cols.append((ts, tr, vi, s))
    M = np.full((len(methods), len(cols)), np.nan)
    for j, (ts, tr, vi, s) in enumerate(cols):
        dd = d[(d.test_set == ts) & (d.trajectory == tr) & (d.visits == vi) & (d.landmark == s)].set_index("method")
        for i, m in enumerate(methods):
            if m in dd.index:
                M[i, j] = dd.loc[m, "auc_mean"]
    lim = np.nanmax(np.abs(M))
    cmap = mpl.colors.LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(12, 3.9))
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j] * 100:+.1f}", ha="center", va="center", fontsize=6.6,
                        color=INK if abs(M[i, j]) < 0.65 * lim else SURF)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([LABEL[m] for m in methods])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{int(s)}y" for *_, s in cols], fontsize=7.5)
    for k, (ts, tr, vi) in enumerate([(ts, tr, vi) for ts in ("internal", "transport") for (tr, vi) in SCEN_TITLE]):
        lab = f"{'lin' if tr == 'linear' else 'non-lin'} · {vi[:4]}." if ts == "internal" else \
            f"{'lin' if tr == 'linear' else 'non-lin'} · {vi[:4]}.→{'info' if vi == 'regular' else 'regu'}."
        ax.text(3 * k + 1, -0.9, lab, ha="center", fontsize=7.5, color=INK2)
        if k:
            ax.axvline(3 * k - 0.5, color=SURF, lw=3 if k != 4 else 6)
    ax.text(5.5, -1.7, "SAME HOSPITAL (internal test)", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(17.5, -1.7, "NEW HOSPITAL (trained policy → tested policy)", ha="center", fontsize=8.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("AUC gain vs static (×100)", color=INK2)
    cb.outline.set_visible(False)
    _title(fig, "Results at a glance", "Paired AUC gain over the static score (×100) for every scenario, landmark "
           "and test set · training n = 2000 · blue = better than static, red = worse · joint model on its "
           "5-repetition subset per scenario")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, "fig0_overview_heatmap")


def fig_joint(bpaired):
    """Bayesian joint model vs landmark Cox (bio) on the same repetitions."""
    d = bpaired[(bpaired.reference == "lm_cox_bio") & (bpaired.landmark == LANDMARK)]
    scen = [(tr, vi, n) for (tr, vi) in SCEN_TITLE for n in (500, 2000)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, (val, xl) in zip(axes, (("auc", "AUC difference (joint − landmark Cox bio)"),
                                    ("cal_slope", "Calibration-slope difference (joint − landmark Cox bio)"))):
        for ts, off, filled in (("internal", -0.15, False), ("transport", 0.15, True)):
            for i, (tr, vi, n) in enumerate(scen):
                r = d[(d.trajectory == tr) & (d.visits == vi) & (d.n_train == n) & (d.test_set == ts)]
                if r.empty:
                    continue
                x, e = r[f"{val}_mean"].iloc[0], 1.96 * r[f"{val}_mcse"].iloc[0]
                ax.plot([x - e, x + e], [i + off] * 2, color=AQUA, lw=1.6)
                ax.plot(x, i + off, "o", ms=6.5, mfc=AQUA if filled else "white", mec=AQUA, mew=1.6)
        ax.axvline(0, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_xlabel(xl)
    reps = d.groupby(["trajectory", "visits", "n_train"]).n_reps.max()
    axes[0].set_yticks(range(len(scen)))
    axes[0].set_yticklabels([f"{'Linear' if tr == 'linear' else 'Non-linear'} · {vi} · n={n} "
                             f"(R={int(reps.get((tr, vi, n), 0))})" for tr, vi, n in scen])
    axes[0].set_ylim(len(scen) - 0.5, -0.5)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=AQUA, mew=1.4, ms=7, label="Same hospital"),
         plt.Line2D([], [], marker="o", ls="", mfc=AQUA, mec=AQUA, ms=7, label="New hospital"),
         plt.Line2D([], [], color=AQUA, lw=1.4, label="±1.96 Monte Carlo SE (paired)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3)
    _title(fig, "Does the Bayesian joint model earn its complexity?",
           "Paired differences vs landmark Cox (bio) on the same repetitions · 2-year landmark · "
           "correctly specified only in the linear scenarios")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    _save(fig, "fig6_joint_model")


def main():
    summ = pd.read_csv(TAB / "sim_summary.csv")
    paired = pd.read_csv(TAB / "sim_paired_vs_static.csv")
    if (TAB / "sim_bayes_paired.csv").exists():
        bp = pd.read_csv(TAB / "sim_bayes_paired.csv")
        paired = pd.concat([paired, bp[bp.reference == "static_cox"]], ignore_index=True)
        fig_joint(bp)
    fig_data_generation()
    fig_overview(paired)
    fig_gain(paired, summ)
    fig_transport(summ)
    fig_minority(summ)
    fig_net_benefit(paired)


if __name__ == "__main__":
    main()
