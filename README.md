# When is an updating risk score worth it? 

### A pre-registered simulation study of dynamic clinical prediction with irregular, informative measurements

![tests](https://img.shields.io/badge/tests-23%20passing-2ea44f) ![protocol](https://img.shields.io/badge/protocol-pre--registered%20%26%20hash--locked-257de0) ![python](https://img.shields.io/badge/python-3.11%2B-3776ab) ![real data](https://img.shields.io/badge/real%20data-40%2C336%20ICU%20stays-00b894) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

![Study at a glance](figures/graphical_abstract.png)

<p align="center">
<a href="https://ridhimagupta4.github.io/when-to-update-risk-scores/"><b>📊 Interactive dashboard</b></a> ·
<a href="REPORT.pdf"><b>📄 5-page report</b></a> ·
<a href="PROTOCOL.md">📋 Pre-registered protocol</a> ·
<a href="DEVIATIONS.md">⚠️ Deviations log</a> ·
<a href="RESPONSIBLE_RESEARCH.md">🛡️ Responsible research</a> ·
<a href="REPORTING_CHECKLIST.md">✅ Reporting checklist</a>
</p>

## Abstract

**Background.** Routine health records are measured irregularly, and more often when patients are sicker. Risk models built on them can update as data arrive, and can also exploit *how often* a patient is measured. It is unclear when updating is worth its cost, and whether measurement-frequency information survives a move to a hospital with different testing habits.

**Methods.** A pre-registered, hash-locked simulation study (ADEMP) compared seven approaches across 8 scenarios × 100 repetitions: a static Cox model, landmark Cox and gradient boosting with and without visit-timing features, a Bayesian joint model, and an oracle. Each model was tested at its own "hospital" and at one with the opposite measurement policy. The lessons were then checked on 40,336 ICU stays from two US hospital systems (PhysioNet/CinC 2019), each hospital used once as an untouched external test.

**Results.** In simulation, updating improved AUC by 0.036–0.046 and net benefit by 8–11 per 1,000 patients. Visit-timing features added at most 0.004 AUC at home, but cut the calibration slope to 0.40–0.82 at a new hospital. Boosting under-estimated risk in an under-measured minority group in every scenario. The Bayesian joint model gave no meaningful gain and failed its convergence rule in 18 of 100 fits, a failure reproduced independently in Stan. On real data, updating again helped late in the stay. The measurement-frequency warning was only partly borne out. Boosting, not the simple model, discriminated best, contradicting the simulation.

**Conclusions.** Update risk scores. Treat measurement-frequency features as site-specific until they are validated at a site with a different testing policy. Check calibration in groups that are measured less. Do not generalise "simple beats flexible" from a stylised simulation to rich real data.

---


In routine health data, sicker patients are measured more often, at irregular times. Risk models built on these records face three questions that a single benchmark score cannot answer:

1. Does **updating** a patient's risk as new measurements arrive beat a score computed **once**, and by how much?
2. When **how often** a patient is measured carries information about their health (*informative presence*), do models that use measurement timing look better than they really are?
3. What happens when such a model is moved to a **hospital with a different measurement policy**?

This repository answers them with a **simulation study in which the truth is known**, designed and reported to the ADEMP standard (Morris, White & Crowther, 2019). It compares seven methods, from a static Cox model to a Bayesian joint model, over 8 scenarios × 100 repetitions, testing each on a same-hospital set and a "new hospital" set. It then checks the lessons on **real data**: 40,336 ICU stays from the PhysioNet/CinC 2019 challenge (two US hospital systems), each hospital used once as an untouched external test. See [Part B](#part-b-real-data-check-physionet-2019).

> **Why it matters.** The organisers of the PhysioNet 2019 sepsis challenge reported that algorithms which overfitted the shared databases did worse on the hidden hospital, especially when they encoded hospital-specific data-collection behaviour (Reyna et al., 2020). This study isolates that mechanism in a setting where it can be measured exactly.

---

## Key findings

All numbers are means over 100 repetitions, at the 2-year landmark, with training n = 2000 unless stated. Paired AUC differences against the static score have Monte Carlo SE ≤ 0.0035 at n = 2000 (median 0.0008) and ≤ 0.0068 at n = 500. Every scenario, landmark and test set is in [`results/tables/`](results/tables).

| # | Finding | Evidence |
|---|---|---|
| **1** | **Updating helps, and the gain grows with time.** A landmark Cox model using the latest measurement and its recent slope beats the baseline-only score by **+0.036 to +0.046 AUC**, and adds **8–11 true positives per 1,000 patients** (net of false alarms) at a 15% risk threshold. The static score's AUC falls from 0.709 at 1 year to 0.673 at 3 years; the updating model's rises from 0.723 to 0.747 (non-linear, informative visits). | Fig. 2, Fig. 5 |
| **2** | **The observed data capture 55–66% of the achievable gain.** A model that knew the true hidden state (the oracle, which no real analyst has) would gain +0.065 to +0.070 AUC. The rest is lost to measurement noise and staleness. | Fig. 2 |
| **3** | **Simple beat flexible, in every scenario.** Gradient boosting gained only +0.025 to +0.034 AUC at n = 2000, and **≈ 0 to +0.010 at n = 500**, where its calibration slope fell to **0.69–0.73** (overfitting). The landmark Cox model's slope stayed at 0.91–0.99. | Fig. 2, tables |
| **4** | **Measurement-timing features add almost nothing at home and break abroad.** At the training hospital, visit features added at most **+0.004 AUC** (averaged over landmarks). Moved to a hospital with informative visiting, the same Cox model's calibration slope dropped to **0.82 (linear) and 0.68 (non-linear)**, and to **0.51 and 0.40 at n = 500**. Its AUC fell **0.03–0.07 below** the identical model without visit features. Moved the other way, predictions became too timid (slope **1.22**). The model without visit features stayed close to 1 (0.89–1.02 at n = 2000). | Fig. 3, Fig. 0 |
| **5** | **Boosting under-estimated risk in the under-measured minority group** in every scenario. Calibration-in-the-large was **+0.13 to +0.24** on the log-odds scale (observed/expected 1.10–1.21), and a 4× larger training set did not fix it. Cox-type models stayed within ±0.07 of zero. | Fig. 4 |
| **6** | **Visit-count features made the Cox fit numerically fragile.** In 24 of 800 repetitions (3%), all under informative visiting, the model with visit counts failed to converge with the default optimiser (26 failed fits, **20 of them silent**: a warning, not an error). The model without them never did. Found by an automated audit, fixed, and reported ([`DEVIATIONS.md`](DEVIATIONS.md)). | audit CSV |
| **7** | **The Bayesian joint model did not earn its complexity here.** On the same repetitions, its AUC was only **−0.005 to +0.012** above landmark Cox (paired MCSE ≤ 0.003), with **no gain in net benefit** (−1 to +3 per 1,000). When misspecified (non-linear trajectories with informative visits) its calibration slope fell to **0.83**. Sampling was fragile: **18 of 100 fits** broke the pre-registered R-hat rule, 8 of them severely (R-hat 19–55: chains stuck in different modes), mostly at n = 2000. Excluding flagged fits changes no conclusion. | Fig. 6, `stan_diagnostics.csv` |

**On real ICU data (Part B)** the picture was partly confirmed and partly not:

| # | Real-data finding (PhysioNet 2019, each hospital evaluated once as the external test) |
|---|---|
| **R1** | **Updating helped late in the stay, as the simulation predicted.** At ICU hour 48, the frozen admission score was the worst model in all four evaluations (external AUC 0.52 and 0.43). Landmark models reached 0.54–0.65. |
| **R2** | **The measurement-frequency warning was only partly borne out.** In hospital A, adding how often labs were taken raised the logistic model's internal AUC by +0.06 to +0.09. At hospital B that gain **reversed at hours 6 and 12** (−0.01, −0.03) but **held at 24 and 48** (+0.08, +0.02), and the reverse direction showed no consistent pattern. With 59–330 sepsis cases per landmark the bootstrap intervals overlap: **inconclusive, not confirmed.** |
| **R3** | **"Simple beats flexible" did NOT transfer.** Boosting had a higher external AUC than the landmark logistic model with the same features in 7 of 8 comparisons, for both feature sets (best: 0.70 A→B, 0.65 B→A). With about 70 sparse, non-linear features and about 19,000 patients per landmark, flexibility paid. This marks the limit of simulation finding 3, which had one biomarker and linear effects. |
| **R4** | **Nothing transported cleanly.** The sepsis-label rate was about twice as high in A (1.1–2.4%) as in B (0.7–1.4%), so every model's calibration-in-the-large shifted at the other hospital, and no model kept a calibration slope near 1 at every landmark. |
| **R5** | **Net benefit at the pre-registered 15% threshold was ≈ 0 for every model.** With a 1–2% event rate almost nobody crosses 15%. The threshold was set for the simulation and is uninformative here. It is reported as it is, not changed after seeing the results. |

**In one sentence:** update the risk score; treat measurement-frequency features as site-specific until shown otherwise; and do not assume that the simple model wins on rich real data. The simulation's "simple beats flexible" result held in its own world but not in the ICU data.

![Results at a glance](figures/fig0_overview_heatmap.png)

---

## Interactive dashboard

**[Open the live dashboard →](https://ridhimagupta4.github.io/when-to-update-risk-scores/)** (or open `docs/index.html` locally). One self-contained page, generated from the result files by `scripts/build_dashboard.py`, so it cannot drift from the analysis.

- **Overview:** headline numbers, three question-and-answer cards with mini charts, and a scorecard of what held up on real data and what didn't.
- **What models see:** simulated patients from the study's own simulator. Drag the prediction time to see what each method may use, switch between regular and informative visiting, and reveal the hidden state and outcome.
- **Explorers:** every simulation scenario, the new-hospital test, a heatmap of all 288 paired comparisons, both real-data directions, and Bayesian-model diagnostics, including Stan vs NumPyro.
- **Real-data calibration and decision curves:** computed from the saved locked predictions and labelled **exploratory** (not pre-registered).
- **Built for reviewers:** hover details with Monte Carlo SEs and CIs, table views, CSV and SVG download per chart, shareable links to any exact view, dark mode, keyboard navigation, and reduced-motion support.

| Overview | What models see | Real data |
|---|---|---|
| ![Dashboard overview](figures/dashboard_preview_overview.png) | ![What models see](figures/dashboard_preview_patients.png) | ![Real data](figures/dashboard_preview_realdata.png) |

---

## Study design (ADEMP)

The full protocol is in [`PROTOCOL.md`](PROTOCOL.md). It was written and **hash-locked before any final run**: `run_simulation.py --mode final` refuses to start if the protocol has changed (lock `0201d98acb77…`).

| | |
|---|---|
| **Aims** | A1 updating vs static · A2 informative presence · A3 transport to a new measurement policy · A4 minority-group calibration vs sample size · A5 does a Bayesian joint model earn its complexity? |
| **Data-generating mechanism** | Hidden health state = random intercept + random slope (+ Ornstein–Uhlenbeck drift in the non-linear scenarios). Weibull event hazard driven by the current state. Noisy biomarker. Regular **or** informative (sicker → measured more) visits; a 15% minority group measured half as often. |
| **Design** | 2 trajectory shapes × 2 visit processes × 2 training sizes (500, 2000) = **8 scenarios**, 100 repetitions each. Independent test sets of 5,000 patients with complete follow-up, from the **same** and from the **other** visit policy. |
| **Estimand** | P(event in the next 2 years \| event-free at landmark s, information up to s), for s = 1, 2, 3 years |
| **Methods** | 7 (table below) |
| **Performance** | Primary: AUC, calibration slope, minority calibration-in-the-large, net benefit at 15%. Secondary: Brier, scaled Brier, calibration intercept, O/E, net benefit at 10% and 20%, minority AUC and slope. All with Monte Carlo SE; comparisons paired within repetition. |

![The simulated world](figures/fig1_simulated_data.png)

### Methods compared

| Method | What it uses | Why it is here |
|---|---|---|
| **Static Cox** | Baseline covariates + first measurement, fitted once | The score most clinics actually use |
| **Landmark Cox · bio** | Last value + recent slope (≥ 3-month span), one model per landmark (van Houwelingen, 2007) | Standard dynamic prediction |
| **Landmark Cox · full** | bio + visits in the last year + time since last visit | Uses measurement timing (informative presence) |
| **Boosting · bio / full** | Histogram gradient boosting on the binary window outcome, IPCW-weighted; tuned by grouped inner CV | The flexible ML alternative |
| **Bayesian joint model** | Linear mixed model + Weibull survival linked through the current value; NUTS in NumPyro, cross-checked fit by fit in **Stan** (CmdStan 2.40.0); posterior predictive dynamic risk with importance sampling (Rizopoulos, 2011) | The principled "hidden state" approach. **Correctly specified only in the linear scenarios.** It is misspecified when trajectories are non-linear or visits are informative, so the study is not rigged in its favour. |
| **Oracle** | The true hidden state at s | Ceiling only; never observable |

---

## Results

### 1. Does updating help?

![Gain from updating](figures/fig2_gain_from_updating.png)

The landmark Cox model was the best observable method in every scenario. The gain from updating was similar for linear and non-linear trajectories, and it **grew with time since baseline** as the baseline measurement went stale.

### 2. What breaks at a new hospital?

![Transport](figures/fig3_transport.png)

This is the central result. Inside the training hospital, adding visit-timing features looks harmless: AUC changes by −0.005 to +0.004 (averaged over landmarks). A model tuned only on internal validation would keep them. At a hospital whose clinicians measure sicker patients more often, those features turn a well-calibrated model into an over-confident one (calibration slope 0.40–0.82), while the model without them stays close to 1. **Internal validation could not have revealed this.**

### 3. Who is served worse?

![Minority calibration](figures/fig4_minority_calibration.png)

The 15% minority group is measured half as often and has a slightly higher baseline hazard. Cox-type models, which estimate the group effect explicitly, stayed calibrated. Boosting, with shallow trees and a minimum leaf size of 20, under-used the group variable and **systematically under-estimated this group's risk**, and more data did not fix it.

### 4. Is the gain clinically useful?

![Net benefit](figures/fig5_net_benefit.png)

### 5. Does the Bayesian joint model earn its complexity?

Run on 20 repetitions per n = 500 scenario and 5 per n = 2000 scenario (the same seeds as the core runs, so comparisons are **paired**). Every number below has its Monte Carlo SE in `results/tables/sim_bayes_paired.csv`.

| | Joint model − landmark Cox (bio), 2-year landmark |
|---|---|
| **AUC, same hospital** | −0.005 to +0.012. Largest when the joint model is correctly specified and data are small (linear, regular, n = 500: +0.012 ± 0.002) |
| **AUC, new hospital** | +0.005 to +0.013 |
| **Net benefit at 15%** | −1 to +3 per 1,000 patients: no clinically useful difference |
| **Calibration slope** | Joint model 0.83 (non-linear, informative) to 1.02 (linear, regular). It degrades exactly when its assumptions fail. |
| **Convergence** | 18/100 fits flagged (R-hat > 1.05). 8 had R-hat 19–55 with effective sample size ≈ 1 and up to 398 divergent transitions. 8 of the 20 fits at n = 2000 (40%) were flagged, against 10 of 80 at n = 500 (13%); 6 of the 8 severe failures were at n = 2000. |
| **Sensitivity (flagged fits excluded)** | Same conclusions: AUC difference −0.001 to +0.011 internal. |

**Reading.** A small, consistent edge in discrimination, no edge in clinical usefulness, worse calibration under misspecification, and a sampler that needed more than the pre-registered budget (2 chains × 400 warmup) at n = 2000. On this evidence the transparent landmark model is the better default. The joint model's case rests on settings this study did not test: many sparse measurements per patient, or a real need for posterior uncertainty.

![Joint model](figures/fig6_joint_model.png)

---

## Part B: real-data check (PhysioNet 2019)

| | |
|---|---|
| **Data** | PhysioNet/Computing in Cardiology Challenge 2019, CC BY 4.0. Training set A has 20,336 ICU stays and set B 20,000, from two different US hospital systems (file counts verified after download). Hourly vitals, labs and demographics. |
| **Design** | Develop on one hospital (patient-grouped nested CV), then evaluate **once** on the other: the script writes a flag file and refuses a second evaluation. Both directions: A→B (primary) and B→A (secondary). |
| **Landmarks / outcome** | ICU hours 6, 12, 24 and 48. Outcome: first `SepsisLabel = 1` in the next 12 hours. The label is set 6 h before the clinical sepsis time, so this targets onset about 6–18 h ahead. Leaving the ICU without a label is a non-event (cumulative-incidence estimand). |
| **Methods** | Admission score (hour 6), landmark logistic bio/full, boosting bio/full. "bio" uses **no** missingness indicators, so it carries no testing-frequency information. "full" adds lab counts, hours since the last lab and missingness indicators. |

**Cohorts** (at risk / sepsis cases in the next 12 h):

| Landmark | Hospital A | Hospital B |
|---|---|---|
| 6 h | 19,473 / 330 (1.7%) | 19,615 / 152 (0.8%) |
| 12 h | 19,531 / 250 (1.3%) | 19,191 / 129 (0.7%) |
| 24 h | 15,596 / 164 (1.1%) | 14,357 / 113 (0.8%) |
| 48 h | 4,756 / 112 (2.4%) | 4,116 / 59 (1.4%) |

![Real data A to B](figures/fig7_realdata_A_to_B.png)
![Real data B to A](figures/fig7_realdata_B_to_A.png)

Hollow markers show cross-validated performance at the development hospital; filled markers show the single locked evaluation at the other hospital, with 95% patient-bootstrap intervals. Every number, including calibration intercepts, net benefit and the female/male subgroups, is in `results/realdata/`.

**Reading.** Real ICU data are harder than the simulation: external AUCs of 0.43–0.70, few events per landmark, and large between-hospital differences in sepsis-label rates. Finding R1 supports the simulation. R2 is inconclusive. R3 contradicts the simulation and shows where its simplifying assumptions stop applying.

Reproduce:

```bash
# download training_setA/ and training_setB/ (see the PhysioNet page) into data/
make realdata-dev     # development hospital only; the other hospital is never read
make realdata-final   # the single locked external evaluation (A -> B, then B -> A) + figures
```

---

## Rigour: how leakage and overfitting are prevented

Every rule below is enforced in code. Rules marked 🧪 have an automated test (`make test`).

| Rule | Where |
|---|---|
| 🧪 A prediction at landmark *s* uses **only measurements at t ≤ s**. Changing or adding every later measurement leaves features and joint-model predictions unchanged. | `features.py`, `joint.py`, `tests/test_leakage.py` |
| 🧪 Landmark sets contain only patients event-free and uncensored at *s*. The outcome comes only from (s, s+2]. Outcome columns never appear in any feature list. | `tests/test_leakage.py` |
| 🧪 IPCW drops rows whose window outcome is unknown, and its censoring model is fitted on training data only. | `methods.py` |
| Training, internal-test and transport-test data are **independent simulations** with separate seed streams. | `simulation.py` |
| Every tuning step (boosting grid, IPCW, joint-model posterior) sees **training data only**. Test sets are touched once, for scoring. | `simulation.py` |
| **Development and final runs use different root seeds.** The protocol is hash-locked, and the repetition count can't be changed in final mode. | `scripts/run_simulation.py` |
| 🧪 Test data have **complete follow-up**, so evaluation needs no censoring model. | `tests/test_leakage.py` |
| 🧪 Real data: features use ICU hours ≤ s only. `SepsisLabel` is never a feature. "bio" contains no measurement-process information. Imputation statistics come from the development hospital only. The locked hospital can be evaluated **once**. | `realdata.py`, `tests/test_realdata.py` |
| 🧪 Correctness: AUC matches scikit-learn; perfectly calibrated data give slope 1 and intercept 0; event-time inversion reproduces an exponential law; informative visits really track the hidden state; staged boosting predictions equal separate fits; the Cox fallback reaches the same estimate; silent Cox divergence is caught. | `tests/test_correctness.py` |

**Problems found and how they were handled.** Everything is in [`DEVIATIONS.md`](DEVIATIONS.md):

- An exploding slope feature, fixed in development before the lock.
- A tooling slip that started a final run early. Its outputs were deleted unread and the study rerun.
- Two Cox optimiser failure modes, one of them silent. Found by checking every repetition, fixed with lifelines' documented remedy, audited across all 800 repetitions, and the 24 affected ones rerun. Every other method reproduced bit for bit.

---

## Threats to validity

| Type | Threat | How it was addressed | What remains |
|---|---|---|---|
| **Internal** | Information leaking from after the prediction time | Leakage rules enforced in code and covered by tests (no later measurement can change a prediction) | None known |
| | Analysis tuned to the results | Protocol hash-locked; separate development and final seeds; external hospital read once (flag file) | Two procedures were added during the run (Cox fallback, at-risk rule). Both are documented, and neither was chosen by looking at performance. |
| | Silent numerical failures | Audit of every Cox fit; joint-model convergence rule; Stan cross-check | Joint-model results at n = 2000 rest on 5 repetitions per scenario |
| **External** | Simulation too simple to generalise | Two trajectory shapes, two visit regimes, two sample sizes; real-data check | One biomarker and linear effects. Finding 3 did **not** generalise to real data. |
| | Two hospitals are a small sample of sites | Both directions evaluated | Results may not transfer to UK settings or to multi-year primary-care records |
| **Construct** | Sepsis label ≠ clinical sepsis | Label definition and 6-hour shift explained | The label is an algorithmic definition, not a clinician diagnosis |
| | The 15% net-benefit threshold | Pre-specified, reported unchanged | Uninformative at a 1–2% event rate |
| **Statistical conclusion** | Monte Carlo noise mistaken for an effect | MCSE on every simulation estimate; paired comparisons | — |
| | Few real-data events | Bootstrap CIs; results called "inconclusive" where they overlap | No paired test between real-data methods was pre-registered |

## Responsible research

Covered in full in [`RESPONSIBLE_RESEARCH.md`](RESPONSIBLE_RESEARCH.md):

- **Data provenance and licensing:** synthetic data; PhysioNet under CC BY 4.0, integrity-checked.
- **Data ethics and governance:** no linkage, no re-identification, raw data not redistributed, hospital unit codes excluded.
- **Intended use:** a methods study, **not a clinical tool**.
- **Fairness:** minority-group calibration as a primary measure; real-data sex subgroups; ethnicity and deprivation unavailable, stated as a gap.
- **Integrity:** pre-registration, every deviation logged, and negative results reported with the same prominence as positive ones.
- **AI assistance:** disclosed.
- **Computing footprint:** about 13 CPU-hours, no GPU.

The self-assessed ADEMP and TRIPOD+AI checklist is in [`REPORTING_CHECKLIST.md`](REPORTING_CHECKLIST.md).

## Reproduce

```bash
git clone https://github.com/RidhimaGupta4/when-to-update-risk-scores.git && cd when-to-update-risk-scores
python -m pip install -r requirements.txt     # Python 3.11+
make test        # 23 tests: leakage, correctness, Part B pipeline
make final       # pre-registered final runs (≈ 1 h core + ≈ 1.5 h joint model on 2 CPU cores)
make analyse     # tables with Monte Carlo SEs   -> results/tables/
make figures     # figures (PNG + SVG)           -> figures/
make stan-check  # Stan cross-check of the joint model (needs CmdStan; set CMDSTAN=/path/to/cmdstan)
make dashboard   # rebuild the interactive dashboard -> docs/index.html (GitHub Pages)
```

Package versions are pinned in `requirements.txt`. The final simulation outputs (one CSV per repetition) are included, so `make analyse figures` reproduces every number and figure without rerunning the simulation.

## Repository layout

```
├── PROTOCOL.md                 pre-registered ADEMP protocol (hash-locked)
├── protocol.lock               SHA-256 of the protocol files
├── DEVIATIONS.md               everything that went wrong, and what was done
├── RESPONSIBLE_RESEARCH.md     data ethics, fairness, intended use, AI assistance, compute
├── REPORTING_CHECKLIST.md      self-assessed ADEMP + TRIPOD+AI checklist
├── REPORT.md / REPORT.pdf      5-page paper-style report
├── docs/index.html             interactive dashboard (GitHub Pages)
├── stan/joint_model.stan       Stan version of the joint model (cross-check)
├── config/protocol.yaml        machine-readable protocol (scenarios, seeds, repetitions)
├── src/dynpred/
│   ├── dgm.py                  data-generating mechanism (hidden state, events, visits)
│   ├── features.py             landmark data sets (leakage-guarded)
│   ├── methods.py              static Cox, landmark Cox, IPCW boosting, guarded Cox fitter
│   ├── joint.py                Bayesian joint model (NumPyro/NUTS) + dynamic prediction
│   ├── metrics.py              AUC, calibration, net benefit, subgroup measures
│   ├── simulation.py           one repetition: simulate -> fit -> predict -> score
│   └── realdata.py             PhysioNet 2019 landmark pipeline (Part B)
├── scripts/                    run, audit, analyse, figures (simulation and Part B)
├── tests/                      leakage, correctness and Part B pipeline tests
├── results/sim/final/          raw per-repetition results + convergence audit
├── results/tables/             summary tables (means, MCSEs, paired differences)
├── results/realdata/           Part B results (internal CV, locked external evaluations)
└── figures/                    all figures, PNG (300 dpi) and SVG, incl. graphical abstract
```

## Limitations

- **A simulation answers "under these conditions".** The data-generating mechanism is deliberately simple: one biomarker, one event type, two visit policies. Effect sizes are specific to it. The direction of each finding, and the mechanism behind it, is the transferable part.
- **The joint model ran on fewer repetitions** (20 per n = 500 scenario, 5 per n = 2000) because of compute (NUTS on 2 CPU cores). Its Monte Carlo SEs are larger and always shown.
- **Joint model: NumPyro primary, Stan cross-check.** All 100 joint-model fits use NumPyro. The same model in Stan (`stan/joint_model.stan`, CmdStan 2.40.0) was refitted on the same seeds and data for 9 of 12 pre-chosen fits: repetitions 0–1 of every n = 500 scenario, plus one n = 2000 fit. The other n = 2000 Stan fits ran over 30 minutes each and were stopped. Where both engines converged (6 fits), AUC differed by **≤ 0.001** and calibration slope by ≤ 0.03. Where they did not converge, they did not converge **together**: on the n = 2000 data set where NumPyro was flagged (R-hat 1.80), Stan also failed (R-hat 2.23, 263 divergences). So the convergence problems belong to the model and data, **not to the software**. Fit-by-fit table: `results/tables/stan_vs_numpyro.csv`. `make stan-check` or `scripts/run_stan_crosscheck.py --all` refits more.
- **Boosting used a small, fixed tuning grid** (depth 2–3, 100 or 250 trees). A larger search might narrow its gap with landmark Cox at n = 2000. It is unlikely to fix the minority under-estimation, which did not shrink with 4× more data.
- **Part B has few events** (59–330 sepsis cases per landmark), so differences between methods are imprecise, and no paired test between methods was pre-registered. ICU hourly data also differ from the years-long primary-care records where informative presence is most studied. The 15% net-benefit threshold, fixed for the simulation, is uninformative at a 1–2% event rate.

## How to cite

```bibtex
@software{gupta_when_to_update_2026,
  author  = {Gupta, Ridhima},
  title   = {When is an updating risk score worth it? A pre-registered simulation study of dynamic clinical prediction with irregular, informative measurements},
  year    = {2026},
  url     = {https://github.com/RidhimaGupta4/when-to-update-risk-scores},
  license = {MIT}
}
```

## Acknowledgements

The real-data analysis uses the PhysioNet/Computing in Cardiology Challenge 2019 data, made openly available by its organisers (Reyna et al.) through PhysioNet. Built with NumPy, SciPy, pandas, scikit-learn, lifelines, JAX/NumPyro, CmdStan/CmdStanPy and Matplotlib.

## References

- Morris TP, White IR, Crowther MJ. Using simulation studies to evaluate statistical methods. *Statistics in Medicine* 2019; 38(11): 2074–2102.
- van Houwelingen HC. Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics* 2007; 34(1): 70–85.
- Rizopoulos D. Dynamic predictions and prospective accuracy in joint models for longitudinal and time-to-event data. *Biometrics* 2011; 67(3): 819–829.
- Sisk R, Lin L, Sperrin M, et al. Informative presence and observation in routine health data: a review of methodology for clinical risk prediction. *JAMIA* 2021; 28(1): 155–166.
- Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine* 2020; 48(2): 210–217.
- Van Calster B, Nieboer D, Vergouwe Y, et al. A calibration hierarchy for risk models was defined: from utopia to empirical data. *Journal of Clinical Epidemiology* 2016; 74: 167–176.
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making* 2006; 26(6): 565–574.
- Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024; 385: e078378.
- Reyna M, Josef C, Jeter R, et al. *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet, 2019. doi:10.13026/v64v-d857.
- Pollard T, Moody BE, Lehman L, et al. PhysioNet as a global platform for biomedical research. *Nature Health* 2026. doi:10.1038/s44360-026-00096-z.

---

**Author:** Ridhima Gupta · MSc Statistics with Data Science (Edinburgh) · Code under the MIT licence; PhysioNet data under CC BY 4.0.
