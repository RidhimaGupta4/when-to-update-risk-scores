# When is an updating risk score worth it?

### A pre-registered simulation study of dynamic clinical prediction with irregular, informative measurements

![tests](https://img.shields.io/badge/tests-23%20passing-2ea44f) ![protocol](https://img.shields.io/badge/protocol-pre--registered%20%26%20hash--locked-257de0) ![python](https://img.shields.io/badge/python-3.11%2B-3776ab) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

In routine health data, sicker patients are measured more often, at irregular times. Risk models built on these records face three questions that a single benchmark score cannot answer:

1. Does **updating** a patient's risk as new measurements arrive beat a score computed **once**, and by how much?
2. When **how often** a patient is measured carries information about their health (*informative presence*), do models that use measurement timing look better than they really are?
3. What happens when such a model is moved to a **hospital with a different measurement policy**?

This repository answers them with a **simulation study in which the truth is known**, designed and reported to the ADEMP standard (Morris, White & Crowther, 2019). It compares seven methods, from a static Cox model to a Bayesian joint model, over 8 scenarios × 100 repetitions, testing each on a same-hospital set and a "new hospital" set. A real-data check on the PhysioNet/CinC 2019 ICU data (two US hospital systems) is fully built and tested; see [Part B](#part-b-real-data-check-physionet-2019).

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

**In one sentence:** update the risk score, prefer the simple landmark model unless data are plentiful, and **do not feed a model how often patients were tested** if it will be used anywhere the testing policy may differ.

![Results at a glance](figures/fig0_overview_heatmap.png)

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
| **Bayesian joint model** | Linear mixed model + Weibull survival linked through the current value; NUTS; posterior predictive dynamic risk with importance sampling (Rizopoulos, 2011) | The principled "hidden state" approach. **Correctly specified only in the linear scenarios.** It is misspecified when trajectories are non-linear or visits are informative, so the study is not rigged in its favour. |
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
| **Data** | PhysioNet/Computing in Cardiology Challenge 2019, CC BY 4.0. Training set A has 20,336 ICU stays and set B 20,000, from two different US hospital systems. Hourly vitals, labs and demographics. |
| **Design** | Develop on A (with patient-grouped, nested CV). Evaluate **once** on B: the script writes a flag file and refuses a second evaluation. Reverse direction (B → A) as a secondary analysis. |
| **Landmarks / outcome** | ICU hours 6, 12, 24 and 48. Outcome: first `SepsisLabel = 1` in the next 12 hours. The label is set 6 h before the clinical sepsis time, so this targets onset about 6–18 h ahead. Leaving the ICU without a label is a non-event (cumulative-incidence estimand). |
| **Methods** | Admission score (hour 6), landmark logistic bio/full, boosting bio/full. "bio" uses **no** missingness indicators, so it carries no testing-frequency information. "full" adds lab counts, hours since the last lab and missingness indicators. |
| **Status** | ⚠️ **Not yet run on the real data.** PhysioNet was unreachable from the build environment. The pipeline is complete and passes end-to-end tests on synthetic files in the exact PhysioNet format, including the leakage and lock tests in `tests/test_realdata.py`. **No real-data result is claimed anywhere in this repository.** |

Run it (about 42 MB download):

```bash
# download training_setA/ and training_setB/ from https://physionet.org/content/challenge-2019/1.0.0/ into data/
make realdata-dev     # development hospital only; set B is never read
make realdata-final   # the single locked external evaluation (A -> B, then B -> A) + figure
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

## Reproduce

```bash
git clone https://github.com/RidhimaGupta4/when-to-update-risk-scores.git && cd when-to-update-risk-scores
python -m pip install -r requirements.txt     # Python 3.11+
make test        # 23 tests: leakage, correctness, Part B pipeline
make final       # pre-registered final runs (≈ 1 h core + ≈ 1.5 h joint model on 2 CPU cores)
make analyse     # tables with Monte Carlo SEs   -> results/tables/
make figures     # figures (PNG + SVG)           -> figures/
```

Package versions are pinned in `requirements.txt`. The final simulation outputs (one CSV per repetition) are included, so `make analyse figures` reproduces every number and figure without rerunning the simulation.

## Repository layout

```
├── PROTOCOL.md                 pre-registered ADEMP protocol (hash-locked)
├── protocol.lock               SHA-256 of the protocol files
├── DEVIATIONS.md               everything that went wrong, and what was done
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
└── figures/                    all figures, PNG (300 dpi) and SVG
```

## Limitations

- **A simulation answers "under these conditions".** The data-generating mechanism is deliberately simple: one biomarker, one event type, two visit policies. Effect sizes are specific to it. The direction of each finding, and the mechanism behind it, is the transferable part.
- **The joint model ran on fewer repetitions** (20 per n = 500 scenario, 5 per n = 2000) because of compute (NUTS on 2 CPU cores). Its Monte Carlo SEs are larger and always shown.
- **Planned in Stan, run in NumPyro.** CmdStan could not be installed in the build environment. The NumPyro model has the same likelihood, priors, quadrature and sampler.
- **Boosting used a small, fixed tuning grid** (depth 2–3, 100 or 250 trees). A larger search might narrow its gap with landmark Cox at n = 2000. It is unlikely to fix the minority under-estimation, which did not shrink with 4× more data.
- **Part B has not been run on the real data yet** (see above). ICU hourly data also differ from the years-long primary-care records where informative presence is most studied.

## References

- Morris TP, White IR, Crowther MJ. Using simulation studies to evaluate statistical methods. *Statistics in Medicine* 2019; 38(11): 2074–2102.
- van Houwelingen HC. Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics* 2007; 34(1): 70–85.
- Rizopoulos D. Dynamic predictions and prospective accuracy in joint models for longitudinal and time-to-event data. *Biometrics* 2011; 67(3): 819–829.
- Sisk R, Lin L, Sperrin M, et al. Informative presence and observation in routine health data: a review of methodology for clinical risk prediction. *JAMIA* 2021; 28(1): 155–166.
- Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine* 2020; 48(2): 210–217.
- Van Calster B, Nieboer D, Vergouwe Y, et al. A calibration hierarchy for risk models was defined: from utopia to empirical data. *Journal of Clinical Epidemiology* 2016; 74: 167–176.
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making* 2006; 26(6): 565–574.

---

**Author:** Ridhima Gupta · MSc Statistics with Data Science (Edinburgh) · Code under the MIT licence; PhysioNet data under CC BY 4.0.
