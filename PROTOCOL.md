# Pre-registered protocol

**Study:** When is an updating risk score worth it? A simulation study of dynamic clinical prediction with irregular, informative measurements
**Version:** 1.0, locked 3 December 2026, before any final-seed run.
**Machine-readable settings:** `config/protocol.yaml`. The SHA-256 of both files is stored in `protocol.lock`, and the final run refuses to start if either file changes.

The study follows the ADEMP structure for simulation studies (Morris, White & Crowther, *Statistics in Medicine*, 2019).

---

## 1. Aims

| | Question |
|---|---|
| **A1** | When does a risk score that **updates** with new measurements beat one computed **once at baseline**? |
| **A2** | When sicker patients are measured more often (*informative presence*), do models that use the **timing** of measurements look better than they really are? |
| **A3** | Which models **break when moved to a "new hospital"** with a different measurement policy? |
| **A4** | Are predictions **calibrated for a minority group** that is measured less often, and does that depend on training sample size? |
| **A5** | Does a **Bayesian joint model** (the "hidden health state" approach) earn its extra complexity, including when it is misspecified? |

## 2. Data-generating mechanisms

Each patient has a hidden health state

    eta_i(t) = 0.4 X_i + u0_i + (0.15 + u1_i) t + z_i(t),   u0 ~ N(0, 0.8^2), u1 ~ N(0, 0.25^2)

where `z_i(t)` is a stationary Ornstein-Uhlenbeck process (rate 1, SD `sd_ou`). The event hazard is Weibull:

    h_i(t) = 0.03 * 1.2 * t^0.2 * exp(0.3 X_i + 0.3 G_i + 0.8 eta_i(t))

and the biomarker is measured with noise: `Y_ij = eta_i(t_ij) + e_ij`, with `e ~ N(0, 0.5^2)`.
`X ~ N(0,1)` and `G ~ Bernoulli(0.15)` (minority group).

**Visit process.** Everyone is measured at t = 0.
* *Regular:* every 0.5 years with ±0.05 jitter. The minority group is measured every 1.0 years.
* *Informative:* a Poisson process with intensity `2 * exp(eta_i(t) - 0.5)`, halved for the minority group.

**Censoring.** Training data have random dropout (rate 0.05 per year) and administrative censoring at 8 years. Test data are followed up completely to 8 years, beyond the last prediction horizon of 5 years, so every test outcome is observed.

**Factorial design (2 × 2 × 2 = 8 scenarios):**

| Factor | Levels |
|---|---|
| Trajectory | linear (`sd_ou = 0`), non-linear (`sd_ou = 0.6`) |
| Visit process | regular, informative |
| Training size | 500, 2000 patients |

Development runs found about 13–20% risk in each 2-year window, and 5–8 visits per patient in the first 3 years.

**Transport ("new hospital").** For every repetition, a second test set is simulated from the same DGM but with the **other** visit regime: regular becomes informative, and informative becomes regular.

## 3. Estimand

At landmark times **s ∈ {1, 2, 3} years**, for patients event-free at s, the target is

    pi_i(s) = P( T_i <= s + 2 | T_i > s, information available at s )

that is, the risk of the event in the next **2 years**.

## 4. Methods

All methods are fitted on **training data only**. Each produces a risk for every test patient at each landmark.

| Code | Method | Uses |
|---|---|---|
| `static_cox` | Cox model fitted once at baseline | X, G, baseline biomarker; risk = 1 − S(s+2)/S(s) |
| `lm_cox_bio` | Landmark Cox, one model per landmark | X, G, last value, OLS slope over the last ≤4 values (extended back until they span ≥ 3 months; 0 if impossible) |
| `lm_cox_full` | Landmark Cox | `bio` features + visits in the last year + time since last visit |
| `gbm_bio` | Gradient boosting (histogram GBM), IPCW-weighted binary window outcome | `bio` features |
| `gbm_full` | As above | `full` features |
| `joint_bayes` | Bayesian joint model (NUTS) with linear random intercept and slope, Weibull baseline, current-value association; posterior predictive dynamic risk | all biomarker values ≤ s |
| `oracle` | Landmark Cox using the **true** hidden state at s | X, G, eta(s). A ceiling, not a competitor |

**Fixed settings**
* Cox ridge penalty 1e-4, for numerical stability only.
* GBM: learning rate 0.05, minimum leaf size 20; depth {2, 3} × iterations {100, 250}, chosen by **3-fold grouped CV within the training data**, using IPCW-weighted log-loss. Both iteration counts are scored from one 250-iteration fit (staged predictions). This is exactly equivalent to separate fits, and `tests/test_correctness.py` checks it.
* IPCW: Kaplan–Meier estimate of the censoring distribution, from training data only.
* Joint model: 2 chains, 400 warmup and 400 sampling iterations, target acceptance 0.9, 15-point Gauss–Legendre quadrature. Prediction uses 50 posterior draws × 40 importance samples per patient.
* Priors: Normal(0,2) on longitudinal intercept and X effect; Normal(0,1) on slope, association and covariate log-hazard ratios; Half-Normal(1) on SDs; LKJ(2) on the random-effects correlation; Normal(−3,2) on log λ; LogNormal(0,0.5) on κ.

**Change made during development (before locking).** The first version computed the slope from the last ≤4 values regardless of their time span. Development runs (development seeds only) produced slopes of up to −1,622 per year when two informative visits fell almost together, and the Cox fit failed. Fix: the values used must span at least 3 months. No final-seed result existed when this change was made.

**Why the joint model is not favoured by design.** It is correctly specified only in the linear scenarios. It is misspecified in the non-linear scenarios (no OU drift term) and under informative visits (the visit process is ignored).

## 5. Performance measures

Computed on independent test sets of 5,000 patients (internal and transport), per landmark.

**Primary**
1. **AUC.** Discrimination of the 2-year window outcome.
2. **Calibration slope.** Logistic regression of the outcome on logit(risk); ideal 1.
3. **Minority-group calibration-in-the-large.** Intercept with logit(risk) as offset in G = 1; ideal 0.
4. **Net benefit at a 15% risk threshold.**

**Secondary.** Brier score, scaled Brier score, overall calibration intercept, observed/expected ratio, net benefit at 10% and 20%, minority-group AUC and calibration slope.

**Reporting**
* Mean over repetitions, with Monte Carlo standard error (SD / √R).
* Differences against `static_cox` are computed **within repetition** (paired), with paired MCSE.
* Results are shown for every scenario, landmark and test set. Nothing is dropped.

## 6. Leakage and overfitting rules

Each rule is enforced in code, and automated tests cover rules 1, 2, 3, 6 and 7.

1. A prediction at landmark s uses **only measurements at t ≤ s** (`tests/test_leakage.py::test_features_ignore_measurements_after_landmark`, `::test_joint_prediction_ignores_future_measurements`).
2. Landmark sets contain **only patients event-free and uncensored at s**.
3. The outcome comes only from the window (s, s+2]. Outcome columns never appear in feature lists.
4. **Training, internal-test and transport-test data are independent simulations** with separate seed streams (`SeedSequence.spawn`).
5. Every tuning step (GBM grid, IPCW censoring model, joint-model posterior) uses **training data only**. Test sets are touched once, for scoring.
6. IPCW drops rows whose window outcome is unknown, with weights ≥ 1.
7. Test data have complete follow-up, so evaluation needs no censoring model.
8. **Development and final runs use different root seeds** (11111 vs 20261203). Final runs start only after this protocol is locked.
9. The number of repetitions is fixed here and cannot be changed on the command line in final mode.

## 7. Repetitions and Monte Carlo error

* **Core methods:** 100 repetitions per scenario (800 in total).
* **Joint model:** the first 20 repetitions of each n = 500 scenario and the first 5 of each n = 2000 scenario, using the same seeds as the core runs, so comparisons are paired. This is a compute limit: NUTS on 2 CPU cores takes about 15 s per fit at n = 500 and about 2 min at n = 2000. Its MCSEs are therefore larger and are always shown.
* **Convergence:** joint-model fits with max R-hat > 1.05 on the population parameters are flagged. The primary analysis keeps them; a sensitivity analysis excludes them.

## 8. Real-data check (Part B), pre-specified

* **Data:** PhysioNet/Computing in Cardiology Challenge 2019 (CC BY 4.0). Training set A has 20,336 ICU stays and set B 20,000, from two different US hospital systems.
* **Design:** fit on set A, with tuning by patient-grouped CV inside A. Evaluate once on set B, which stays locked. The reverse direction (B → A) is a secondary analysis.
* **Landmarks:** ICU hours 6, 12, 24 and 48. Patients are at risk if no `SepsisLabel = 1` has occurred by the landmark and they are still in the ICU.
* **Outcome:** first `SepsisLabel = 1` in the next 12 hours. The label is set 6 hours before the clinical sepsis time, so this targets sepsis onset roughly 6–18 hours ahead. Stays that end without a label count as non-events. This is a competing-event (cumulative incidence) estimand, stated as such.
* **Methods:**
  * Admission-only logistic model (information frozen at hour 6)
  * Landmark logistic (bio)
  * Landmark logistic (full)
  * Landmark GBM (bio)
  * Landmark GBM (full)

  "full" adds measurement-frequency features: number of lab tests in the last 6 and 24 hours, and hours since the last lab test.
* **Measures:** as in section 5, with patient-level bootstrap 95% CIs (1,000 resamples) on set B.
* **Not applied in Part B:** the joint model. A 26-lab multivariate joint model is out of scope, and this is stated in the report.
