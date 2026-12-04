---
title: "When is an updating risk score worth it?"
subtitle: "A pre-registered simulation study of dynamic clinical prediction with irregular, informative measurements"
author: "Ridhima Gupta"
date: "December 2026"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
---

## Summary

Risk models built on routine health records must cope with measurements that arrive at irregular times, and more often when patients are sicker (*informative presence*). This pre-registered simulation study compared seven approaches to predicting an event in the next two years, at landmarks of 1, 2 and 3 years. The approaches ranged from a static Cox model to a Bayesian joint model, and the study covered 8 scenarios with 100 repetitions each. Every model was tested both in its training "hospital" and in a "new hospital" with the opposite measurement policy. Updating the score improved discrimination by 0.036–0.046 AUC and net benefit by 8–11 per 1,000 patients. A simple landmark Cox model beat gradient boosting in every scenario. Features describing *how often* a patient was measured added at most 0.004 AUC at the training hospital, but at a hospital with a different policy they cut the calibration slope to 0.40–0.82. Boosting under-estimated risk in an under-measured minority group, whatever the sample size. On real ICU data from two hospitals, updating again helped late in the stay, the measurement-frequency warning was only partly borne out, and boosting, not the simple model, discriminated best. A Bayesian joint model added little (AUC −0.005 to +0.012, no net-benefit gain), lost calibration when misspecified, and failed the pre-registered convergence rule in 18 of 100 fits.

## 1. Question

Clinical prediction models increasingly use routinely collected records, where *when* a test happens reflects the patient's state and the clinician's concern (Sisk et al., 2021). Two practical questions follow.

1. Is it worth updating a risk score as measurements arrive, and with which method?
2. Is it safe to let a model use measurement frequency? Such features can raise apparent accuracy while encoding local practice that will not transfer: an effect the PhysioNet 2019 sepsis challenge organisers observed on their hidden hospital (Reyna et al., 2020).

A simulation, where the truth is known, can separate these effects cleanly.

## 2. Design (ADEMP)

The protocol (aims, data-generating mechanisms, estimand, methods, performance measures, seeds and the number of repetitions) was written and hash-locked before any final run (Morris et al., 2019).

* **Data.** Each patient has a hidden health state: random intercept and slope, plus Ornstein–Uhlenbeck drift in the "non-linear" scenarios. The state drives a Weibull event hazard and is measured with noise.
* **Visits.** Either regular, or informative (rate ∝ exp(state)). A 15% minority group is measured half as often.
* **Design.** 2 trajectory shapes × 2 visit processes × 2 training sizes (500, 2000).
* **Test sets.** Independent, with 5,000 patients and complete follow-up: one from the same visit process and one from the other.
* **Methods.**
  * Static Cox (baseline data only)
  * Landmark Cox with the last value and recent slope ("bio")
  * The same plus visits-in-last-year and time-since-last-visit ("full")
  * IPCW-weighted gradient boosting (bio / full), tuned by grouped inner CV
  * A Bayesian joint model (NUTS in NumPyro, cross-checked fit by fit in Stan), correctly specified only in the linear scenarios
  * An oracle that sees the true state (ceiling only)
* **Measures.** AUC, calibration slope, minority-group calibration-in-the-large and net benefit at 15%, each with Monte Carlo SE. Paired AUC differences against the static model have MCSE ≤ 0.0035 at n = 2000 (≤ 0.0068 at n = 500).

## 3. Results

![Gain in AUC over the static score (2-year landmark, internal test).](figures/fig2_gain_from_updating.png){width=70%}

**Updating helps.** The landmark Cox model gained +0.036 to +0.046 AUC over the static score at n = 2000. The gain grew with time: in the non-linear/informative scenario, the static AUC fell from 0.709 at 1 year to 0.673 at 3 years, while the landmark model's rose from 0.723 to 0.747. The observed data captured 55–66% of the oracle's gain.

**Simple beat flexible.** Boosting gained +0.025 to +0.034 at n = 2000 and almost nothing at n = 500, where its calibration slope fell to 0.69–0.73. The landmark Cox model's slope stayed at 0.91–0.99.

![Calibration slope at the training hospital (hollow) and at a hospital with the other visit policy (filled).](figures/fig3_transport.png){width=70%}

**Measurement-frequency features do not transport.** At the training hospital, visit features changed AUC by −0.005 to +0.004, which is invisible to internal validation. Moved to a hospital that measures sicker patients more often, the landmark Cox model's calibration slope fell to 0.82 (linear) and 0.68 (non-linear) at n = 2000, and to 0.51 and 0.40 at n = 500. Its AUC fell 0.03–0.07 below the same model without visit features. In the opposite direction, predictions became too timid (slope 1.22). Without visit features, slopes stayed at 0.89–1.02.

**Under-measured groups.** Boosting under-estimated the minority group's risk in all eight scenarios: calibration-in-the-large +0.13 to +0.24, O/E 1.10–1.21. This did not improve with four times more training data. Cox-type models stayed within ±0.07.

**Numerical fragility.** Visit-count features made the Cox fit fail to converge in 24 of 800 repetitions (20 of 26 failures silent). All were detected by an audit, refitted with lifelines' documented remedy, and rerun. Every other method reproduced bit for bit.

![Bayesian joint model minus landmark Cox, paired on the same repetitions.](figures/fig6_joint_model.png){width=70%}

**The joint model did not earn its complexity.** Paired with landmark Cox on 20 (n = 500) or 5 (n = 2000) repetitions, the joint model's AUC differed by −0.005 to +0.012, and net benefit by −1 to +3 per 1,000. Its calibration slope fell to 0.83 when trajectories were non-linear and visits informative, both violations of its assumptions. Under the pre-registered sampling budget, 18 of 100 fits failed the R-hat rule (8 of the 20 at n = 2000, 10 of 80 at n = 500), 8 of them severely. Excluding them changed no conclusion. Refitted in Stan on the same data, converged fits agreed within 0.001 AUC, and Stan failed on the same data set where NumPyro failed: the problem is the model, not the software.

## 4. Real-data check: PhysioNet 2019

Each of the two hospitals (20,336 and 20,000 ICU stays) served once as an untouched external test, predicting a sepsis label in the next 12 hours at ICU hours 6, 12, 24 and 48.

1. **Updating helped late in the stay.** At hour 48 the frozen admission score was the worst model in all four evaluations (external AUC 0.52 and 0.43, against 0.54–0.65 for landmark models).
2. **The measurement-frequency warning was only partly borne out.** These features raised internal AUC in hospital A by +0.06 to +0.09; at hospital B the gain reversed at hours 6–12 but held at 24–48. With 59–330 cases per landmark the result is inconclusive.
3. **Unlike in the simulation, boosting beat the landmark logistic model** in 7 of 8 external comparisons for each feature set. With about 70 sparse, non-linear features, flexibility paid.
4. **Calibration did not transport.** The sepsis-label rate was about twice as high in A as in B.

![Real data, A to B: cross-validated in A (hollow) and the single locked evaluation in B (filled).](figures/fig7_realdata_A_to_B.png){width=70%}

## 5. What this means

1. **Update the score.** Prefer a transparent landmark model unless the data are large.
2. **Treat measurement-frequency features as site-specific.** They should be justified by external validation at a site with a different testing policy, never by internal validation alone.
3. **Check calibration within groups that are measured less,** not only overall: a flexible model can be accurate on average and still systematically under-serve them.
4. **Do not over-read a simulation.** Its "simple beats flexible" result did not survive contact with rich real data.

## 6. Limitations and next step

The data-generating mechanism is deliberately simple (one biomarker, one event, two visit policies). Effect sizes are specific to it; the mechanisms are what transfers. The joint model had fewer repetitions because of compute. The real-data check has few events per landmark (59–330), so its method comparisons are imprecise. Its natural extension is to multi-year primary-care records, where informative presence is most common.

## 7. Responsible research

The simulation uses synthetic data only. The real data are public under CC BY 4.0, were not linked or re-identified, and are not redistributed. The models are a methods demonstration, **not clinical tools**. Fairness was examined through minority-group calibration (simulation) and sex subgroups (real data); ethnicity and deprivation were unavailable. Details, including AI-assistance disclosure and computing footprint (about 13 CPU-hours), are in RESPONSIBLE_RESEARCH.md.

## References

Morris TP, White IR, Crowther MJ (2019). *Statistics in Medicine* 38:2074–2102. · van Houwelingen HC (2007). *Scand J Stat* 34:70–85. · Rizopoulos D (2011). *Biometrics* 67:819–829. · Sisk R et al. (2021). *JAMIA* 28:155–166. · Reyna MA et al. (2020). *Crit Care Med* 48:210–217. · Van Calster B et al. (2016). *J Clin Epidemiol* 74:167–176. · Vickers AJ, Elkin EB (2006). *Med Decis Making* 26:565–574.
