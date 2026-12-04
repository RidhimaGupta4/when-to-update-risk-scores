# Reporting checklist (self-assessed)

Two reporting standards apply. Simulation studies follow **ADEMP** (Morris, White & Crowther, 2019). Studies that develop or validate prediction models follow **TRIPOD+AI** (Collins et al., *BMJ* 2024), which applies here to the real-data part (Part B).

This is the author's own self-assessment, not an official completed checklist. ✅ = addressed · ◐ = partly addressed · ✗ = not addressed · n/a = not applicable. Every "where" points to a file in this repository.

## A. Simulation study (ADEMP)

| Item | Status | Where |
|---|---|---|
| Aims stated before running | ✅ | `PROTOCOL.md` §1 |
| Data-generating mechanisms fully specified, with parameter values | ✅ | `PROTOCOL.md` §2, `src/dynpred/dgm.py` |
| Rationale for the scenarios, including ones designed so the favoured method can lose | ✅ | `PROTOCOL.md` §4 (joint model misspecified in 6 of 8 scenarios) |
| Estimand defined | ✅ | `PROTOCOL.md` §3 |
| Methods fully specified, including tuning | ✅ | `PROTOCOL.md` §4, `src/dynpred/methods.py`, `joint.py` |
| Performance measures pre-specified, primary vs secondary | ✅ | `PROTOCOL.md` §5 |
| Number of repetitions justified; Monte Carlo SE reported for every estimate | ✅ | `PROTOCOL.md` §7, `results/tables/` |
| Handling of failed fits pre-specified | ◐ | Joint-model rule pre-specified (R-hat). The Cox failure handling was added during the run, documented and audited (`DEVIATIONS.md`). |
| Random-number generation and seeds reported | ✅ | `config/protocol.yaml`, `scripts/run_simulation.py` |
| Code and raw per-repetition results shared | ✅ | `src/`, `results/sim/final/` |
| Results for all scenarios shown, not a selection | ✅ | `results/tables/sim_summary.csv`, Fig. 0, dashboard |

## B. Real-data prediction models (TRIPOD+AI, condensed)

| Domain | Item | Status | Where / note |
|---|---|---|---|
| **Title / abstract** | Identifies development and external validation of prediction models | ✅ | `REPORT.md` |
| **Background / objectives** | Context, rationale and objectives | ✅ | README "Why it matters"; `REPORT.md` §1 |
| **Data** | Source, dates, setting | ◐ | PhysioNet 2019, two US hospital systems. Hospital names and collection years are not stated by the dataset. |
| | Eligibility (who is at risk at each landmark) | ✅ | `PROTOCOL.md` §8; `DEVIATIONS.md` (at-risk rule) |
| | Data preparation, including outliers | ◐ | `src/dynpred/realdata.py`. No outlier removal (values as released). |
| **Outcome** | Definition, timing, label shift explained | ✅ | `PROTOCOL.md` §8 |
| **Predictors** | Definition and timing (only data at or before the landmark) | ✅ | `realdata.py`; `tests/test_realdata.py::test_landmark_ignores_future_rows` |
| **Sample size** | Justification | ◐ | Fixed by the available data. Events per landmark reported (59–330), and the resulting imprecision stated. |
| **Missing data** | How handled | ✅ | Median imputation fitted on the development hospital; missingness indicators only in "full" models, by design |
| **Analysis** | Model types, tuning, internal validation | ✅ | Grouped nested CV; `scripts/run_realdata.py` |
| | Class imbalance | ✅ | No resampling or re-weighting, so predicted risks stay interpretable as probabilities |
| | Fairness | ◐ | Sex subgroups reported. Ethnicity and deprivation not available. `RESPONSIBLE_RESEARCH.md` §4 |
| | Model output and performance measures (discrimination, calibration, clinical utility) | ✅ | AUC, calibration slope and intercept, O/E, net benefit, with bootstrap CIs |
| | Training vs evaluation data independence | ✅ | Different hospitals; flag file prevents re-evaluation |
| **Open science** | Funding, conflicts | ✅ | `RESPONSIBLE_RESEARCH.md` §8 |
| | Protocol / registration | ◐ | Part B design pre-specified in the locked `PROTOCOL.md` §8; not registered externally |
| | Data and code availability | ✅ | Code here; data from PhysioNet (CC BY 4.0) |
| **Patient and public involvement** | | ✗ | None, which is a limitation for any clinical extension |
| **Ethics** | Approval / exemption | ✅ | Public, openly licensed data; no approval sought (`RESPONSIBLE_RESEARCH.md` §2) |
| **Results** | Participant flow and characteristics | ◐ | Cohort sizes and event rates per landmark. Full demographic table not produced. |
| | Model specification for reuse | ◐ | Code reproduces the fitted models; coefficients not tabulated |
| | Performance with uncertainty | ✅ | `results/realdata/external_*.csv` |
| **Discussion** | Interpretation, limitations, usability | ✅ | README "Limitations", "Threats to validity"; `RESPONSIBLE_RESEARCH.md` §3 |

**Main gaps, stated plainly:**
- No patient or public involvement.
- No demographic table beyond cohort counts and sex-specific performance.
- Fitted coefficients are not tabulated for reuse.
- No external registration of the protocol.

None matters for a methods study; all would matter before any clinical use.
