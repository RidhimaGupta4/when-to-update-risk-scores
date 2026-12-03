"""Part B: real-data check on the PhysioNet/CinC Challenge 2019 sepsis data (CC BY 4.0).

Design (pre-specified in PROTOCOL.md section 8)
    * Development hospital: training set A.  External hospital: training set B (locked).
    * Landmarks at ICU hours 6, 12, 24, 48.  At risk = no SepsisLabel = 1 up to the
      landmark hour AND still in the ICU after it.
    * Outcome = first SepsisLabel = 1 within the next 12 hours.  The label is set 6 h
      before t_sepsis, so this targets clinical sepsis onset ~6-18 h ahead.  Stays that
      end without a label are non-events (competing-event / cumulative-incidence estimand).
    * The SepsisLabel column is NEVER a feature.  ICULOS is used only to define the
      landmark (it equals the landmark hour for every row of a landmark set).

Feature sets
    bio    : Age, Gender, HospAdmTime + last observed value (hours <= s) of every vital
             and lab + 6-hour change of 5 vitals.  Missing values median-imputed with
             DEVELOPMENT-SET medians and NO missingness indicators, so "bio" carries no
             information about how often a patient was tested.
    full   : bio + measurement-process features: lab-missingness indicators, number of
             lab results in the last 6 h and 24 h, hours since the last lab result.
    static : bio features frozen at ICU hour 6 ("admission score"), used at every landmark.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
        "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
DEMO = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
ALL_COLUMNS = VITALS + LABS + DEMO + ["SepsisLabel"]
SLOPE_VITALS = ["HR", "MAP", "Resp", "Temp", "O2Sat"]
DEMO_USED = ["Age", "Gender", "HospAdmTime"]   # Unit1/Unit2 excluded: hospital-specific coding

LANDMARKS = [6, 12, 24, 48]
WINDOW = 12
STATIC_HOUR = 6


def load_set(folder: str | Path, tag: str) -> pd.DataFrame:
    """Read every .psv file of one training set.  One row per patient-hour."""
    folder = Path(folder)
    files = sorted(folder.glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files in {folder}")
    frames = []
    for f in files:
        d = pd.read_csv(f, sep="|")
        missing = set(ALL_COLUMNS) - set(d.columns)
        if missing:
            raise ValueError(f"{f.name}: missing columns {sorted(missing)}")
        d.insert(0, "pid", f"{tag}_{f.stem}")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["pid", "ICULOS"]).reset_index(drop=True)


def _last_obs(h: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Last observed (non-NaN) value per patient over the rows in h."""
    return h.groupby("pid")[cols].last()       # GroupBy.last skips NaN -> last observed value


def landmark_set(df: pd.DataFrame, s: int, w: int = WINDOW) -> pd.DataFrame:
    """Landmark data set at ICU hour s.  Only rows with ICULOS <= s feed the features."""
    first_label = df[df["SepsisLabel"] == 1].groupby("pid")["ICULOS"].min()
    last_hour = df.groupby("pid")["ICULOS"].max()
    first_hour = df.groupby("pid")["ICULOS"].min()
    pids = last_hour.index
    onset = first_label.reindex(pids)            # NaN = never labelled
    # at risk: observed at or before s (some records start after ICU hour 1, and a patient
    # with no data yet cannot receive a prediction), still in the ICU after s, no label yet
    at_risk = (first_hour <= s) & (last_hour > s) & ~(onset <= s)
    pids = pids[at_risk.to_numpy()]

    hist = df[df["pid"].isin(pids) & (df["ICULOS"] <= s)]          # LEAKAGE GUARD
    out = pd.DataFrame(index=pd.Index(pids, name="pid"))
    out[DEMO_USED] = hist.groupby("pid")[DEMO_USED].first().reindex(pids)
    lo = _last_obs(hist, VITALS + LABS).reindex(pids)          # aligned by patient id
    out[[f"last_{c}" for c in VITALS + LABS]] = lo.to_numpy()
    past = hist[hist["ICULOS"] <= s - 6]
    lo_past = _last_obs(past, SLOPE_VITALS).reindex(pids)
    for c in SLOPE_VITALS:
        out[f"chg6_{c}"] = out[f"last_{c}"] - lo_past[c]

    # measurement-process features ("full" only)
    lab_any = hist[LABS].notna().any(axis=1)
    lab_count = hist[LABS].notna().sum(axis=1)
    h6 = hist["ICULOS"] > s - 6
    h24 = hist["ICULOS"] > s - 24
    out["n_labs_6h"] = lab_count[h6].groupby(hist.loc[h6, "pid"]).sum().reindex(pids, fill_value=0)
    out["n_labs_24h"] = lab_count[h24].groupby(hist.loc[h24, "pid"]).sum().reindex(pids, fill_value=0)
    last_lab_hour = hist.loc[lab_any, ["pid", "ICULOS"]].groupby("pid")["ICULOS"].max().reindex(pids)
    out["hours_since_lab"] = (s - last_lab_hour).fillna(s + 24.0)   # never tested -> beyond the stay so far
    for c in LABS:
        out[f"miss_{c}"] = out[f"last_{c}"].isna().astype(int)

    onset_r = onset.reindex(pids)
    out["y"] = ((onset_r > s) & (onset_r <= s + w)).astype(int).to_numpy()
    out["landmark"] = s
    return out.reset_index()


BIO_COLS = DEMO_USED + [f"last_{c}" for c in VITALS + LABS] + [f"chg6_{c}" for c in SLOPE_VITALS]
PROCESS_COLS = ["n_labs_6h", "n_labs_24h", "hours_since_lab"] + [f"miss_{c}" for c in LABS]
FULL_COLS = BIO_COLS + PROCESS_COLS


def static_features(df: pd.DataFrame, lm: pd.DataFrame) -> pd.DataFrame:
    """bio features frozen at ICU hour 6, attached to the landmark rows."""
    frozen = landmark_set(df[df["pid"].isin(lm["pid"])], STATIC_HOUR, WINDOW)
    # patients at risk at s > 6 were also at risk at hour 6 (no label yet, still in ICU)
    frozen = frozen.set_index("pid").reindex(lm["pid"])[BIO_COLS]
    return frozen.reset_index(drop=True)


class Preprocessor:
    """Median imputation + standardisation, fitted on DEVELOPMENT data only."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.med = X.median(numeric_only=True).fillna(0.0)
        Xi = X.fillna(self.med)
        self.mu = Xi.mean()
        self.sd = Xi.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xi = X[self.cols].fillna(self.med)
        return ((Xi - self.mu) / self.sd).to_numpy(float)
