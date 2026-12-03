"""Part B pipeline tests on SYNTHETIC files in the exact PhysioNet 2019 format.

These check that the pipeline runs and obeys its leakage rules.  They produce no
scientific result: the numbers come from fake data.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dynpred.realdata import ALL_COLUMNS, BIO_COLS, FULL_COLS, LABS, PROCESS_COLS, landmark_set, load_set

ROOT = Path(__file__).resolve().parents[1]


def fake_set(folder: Path, n: int, lab_every: int, seed: int):
    """Fake ICU stays.  `lab_every` mimics a hospital's lab-testing policy."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        L = int(rng.integers(20, 90))
        sick = rng.random() < 0.25
        onset = int(rng.integers(8, L)) if sick else None
        d = pd.DataFrame(np.nan, index=range(L), columns=ALL_COLUMNS)
        drift = np.linspace(0, 1, L) * (1.5 if sick else 0)
        d["HR"] = 80 + 10 * drift + rng.normal(0, 5, L)
        d["MAP"] = 80 - 8 * drift + rng.normal(0, 5, L)
        d["Resp"] = 18 + 3 * drift + rng.normal(0, 2, L)
        d["Temp"] = 37 + 0.6 * drift + rng.normal(0, 0.3, L)
        d["O2Sat"] = 97 - 2 * drift + rng.normal(0, 1, L)
        every = max(1, lab_every // (2 if sick else 1))
        for lab in ["WBC", "Lactate", "Creatinine", "Platelets"]:
            d.loc[::every, lab] = 5 + 3 * drift[::every] + rng.normal(0, 1, len(d.loc[::every]))
        d["Age"], d["Gender"], d["HospAdmTime"] = rng.uniform(20, 90), int(rng.integers(0, 2)), -rng.uniform(0, 50)
        d["Unit1"], d["Unit2"] = 1.0, 0.0
        d["ICULOS"] = np.arange(1, L + 1)
        d["SepsisLabel"] = 0
        if sick:
            d.loc[d["ICULOS"] >= onset, "SepsisLabel"] = 1
        d.to_csv(folder / f"p{i:06d}.psv", sep="|", index=False, na_rep="NaN")


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    base = tmp_path_factory.mktemp("physionet_fake")
    fake_set(base / "A", 600, lab_every=12, seed=1)
    fake_set(base / "B", 500, lab_every=4, seed=2)
    return base


def test_load_and_columns(sets):
    df = load_set(sets / "A", "A")
    assert set(ALL_COLUMNS) <= set(df.columns)
    assert df["pid"].nunique() == 600


def test_label_never_a_feature():
    for cols in (BIO_COLS, FULL_COLS, PROCESS_COLS):
        assert "SepsisLabel" not in cols and "y" not in cols and "ICULOS" not in cols


def test_bio_has_no_measurement_process_information():
    assert not set(PROCESS_COLS) & set(BIO_COLS)


def test_landmark_ignores_future_rows(sets):
    df = load_set(sets / "A", "A")
    s = 12
    a = landmark_set(df, s)
    df2 = df.copy()
    future = df2["ICULOS"] > s
    for c in ["HR", "MAP", "WBC", "Lactate"]:
        df2.loc[future, c] = df2.loc[future, c] + 1000      # change everything after s ...
    # ... but keep the label (outcome) unchanged
    b = landmark_set(df2, s)
    pd.testing.assert_frame_equal(a[FULL_COLS], b[FULL_COLS])


def test_at_risk_definition_and_outcome(sets):
    df = load_set(sets / "A", "A")
    s = 24
    lm = landmark_set(df, s)
    first = df[df["SepsisLabel"] == 1].groupby("pid")["ICULOS"].min()
    last = df.groupby("pid")["ICULOS"].max()
    for r in lm.sample(100, random_state=0).itertuples():
        assert last[r.pid] > s
        f = first.get(r.pid, np.nan)
        assert not (f <= s)
        assert r.y == int(f > s and f <= s + 12) if not np.isnan(f) else r.y == 0


def test_end_to_end_smoke(sets, tmp_path):
    """Runs the full pipeline (internal CV + locked external evaluation) on fake data."""
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "scripts" / "run_realdata.py"), "--dev-dir", str(sets / "A"), "--dev-tag", "A",
           "--ext-dir", str(sets / "B"), "--ext-tag", "B", "--final", "--out", str(out), "--n-boot", "20"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    ext = pd.read_csv(out / "external_A_to_B.csv")
    assert set(ext["method"]) == {"static_logistic", "lm_logistic_bio", "lm_logistic_full", "gbm_bio", "gbm_full"}
    assert ext["auc"].between(0, 1).all()
    # second external evaluation must be refused
    r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert r2.returncode != 0 and "Refused" in (r2.stdout + r2.stderr)
