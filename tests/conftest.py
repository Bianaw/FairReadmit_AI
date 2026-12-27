"""Shared fixtures: a small synthetic frame with the exact raw UCI schema.

The synthetic data lets every test run in seconds without downloading the
dataset. Tests marked `real_data` use the real file and are skipped if it is
not in data/raw/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from readmission_fairness import config as C  # noqa: E402

RAW_COLUMNS = (
    "encounter_id,patient_nbr,race,gender,age,weight,admission_type_id,"
    "discharge_disposition_id,admission_source_id,time_in_hospital,payer_code,"
    "medical_specialty,num_lab_procedures,num_procedures,num_medications,"
    "number_outpatient,number_emergency,number_inpatient,diag_1,diag_2,diag_3,"
    "number_diagnoses,max_glu_serum,A1Cresult,metformin,repaglinide,nateglinide,"
    "chlorpropamide,glimepiride,acetohexamide,glipizide,glyburide,tolbutamide,"
    "pioglitazone,rosiglitazone,acarbose,miglitol,troglitazone,tolazamide,examide,"
    "citoglipton,insulin,glyburide-metformin,glipizide-metformin,"
    "glimepiride-pioglitazone,metformin-rosiglitazone,metformin-pioglitazone,"
    "change,diabetesMed,readmitted"
).split(",")


def make_raw(n=1500, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patients = rng.integers(1, n // 2, n)           # ~2 encounters per patient
    df = pd.DataFrame({
        "encounter_id": np.arange(1, n + 1) * 10,
        "patient_nbr": patients,
        "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "?"],
                           n, p=[.6, .2, .06, .05, .05, .04]),
        "gender": rng.choice(["Female", "Male"], n),
        "age": rng.choice(list(C.AGE_GROUPS), n),
        "weight": "?",
        "admission_type_id": rng.choice([1, 2, 3, 5, 6], n),
        "discharge_disposition_id": rng.choice([1, 3, 6, 11, 13, 18], n,
                                               p=[.6, .1, .1, .1, .05, .05]),
        "admission_source_id": rng.choice([1, 7, 9, 17], n),
        "time_in_hospital": rng.integers(1, 14, n),
        "payer_code": rng.choice(["?", "MC", "HM"], n),
        "medical_specialty": rng.choice(["?", "InternalMedicine", "Cardiology"], n),
        "num_lab_procedures": rng.integers(1, 100, n),
        "num_procedures": rng.integers(0, 6, n),
        "num_medications": rng.integers(1, 60, n),
        "number_outpatient": rng.integers(0, 5, n),
        "number_emergency": rng.integers(0, 5, n),
        "number_inpatient": rng.integers(0, 5, n),
        "diag_1": rng.choice(["250.83", "428", "V57", "?", "786", "996"], n),
        "diag_2": rng.choice(["250", "401", "E878", "?"], n),
        "diag_3": rng.choice(["250.01", "585", "?"], n),
        "number_diagnoses": rng.integers(1, 16, n),
        "max_glu_serum": rng.choice(["None", "Norm", ">200"], n),
        "A1Cresult": rng.choice(["None", ">8", "Norm"], n),
        "change": rng.choice(["No", "Ch"], n),
        "diabetesMed": rng.choice(["Yes", "No"], n),
        "readmitted": rng.choice(["NO", ">30", "<30"], n, p=[.5, .35, .15]),
    })
    for m in C.MEDICATIONS + ["examide", "citoglipton"]:
        df[m] = rng.choice(["No", "Steady", "Up", "Down"], n) if m not in (
            "examide", "citoglipton") else "No"
    df.loc[:2, "gender"] = "Unknown/Invalid"
    return df[RAW_COLUMNS]


@pytest.fixture(scope="session")
def raw_synth():
    return make_raw()


@pytest.fixture(scope="session")
def clean_synth(raw_synth):
    from readmission_fairness import data
    return data.add_engineered_features(data.clean(raw_synth))   # = what data.load() returns


@pytest.fixture(scope="session")
def real_clean():
    if not C.DATA_FILE.exists():
        pytest.skip("real dataset not downloaded (run scripts/01_eda.py first)")
    from readmission_fairness import data
    return data.load()
