"""Download, audit, clean and split the original UCI dataset.

Cleaning is purely rule-based and row-wise (no statistic is computed on the
whole dataset), so it cannot leak information from the test set. Everything
that is *fitted* (one-hot categories, rare-category grouping, scaling) lives
inside the model Pipeline and is fitted on the training split only.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

MISSING_STRINGS = ["?", "", "Unknown/Invalid"]


# ======================================================================= download
def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksum(path=None) -> None:
    """Raise if the file is not byte-identical to the UCI original."""
    path = path or C.DATA_FILE
    digest = _sha256(path)
    if digest != C.DATA_SHA256:
        raise RuntimeError(
            f"Checksum mismatch for {path} (sha256 {digest}); this is not the UCI "
            f"original. Delete it and re-run, or download it manually from {C.UCI_PAGE}.")


def download(force: bool = False) -> None:
    """Fetch diabetic_data.csv into data/raw/: UCI first, then the byte-identical
    mirror. The SHA-256 is checked every time, also when the file already exists."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if C.DATA_FILE.exists() and not force:
        verify_checksum()
        return
    try:
        print(f"Downloading {C.UCI_ZIP_URL}")
        with urllib.request.urlopen(C.UCI_ZIP_URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = next(n for n in z.namelist() if n.endswith("diabetic_data.csv"))
        C.DATA_FILE.write_bytes(z.read(name))
    except Exception as e:  # network blocked, site down, ...
        print(f"UCI unreachable ({e.__class__.__name__}); using mirror {C.MIRROR_URL}")
        urllib.request.urlretrieve(C.MIRROR_URL, C.DATA_FILE)
    try:
        verify_checksum()
    except RuntimeError:
        C.DATA_FILE.unlink()
        raise


def load_raw() -> pd.DataFrame:
    """The file exactly as published. keep_default_na=False so that '?' and the
    medically meaningful string 'None' are kept as written and audited explicitly."""
    download()
    df = pd.read_csv(C.DATA_FILE, keep_default_na=False, na_values=[], low_memory=False)
    assert df.shape == C.EXPECTED_SHAPE, df.shape
    return df


# ======================================================================= audit
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count every form of missingness per column, not only NaN.

    * total_missing / pct_missing: missing values still in raw form
      ('?', NaN, empty, 'Unknown/Invalid', administrative missing codes).
    * recoded_as_category: values that are 'Unknown' or 'Missing'. In the
      cleaned data these are missing values recoded as a category; they are
      NOT imputed and still carry no real information.
    * test_not_done: 'None' in max_glu_serum / A1Cresult, a clinical category
      ("test not performed"), not a missing value.
    """
    rows = []
    for col in df.columns:
        s = df[col]
        as_str = s.astype(str)
        r = {"column": col,
             "nan": int(s.isna().sum()),
             "question_mark": int((as_str == "?").sum()),
             "empty_string": int((as_str.str.strip() == "").sum()),
             "unknown_invalid": int((as_str == "Unknown/Invalid").sum()),
             "missing_code": int(s.isin(C.MISSING_CODES.get(col, set())).sum()),
             "test_not_done": int((as_str == "None").sum()) if col in C.TEST_NOT_DONE_COLUMNS else 0}
        # Missing values that were recoded during cleaning into an explicit
        # 'Unknown' / 'Missing' category. They are still missing information,
        # NOT imputed values. (Raw data never contains these strings.)
        r["recoded_as_category"] = int(as_str.isin(["Unknown", "Missing"]).sum())
        # Missing values still in raw form (nothing done about them yet).
        r["total_missing"] = (r["nan"] + r["question_mark"] + r["empty_string"]
                              + r["unknown_invalid"] + r["missing_code"])
        r["pct_missing"] = 100 * r["total_missing"] / len(df)
        r["pct_recoded_as_category"] = 100 * r["recoded_as_category"] / len(df)
        rows.append(r)
    return pd.DataFrame(rows).set_index("column")


def duplicate_report(df: pd.DataFrame) -> dict:
    """Duplicate encounters vs. repeat patients (repeat patients are legitimate)."""
    content = [c for c in df.columns if c not in (C.ENCOUNTER_ID, C.PATIENT_ID)]
    per_patient = df.groupby(C.PATIENT_ID).size()
    return {
        "rows": len(df),
        "duplicate_encounter_id": int(df[C.ENCOUNTER_ID].duplicated().sum()),
        "fully_identical_rows": int(df.duplicated().sum()),
        "identical_rows_ignoring_encounter_id": int(
            df.duplicated(subset=[C.PATIENT_ID] + content).sum()),
        "patients": int(df[C.PATIENT_ID].nunique()),
        "patients_with_>1_encounter": int((per_patient > 1).sum()),
        "encounters_of_repeat_patients": int(per_patient[per_patient > 1].sum()),
        "max_encounters_per_patient": int(per_patient.max()),
    }


# ======================================================================= cleaning
def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """readmit_30_days = 1 if readmitted == '<30'; 0 for '>30' and 'NO'."""
    allowed = {"<30", ">30", "NO"}
    bad = set(df[C.SOURCE_LABEL].unique()) - allowed
    if bad:
        raise ValueError(f"unexpected values in {C.SOURCE_LABEL}: {bad}")
    df = df.copy()
    df[C.TARGET] = (df[C.SOURCE_LABEL] == C.POSITIVE_LABEL).astype(int)
    return df


def icd9_group(code) -> str:
    """Map an ICD-9 code to the 9 disease families used by Strack et al. (2014)."""
    code = str(code)
    if code in MISSING_STRINGS:
        return "Missing"
    if code[0] in "VE":                      # supplementary / external-cause codes
        return "Other"
    v = float(code)
    if 250 <= v < 251:
        return "Diabetes"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def clean(raw: pd.DataFrame, return_log: bool = False):
    """Apply the documented cleaning steps. Every removed row is logged.

    Steps
    1. Target: readmit_30_days from `readmitted`.
    2. Duplicate encounter_id: removed (none exist; repeat encounters of the
       same patient are NOT duplicates and are kept).
    3. Gender 'Unknown/Invalid' (3 encounters): removed. Gender is an audited
       attribute and 3 rows cannot form a group; imputing a gender would invent data.
    4. Discharged as expired or to hospice: removed (no readmission possible
       or not a goal of care).
    5. Race '?' -> 'Unknown' (kept as its own category, flagged as missing
       information, never treated as an ethnic group).
    6. Administrative 'missing' codes in the 3 *_id columns -> 'Unknown'.
    7. medical_specialty '?' -> 'Missing'; diag_1..3 '?' -> 'Missing' and
       mapped to disease families.
    8. 'None' in max_glu_serum / A1Cresult kept as the category 'None'
       (= test not performed).
    9. Drop weight, payer_code (mostly missing), 2 constant medication columns
       and the raw diag_1..3 codes (replaced by diag_*_group).
    10. age_group (3 bands) derived from age for the fairness audit.
    """
    log = []

    def step(name, before, after, reason):
        log.append({"step": name, "rows_before": before, "rows_after": after,
                    "rows_removed": before - after, "reason": reason})

    df = add_target(raw)
    step("define target", len(df), len(df), "readmitted '<30' -> 1, '>30'/'NO' -> 0")

    n = len(df)
    df = df.drop_duplicates(subset=C.ENCOUNTER_ID)
    step("duplicate encounter_id", n, len(df), "same encounter recorded twice")

    n = len(df)
    df = df[df["gender"].isin(C.GROUP_ORDER["gender"])]
    step("gender Unknown/Invalid", n, len(df),
         "invalid value of an audited attribute; too few rows to form a group")

    n = len(df)
    df = df[~df["discharge_disposition_id"].isin(C.EXCLUDED_DISCHARGE)]
    step("expired / hospice discharge", n, len(df),
         "death makes readmission impossible; hospice is not a readmission-prevention target")

    df = df.copy()
    df["race"] = df["race"].replace("?", C.UNKNOWN_RACE)
    for col, codes in C.MISSING_CODES.items():
        df[col] = np.where(df[col].isin(codes), "Unknown", df[col].astype(str))
    df["medical_specialty"] = df["medical_specialty"].replace("?", "Missing")
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    df["age_group"] = df["age"].map(C.AGE_GROUPS)
    # Raw ICD-9 codes (700+ distinct values) are replaced by their disease family.
    df = df.drop(columns=list(C.DROPPED_COLUMNS) + ["diag_1", "diag_2", "diag_3"])
    step("recode missing values", len(df), len(df),
         "'?' and missing codes -> 'Unknown'/'Missing' categories; no rows removed")

    for col in C.CATEGORICAL:
        df[col] = df[col].astype(str)
    df = df.reset_index(drop=True)
    return (df, pd.DataFrame(log)) if return_log else df


def load() -> pd.DataFrame:
    """Load + clean + engineered features. The entry point other modules should use."""
    return add_engineered_features(clean(load_raw()))


# ======================================================================= features
def engineered_from_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The engineered features that are a function of ONE row's own inputs
    (everything except `prior_encounters_in_data`). Used for the dataset and,
    unchanged, by the app for a single patient."""
    out = pd.DataFrame(index=df.index)
    out["total_prior_visits"] = (df["number_outpatient"] + df["number_emergency"]
                                 + df["number_inpatient"])
    meds = df[C.MEDICATIONS].astype(str)
    out["n_meds_active"] = (meds != "No").sum(axis=1)
    out["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    days = df["time_in_hospital"].clip(lower=1)
    out["labs_per_day"] = df["num_lab_procedures"] / days
    out["meds_per_day"] = df["num_medications"] / days
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add config.ENGINEERED. No target and no statistic over other patients:
    `prior_encounters_in_data` counts the patient's OWN earlier encounters in
    the file (ordered by encounter_id). The split is by patient, so this count
    never crosses splits. Idempotent."""
    df = df.copy()
    for c, v in engineered_from_inputs(df).items():
        df[c] = v
    order = df.sort_values(C.ENCOUNTER_ID).groupby(C.PATIENT_ID).cumcount()
    df["prior_encounters_in_data"] = order.reindex(df.index)
    return df


def feature_columns(include_protected: bool = True, engineered: bool = False) -> list[str]:
    """Model inputs. With include_protected=False, race/gender/age are removed
    from the inputs (they stay in the DataFrame for the fairness audit).
    engineered=True appends config.ENGINEERED."""
    cols = C.NUMERIC + C.CATEGORICAL
    if not include_protected:
        cols = [c for c in cols if c not in C.PROTECTED_FEATURES]
    if engineered:
        cols = cols + C.ENGINEERED
    assert not set(cols) & set(C.NON_FEATURES)
    return cols


# ======================================================================= split
def _strata(df: pd.DataFrame) -> pd.Series:
    """Stratify on target x race so small race groups appear in every split."""
    return df[C.TARGET].astype(str) + "_" + df["race"].astype(str)


def _one_grouped_fold(df: pd.DataFrame, n_splits: int):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=C.SEED)
    rest_idx, hold_idx = next(sgkf.split(df, _strata(df), groups=df[C.PATIENT_ID]))
    return df.iloc[rest_idx], df.iloc[hold_idx]


def split(df: pd.DataFrame):
    """Patient-grouped, stratified split: ~64% train / 16% validation / 20% test.

    All encounters of a patient land in exactly one split.
    """
    rest, test = _one_grouped_fold(df, C.N_FOLDS_TEST)
    train, val = _one_grouped_fold(rest, C.N_FOLDS_VAL)
    assert_no_patient_overlap(train, val, test)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def assert_no_patient_overlap(*splits: pd.DataFrame) -> None:
    ids = [set(s[C.PATIENT_ID]) for s in splits]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            shared = ids[i] & ids[j]
            if shared:
                raise AssertionError(f"{len(shared)} patients in splits {i} and {j}")


def split_profile(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Size, base rate and protected-group shares for each split."""
    total = sum(len(s) for s in splits.values())
    rows = {}
    for name, s in splits.items():
        r = {"encounters": len(s), "share_of_data": len(s) / total,
             "patients": s[C.PATIENT_ID].nunique(), "positives": int(s[C.TARGET].sum()),
             "base_rate": s[C.TARGET].mean()}
        for attr in C.PROTECTED:
            for g, v in s[attr].value_counts(normalize=True).items():
                r[f"{attr}={g}"] = v
        rows[name] = r
    return pd.DataFrame(rows)
