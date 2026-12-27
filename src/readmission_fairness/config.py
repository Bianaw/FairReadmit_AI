"""Central configuration: paths, data source, column roles, and experiment settings.

Every script and test imports from here, so later stages (mitigation, app)
reuse the same target definition, protected attributes, split and seed.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

# ---------------------------------------------------------------- data source
# Original UCI dataset #296, "Diabetes 130-US Hospitals for years 1999-2008"
# (Strack et al., 2014). 101,766 encounters x 50 columns, 71,518 patients.
UCI_PAGE = "https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008"
DATASET_NAME = "Diabetes 130-US Hospitals for Years 1999–2008"
DATASET_CITATION = ("Strack et al. (2014), Impact of HbA1c Measurement on Hospital "
                    "Readmission Rates, BioMed Research International")
# The file has no hospital identifier; the count is the one in the dataset's title.
DATASET_HOSPITALS = 130
UCI_ZIP_URL = ("https://archive.ics.uci.edu/static/public/296/"
               "diabetes+130-us+hospitals+for+years+1999-2008.zip")
# Byte-identical copy of the UCI file, used only if the UCI site is unreachable.
# The SHA-256 check below guarantees we always analyse the same file.
MIRROR_URL = "https://raw.githubusercontent.com/lugooe/Diabetes/main/diabetic_data.csv"
DATA_FILE = RAW_DIR / "diabetic_data.csv"
DATA_SHA256 = "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"
EXPECTED_SHAPE = (101_766, 50)

# ---------------------------------------------------------------- target
SOURCE_LABEL = "readmitted"           # "<30", ">30", "NO"
TARGET = "readmit_30_days"            # 1 if readmitted == "<30", else 0
POSITIVE_LABEL = "<30"

# ---------------------------------------------------------------- identifiers
ENCOUNTER_ID = "encounter_id"
PATIENT_ID = "patient_nbr"            # used for grouping the split, never as a feature

# ---------------------------------------------------------------- protected attributes
# `race`, `gender` and `age_group` are audited. `age` (10-year band) is the
# model feature; `age_group` collapses it into 3 bands so every audited group
# has enough patients (the 0-10 band has only 161 encounters).
PROTECTED = ["race", "age_group", "gender"]
PROTECTED_FEATURES = ["race", "gender", "age"]   # removed in the "without" experiment
AGE_GROUPS = {  # decade band -> audited age group
    "[0-10)": "<30", "[10-20)": "<30", "[20-30)": "<30",
    "[30-40)": "30-60", "[40-50)": "30-60", "[50-60)": "30-60",
    "[60-70)": "60+", "[70-80)": "60+", "[80-90)": "60+", "[90-100)": "60+",
}
UNKNOWN_RACE = "Unknown"   # recorded as "?" in the raw file: missing, NOT an ethnic group
GROUP_ORDER = {
    "race": ["Caucasian", "AfricanAmerican", "Hispanic", "Other", "Asian", UNKNOWN_RACE],
    "age_group": ["<30", "30-60", "60+"],
    "gender": ["Female", "Male"],
}

# ---------------------------------------------------------------- cleaning rules
# Codes from IDs_mapping.csv (shipped with the UCI dataset).
# Discharge = expired or hospice: a 30-day readmission is either impossible
# (death) or not a goal of care (hospice). Excluded, as in Strack et al. (2014).
EXCLUDED_DISCHARGE = {11: "Expired", 13: "Hospice / home", 14: "Hospice / medical facility",
                      19: "Expired at home", 20: "Expired in a medical facility",
                      21: "Expired, place unknown"}
# Administrative codes that mean "missing" (Not Available / NULL / Not Mapped / Unknown).
MISSING_CODES = {
    "admission_type_id": {5, 6, 8},
    "discharge_disposition_id": {18, 25, 26},
    "admission_source_id": {9, 15, 17, 20, 21},
}
# Dropped columns and why (see docs/stage_AB_findings.md).
DROPPED_COLUMNS = {
    "weight": "97% missing",
    "payer_code": "40% missing; insurance type is administrative, not clinical, "
                  "and a socioeconomic proxy",
    "examide": "constant ('No' in every row)",
    "citoglipton": "constant ('No' in every row)",
}
# In these columns the string "None" means "test not performed" -> a real category.
TEST_NOT_DONE_COLUMNS = ["max_glu_serum", "A1Cresult"]

MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# ---------------------------------------------------------------- model inputs
# All are recorded during the stay or before it, so they are known at discharge.
NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
CATEGORICAL = [
    "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "diag_1_group", "diag_2_group", "diag_3_group",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
] + MEDICATIONS
# Engineered numeric inputs (stage A, added after the model search showed they
# help; see data.add_engineered_features). Row-wise, from information recorded
# during or before the stay, so they are known at discharge.
ENGINEERED = [
    "total_prior_visits",        # outpatient + emergency + inpatient visits in the prior year
    "n_meds_active",             # diabetes medications prescribed (not "No")
    "n_meds_changed",            # medications whose dose was changed (Up / Down)
    "labs_per_day", "meds_per_day",
    "prior_encounters_in_data",  # earlier encounters of the same patient in the records
]
# Never model inputs: identifiers, the label and anything derived from it.
# Display only. The group holds ages 30 to 59; its key in files and thresholds stays "30-60".
GROUP_DISPLAY = {"30-60": "30–59"}
NON_FEATURES = [ENCOUNTER_ID, PATIENT_ID, SOURCE_LABEL, TARGET, "age_group"]

# ---------------------------------------------------------------- experiment
SEED = 42
N_FOLDS_TEST = 5    # 1 of 5 patient-grouped folds -> 20% test
N_FOLDS_VAL = 5     # 1 of 5 folds of the rest     -> 16% validation, 64% train
DEFAULT_THRESHOLD = 0.5

# Final decision rule (version 4, approved by the project owner on 2026-12-25: accuracy
# and fairness decide; recall, precision and F1 are reported without a minimum).
# EXPERIMENTAL criteria of this course project, NOT a medical standard. Every
# value is applied to the VALIDATION split only; test is reported, never used.
#
# Requirements: accuracy >= MIN_ACCURACY (lecturer's requirement),
#               worst-case Equalized Odds gap <= MAX_EO_GAP,
#               balanced accuracy >= MIN_BALANCED_ACCURACY (the "nobody is readmitted"
#               Dummy has 88.6% accuracy but balanced accuracy 0.50).
MIN_ACCURACY = 0.85
MAX_EO_GAP = 0.10
MIN_BALANCED_ACCURACY = 0.55
# Safety margin used when choosing on validation: the most accurate solution that meets
# only the bare requirements sits exactly on the balanced-accuracy limit and falls
# below it in about half of the patient resamples (docs/final_model_selection.md).
SELECT_MIN_BALANCED_ACCURACY = 0.56
SELECT_MAX_EO_GAP = 0.05
# One threshold for everybody: highest validation accuracy with balanced accuracy >=
# SELECT_MIN_BALANCED_ACCURACY (exact search). The fairness gap is then measured, not tuned.
# One threshold per age group: the same, and worst-case EO gap <= SELECT_MAX_EO_GAP.
THRESHOLD_RULE = "accuracy_first"
SELECTION_RULE = THRESHOLD_RULE

# HISTORY, not active: version 3 of the rule (accuracy target 90% with a recall guard of
# 30%). Kept only so the model-search and review scripts (05, 07, 08, 10) that produced
# the archived tables stay reproducible.
V3_ACCURACY_TARGET = 0.90
V3_MIN_RECALL = 0.30

# A group is "stable" when the test set holds at least this many positives AND
# negatives for it; gaps are also reported over stable groups only.
MIN_POSITIVES_FOR_STABLE = 30
MIN_NEGATIVES_FOR_STABLE = 30

# Random over- / undersampling settings of stage C: readmitted / not readmitted in the treated TRAIN data.
SAMPLING_RATIOS = (0.3, 0.5, 0.7, 0.85, 1.0)
