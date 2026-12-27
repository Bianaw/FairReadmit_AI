"""Target definition, cleaning, missing values, features and leakage."""
import pandas as pd
import pytest

from readmission_fairness import config as C, data


# ------------------------------------------------------------------ target
def test_target_definition():
    df = pd.DataFrame({C.SOURCE_LABEL: ["<30", ">30", "NO", "<30"]})
    assert data.add_target(df)[C.TARGET].tolist() == [1, 0, 0, 1]


def test_target_rejects_unknown_labels():
    with pytest.raises(ValueError):
        data.add_target(pd.DataFrame({C.SOURCE_LABEL: ["<30", "maybe"]}))


# ------------------------------------------------------------------ cleaning
def test_invalid_gender_removed_and_logged(raw_synth):
    df, log = data.clean(raw_synth, return_log=True)
    assert set(df["gender"]) <= {"Female", "Male"}
    row = log.set_index("step").loc["gender Unknown/Invalid"]
    assert row["rows_removed"] == (raw_synth["gender"] == "Unknown/Invalid").sum()


def test_expired_and_hospice_removed(raw_synth, clean_synth):
    assert not clean_synth["discharge_disposition_id"].isin(
        [str(k) for k in C.EXCLUDED_DISCHARGE]).any()


def test_every_removed_row_is_logged(raw_synth):
    df, log = data.clean(raw_synth, return_log=True)
    assert len(raw_synth) - log["rows_removed"].sum() == len(df)


def test_repeat_patients_are_kept(raw_synth, clean_synth):
    # Multiple encounters of one patient are not duplicates.
    assert clean_synth[C.PATIENT_ID].duplicated().any()
    assert clean_synth[C.ENCOUNTER_ID].is_unique


def test_dropped_columns(clean_synth):
    for col in list(C.DROPPED_COLUMNS) + ["diag_1", "diag_2", "diag_3"]:
        assert col not in clean_synth


# ------------------------------------------------------------------ missing values
def test_missing_report_counts_question_marks(raw_synth):
    rep = data.missing_report(raw_synth)
    assert rep.loc["race", "question_mark"] == (raw_synth["race"] == "?").sum()
    assert rep.loc["weight", "pct_missing"] == 100
    assert rep.loc["admission_type_id", "missing_code"] == \
        raw_synth["admission_type_id"].isin(C.MISSING_CODES["admission_type_id"]).sum()


def test_none_is_a_category_not_missing(raw_synth, clean_synth):
    rep = data.missing_report(raw_synth)
    assert rep.loc["max_glu_serum", "total_missing"] == 0
    assert rep.loc["max_glu_serum", "test_not_done"] > 0
    assert "None" in set(clean_synth["max_glu_serum"])


def test_no_missing_markers_left_in_features(clean_synth):
    feats = clean_synth[data.feature_columns()]
    assert not feats.isna().any().any()
    assert not (feats.astype(str) == "?").any().any()


def test_unknown_race_is_explicit(raw_synth, clean_synth):
    assert C.UNKNOWN_RACE in set(clean_synth["race"])
    assert "?" not in set(clean_synth["race"])


def test_icd9_grouping():
    assert data.icd9_group("250.83") == "Diabetes"
    assert data.icd9_group("428") == "Circulatory"
    assert data.icd9_group("786") == "Respiratory"
    assert data.icd9_group("996") == "Injury"
    assert data.icd9_group("V57") == "Other"
    assert data.icd9_group("?") == "Missing"


# ------------------------------------------------------------------ features
def test_features_exclude_ids_and_label():
    for include in (True, False):
        feats = set(data.feature_columns(include))
        assert not feats & {C.ENCOUNTER_ID, C.PATIENT_ID, C.SOURCE_LABEL, C.TARGET,
                            "age_group"}


def test_features_without_protected():
    with_p = set(data.feature_columns(True))
    without = set(data.feature_columns(False))
    assert set(C.PROTECTED_FEATURES) <= with_p
    assert not set(C.PROTECTED_FEATURES) & without
    assert with_p - without == set(C.PROTECTED_FEATURES)


# ------------------------------------------------------------------ split / leakage
def test_split_has_no_patient_overlap(clean_synth):
    tr, va, te = data.split(clean_synth)
    ids = [set(s[C.PATIENT_ID]) for s in (tr, va, te)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert len(tr) + len(va) + len(te) == len(clean_synth)


def test_split_is_reproducible(clean_synth):
    a = data.split(clean_synth)[2][C.ENCOUNTER_ID].sort_values().tolist()
    b = data.split(clean_synth)[2][C.ENCOUNTER_ID].sort_values().tolist()
    assert a == b


def test_overlap_check_detects_leak(clean_synth):
    tr, va, te = data.split(clean_synth)
    with pytest.raises(AssertionError):
        data.assert_no_patient_overlap(tr, pd.concat([va, tr.head(1)]), te)


@pytest.mark.real_data
def test_real_split_proportions_and_no_overlap(real_clean):
    tr, va, te = data.split(real_clean)
    data.assert_no_patient_overlap(tr, va, te)
    n = len(real_clean)
    assert abs(len(tr) / n - 0.64) < 0.01
    assert abs(len(va) / n - 0.16) < 0.01
    assert abs(len(te) / n - 0.20) < 0.01
    rates = [s[C.TARGET].mean() for s in (tr, va, te)]
    assert max(rates) - min(rates) < 0.005


@pytest.mark.real_data
def test_real_cleaning_counts(real_clean):
    assert len(real_clean) == 99_340
    assert real_clean[C.TARGET].sum() == 11_314


# ------------------------------------------------------------------ checksum
def test_checksum_checked_when_file_already_exists(tmp_path, monkeypatch):
    fake = tmp_path / "diabetic_data.csv"
    fake.write_text("encounter_id,patient_nbr\n1,1\n")       # wrong content
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)
    monkeypatch.setattr(C, "DATA_FILE", fake)
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        data.download()                                       # no network needed
    assert fake.exists()                                      # user's file is not deleted


@pytest.mark.real_data
def test_real_file_checksum(real_clean):
    data.verify_checksum()


# ------------------------------------------------------------------ missing after cleaning
def test_missing_after_cleaning_split_into_unhandled_and_recoded(raw_synth, clean_synth):
    after = data.missing_report(clean_synth)
    assert after["total_missing"].sum() == 0                  # nothing left unhandled
    assert after.loc["race", "recoded_as_category"] == (clean_synth["race"] == "Unknown").sum() > 0
    assert data.missing_report(raw_synth)["recoded_as_category"].sum() == 0
