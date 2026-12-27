"""Stage D: the prediction service and the web app.

These tests use the final model saved by stage C (outputs/models/final_model.joblib)
and are skipped if it is not there. They check that the app applies exactly
the stage-C decision rule and does not change it.
"""
import json

import numpy as np
import pytest

from readmission_fairness import config as C, models
from readmission_fairness.mitigation import apply_group_thresholds
from readmission_fairness.service import NUMERIC_RANGES

pytestmark = pytest.mark.skipif(
    not (C.MODEL_DIR / "final_model.joblib").exists(),
    reason="final model not saved (run scripts/03_mitigation.py first)")


@pytest.fixture(scope="module")
def predictor():
    from readmission_fairness.service import Predictor
    return Predictor()


@pytest.fixture(scope="module")
def client(predictor):
    from readmission_fairness.webapp import create_app
    app = create_app(predictor)
    app.testing = True
    return app.test_client()


def _records(predictor, df, n=60):
    """Rows of the synthetic data as app inputs; values the model never saw
    in training are replaced by the form default."""
    out = []
    for _, row in df.head(n).iterrows():
        r = {"age": row["age"]}
        for f in predictor.numeric:
            lo, hi = NUMERIC_RANGES[f]
            r[f] = int(np.clip(row[f], lo, hi))
        for f in predictor.categorical:
            v = str(row[f])
            r[f] = v if v in predictor.options[f] else predictor.defaults[f]
        out.append(r)
    return out


# ----------------------------------------------------------------- service
def test_loaded_model_matches_stage_c_selection(predictor):
    sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
    assert predictor.features == sel["input_features"]
    if sel["group_thresholds"]:                                   # age-group thresholds
        assert predictor.uses_age
        assert predictor.thresholds == {g: float(t) for g, t in sel["group_thresholds"].items()}
    else:                                                          # one global threshold
        assert not predictor.uses_age
        assert predictor.global_threshold == float(sel["threshold"])
    assert not set(C.PROTECTED_FEATURES) & set(predictor.features)


def test_same_score_and_decision_as_stage_c_rule(predictor, clean_synth):
    import pandas as pd
    recs = _records(predictor, clean_synth)
    df = pd.DataFrame(recs)
    from readmission_fairness.data import engineered_from_inputs
    for f, v in engineered_from_inputs(df).items():          # what stage A computes
        if f in predictor.features:
            df[f] = v
    expected_p = models.predict_proba(predictor.pipeline, df)
    groups = df["age"].map(C.AGE_GROUPS)
    if predictor.uses_age:
        expected_d = apply_group_thresholds(expected_p, groups, predictor.thresholds)
    else:
        expected_d = (expected_p >= predictor.global_threshold).astype(int)
    got = [predictor.predict(r) for r in recs]
    np.testing.assert_allclose([g["probability"] for g in got], expected_p, rtol=1e-6)
    assert [int(g["flagged_high_risk"]) for g in got] == list(expected_d)
    assert [g["age_group"] for g in got] == list(groups)


def test_explanation_adds_up_to_the_score(predictor, clean_synth):
    for r in _records(predictor, clean_synth, n=10):
        out = predictor.predict(r)
        e = out["explanation"]
        logit = e["base_value_log_odds"] + sum(f["contribution"] for f in e["all_factors"])
        assert 1 / (1 + np.exp(-logit)) == pytest.approx(out["probability"], abs=1e-4)
        assert {f["feature"] for f in e["all_factors"]} == set(predictor.features)
        assert len(e["top_factors"]) <= 6


def test_age_changes_only_the_threshold(predictor):
    base = dict(predictor.defaults)
    outs = {}
    for band in ["[20-30)", "[40-50)", "[70-80)"]:
        outs[band] = predictor.predict({**base, "age": band})
    probs = {round(o["probability"], 12) for o in outs.values()}
    assert len(probs) == 1                      # age is not a model input
    assert [o["threshold"] for o in outs.values()] == [
        predictor.thresholds["<30"], predictor.thresholds["30-60"], predictor.thresholds["60+"]]
    if not predictor.uses_age:                  # one global threshold: age changes nothing
        assert {o["threshold"] for o in outs.values()} == {predictor.global_threshold}
        no_age = {k: v for k, v in base.items() if k != "age"}
        assert predictor.predict(no_age)["probability"] == pytest.approx(next(iter(outs.values()))["probability"])


def test_race_and_gender_are_ignored(predictor):
    base = dict(predictor.defaults)
    a = predictor.predict({**base, "race": "Caucasian", "gender": "Female"})
    b = predictor.predict({**base, "race": "AfricanAmerican", "gender": "Male"})
    assert a["probability"] == b["probability"]
    assert a["flagged_high_risk"] == b["flagged_high_risk"]


@pytest.mark.parametrize("change, field", [
    ({"age": "[100-110)"}, "age"),
    ({"time_in_hospital": 30}, "time_in_hospital"),
    ({"num_medications": "abc"}, "num_medications"),
    ({"number_inpatient": 1.5}, "number_inpatient"),
    ({"medical_specialty": "NeverSeen"}, "medical_specialty"),
    ({"insulin": None}, "insulin"),
])
def test_invalid_input_is_rejected(predictor, change, field):
    from readmission_fairness.service import InputError
    with pytest.raises(InputError) as e:
        predictor.predict({**predictor.defaults, **change})
    assert field in e.value.errors


def test_model_card_reads_stage_c_numbers(predictor):
    sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
    card = predictor.model_card()
    assert card["test"]["recall_TPR"] == sel["test"]["recall_TPR"]
    assert card["validation"]["EO_age_group"] == sel["validation"]["EO_age_group"]
    assert card["test_meets_criteria"] == sel["test_meets_criteria"]


# ----------------------------------------------------------------- web app
def test_form_page(client):
    # Stage E: the form moved to /predict and the interface is in English.
    r = client.get("/predict")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'lang="en"' in html and "Educational Research Prototype" in html
    assert 'name="race"' not in html and 'name="gender"' not in html


def test_form_submit_shows_result(client, predictor):
    r = client.post("/", data={k: str(v) for k, v in predictor.defaults.items()})
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'id="result"' in html and "Explainable AI" in html


def test_form_submit_invalid_returns_400(client, predictor):
    data = {k: str(v) for k, v in predictor.defaults.items()}
    data["time_in_hospital"] = "-3"
    r = client.post("/", data=data)
    assert r.status_code == 400
    assert 'id="result"' not in r.get_data(as_text=True)


def test_api_predict(client, predictor):
    r = client.post("/api/predict", json=predictor.defaults)
    assert r.status_code == 200
    body = r.get_json()
    assert body == json.loads(json.dumps(predictor.predict(predictor.defaults)))
    r = client.post("/api/predict", json={"age": "[60-70)", "time_in_hospital": 3})
    assert r.status_code == 400 and "fields" in r.get_json()
    assert client.post("/api/predict", data="x").status_code == 400


def test_api_model_info(client, predictor):
    body = client.get("/api/model-info").get_json()
    age = {"age"} if predictor.uses_age else set()
    if predictor.uses_age:
        assert body["model"]["group_thresholds"] == predictor.thresholds
    else:
        assert body["model"]["group_thresholds"] is None
        assert body["model"]["threshold"] == predictor.global_threshold
    assert set(body["inputs"]) == set(predictor.numeric) | set(predictor.categorical) | age
    assert client.get("/health").get_json() == {"status": "ok"}
