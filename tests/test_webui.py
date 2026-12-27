"""Stage E: the redesigned web interface.

Checks that every screen renders, that the multi-step form asks for exactly the
inputs of the final model without hidden defaults, that sample patients are
scored live by the model, and that the research screens read their numbers
from outputs/tables (and say "Not available" when a file is missing).
"""
import json
import re

import pandas as pd
import pytest

from readmission_fairness import config as C

pytestmark = pytest.mark.skipif(
    not (C.MODEL_DIR / "final_model.joblib").exists(),
    reason="final model not saved (run scripts/03_mitigation.py first)")

PAGES = {"/": "Dashboard", "/predict": "Patient Prediction",
         "/fairness": "Algorithmic Fairness Analysis", "/models": "Model Comparison",
         "/dataset": "Dataset Analysis", "/about": "About the Project"}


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


def _json_block(html, block_id):
    m = re.search(rf'<script id="{block_id}" type="application/json">(.*?)</script>', html, re.S)
    assert m, f"#{block_id} missing"
    return json.loads(m.group(1))


def _form(record):
    return {k: str(v) for k, v in record.items()}


# ----------------------------------------------------------------- layout
@pytest.mark.parametrize("path,title", PAGES.items())
def test_every_page_renders_with_shared_layout(client, path, title):
    r = client.get(path)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert f'<h1 class="page-title">{title}</h1>' in html
    assert "FairReadmit" in html and "Fairness-Aware Healthcare Intelligence" in html
    assert "Educational Research Prototype" in html
    assert "Model loaded &amp; ready" in html
    for label in ["Dashboard", "Patient Prediction", "Fairness Analysis", "Model Comparison",
                  "Dataset Analysis", "About the Project"]:
        assert f"<span>{label}</span>" in html
    assert html.count('aria-current="page"') == 1        # exactly one active item


def test_static_urls_are_versioned_and_templates_reload(client):
    """A long-running server must not serve cached templates with newer scripts."""
    from flask import current_app  # noqa: F401
    html = client.get("/models").get_data(as_text=True)
    assert re.search(r'/static/js/models\.js\?v=\d+', html)
    assert re.search(r'/static/css/app\.css\?v=\d+', html)
    assert client.application.jinja_env.auto_reload is True


def test_static_assets_are_served(client):
    for path in ["css/app.css", "js/app.js", "js/predict.js", "vendor/chart.umd.min.js",
                 "vendor/lucide.min.js", "fonts/inter-latin-wght-normal.woff2"]:
        r = client.get(f"/static/{path}")
        assert r.status_code == 200, path
        r.close()


def test_no_hebrew_left_in_the_interface(client):
    hebrew = re.compile(r"[֐-׿]")
    for path in PAGES:
        assert not hebrew.search(client.get(path).get_data(as_text=True)), path


# ----------------------------------------------------------------- multi-step form
def test_form_asks_for_exactly_the_model_inputs(client, predictor):
    html = client.get("/predict").get_data(as_text=True)
    form = html.split('id="predictForm"')[1].split("</form>")[0]
    names = set(re.findall(r'name="([^"_][^"]*)"', form))
    # derived engineered features are computed by the service, never typed in
    age = {"age"} if predictor.uses_age else set()       # age only selects group thresholds
    user_inputs = set(predictor.numeric) | set(predictor.categorical) | age
    assert user_inputs | set(predictor.derived) == set(predictor.features) | age
    assert names == user_inputs
    schema = _json_block(html, "form-schema")
    assert set(schema["fields"]) == user_inputs
    assert schema["steps"] == ["patient", "history", "diagnoses", "medication"]
    for f, spec in schema["fields"].items():
        if f in predictor.numeric:
            from readmission_fairness.service import NUMERIC_RANGES
            assert (spec["min"], spec["max"]) == NUMERIC_RANGES[f]
        elif f != "age":       # internal values unchanged: exactly the encoder categories
            assert set(spec["options"]) == set(predictor.options[f])


def test_form_has_four_steps_in_the_requested_order(client):
    from readmission_fairness.webapp import STEPS
    assert [s["title"] for s in STEPS] == ["Patient & Admission", "Medical History",
                                           "Diagnoses & Lab Results", "Diabetes Medication"]
    html = client.get("/predict").get_data(as_text=True)
    for label in ["Next Step", "Previous Step", "Reset Form", "Load Sample Patient",
                  "Review &amp; Predict", "Run Prediction"]:
        assert label in html
    assert 'id="medSearch"' in html and html.count('class="acc"') == 7


def test_empty_form_has_no_hidden_defaults(client):
    html = client.get("/predict").get_data(as_text=True)
    form = html.split('id="predictForm"')[1]
    assert " checked" not in form
    selected = re.findall(r'<option value="([^"]*)" selected', form)
    assert set(selected) == {""}                      # only the "Select…" placeholders
    assert not re.search(r'type="number"[^>]*value="[^"]', form)


def test_medication_groups_cover_every_medication_once():
    from readmission_fairness.webapp import MEDICATION_CLASSES
    meds = [m for _, ms in MEDICATION_CLASSES for m in ms]
    assert sorted(meds) == sorted(C.MEDICATIONS) and len(meds) == len(set(meds))


def test_sample_patients_are_complete_and_valid(predictor):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    assert list(SAMPLE_PATIENTS) == ["A", "B", "C"]
    for s in SAMPLE_PATIENTS.values():
        # every model input (+ age); a sample may also carry age when the model ignores it
        assert set(predictor.numeric) | set(predictor.categorical) <= set(s["record"])
        assert set(s["record"]) <= set(predictor.numeric) | set(predictor.categorical) | {"age", "prior_encounters_in_data"}
        predictor.validate(s["record"])                      # raises if invalid
        assert not {"probability", "flagged_high_risk", "threshold"} & set(s)  # no stored outcome


def test_sample_prefill_is_labelled_as_synthetic(client):
    html = client.get("/predict?sample=B").get_data(as_text=True)
    assert "Sample Patient B loaded" in html and "synthetic demonstration data" in html
    assert 'value="2"' in html                        # time_in_hospital of sample B
    assert client.get("/predict?sample=X").status_code == 404


@pytest.mark.parametrize("key", ["A", "B", "C"])
def test_sample_result_is_computed_by_the_model(client, predictor, key):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    rec = SAMPLE_PATIENTS[key]["record"]
    expected = predictor.predict(rec)
    html = client.post("/predict", data={**_form(rec), "_sample": key}).get_data(as_text=True)
    assert f"{expected['probability'] * 100:.1f}%" in html
    assert f"{expected['threshold'] * 100:.1f}%" in html
    verdict = ("Flagged for Elevated Readmission Risk" if expected["flagged_high_risk"]
               else "Not Flagged for Elevated Readmission Risk")
    assert verdict in html


def test_samples_show_different_outcomes(predictor):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    flags = {predictor.predict(s["record"])["flagged_high_risk"] for s in SAMPLE_PATIENTS.values()}
    assert flags == {True, False}


def test_invalid_submission_keeps_values_and_marks_fields(client):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    data = _form(SAMPLE_PATIENTS["A"]["record"])
    data["time_in_hospital"] = "30"
    del data["insulin"]
    r = client.post("/predict", data=data)
    assert r.status_code == 400
    html = r.get_data(as_text=True)
    errors = _json_block(html, "server-errors")
    assert set(errors) == {"time_in_hospital", "insulin"}
    assert 'value="30"' in html and 'id="result"' not in html
    assert 'class="field invalid" data-field="time_in_hospital"' in html


def test_edit_returns_to_the_form_with_the_values(client):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    data = _form(SAMPLE_PATIENTS["C"]["record"])
    html = client.post("/predict/edit", data=data).get_data(as_text=True)
    assert 'id="predictForm"' in html
    assert re.search(r'<option value="\[20-30\)" selected', html)
    assert 'name="insulin" value="Steady" checked' in html


# ----------------------------------------------------------------- results page
def test_result_page_explains_the_decision(client, predictor):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    rec = SAMPLE_PATIENTS["A"]["record"]
    out = predictor.predict(rec)
    html = client.post("/predict", data=_form(rec)).get_data(as_text=True)
    for text in ["Prediction Summary", "Explainable AI", "log-odds",
                 "Fairness &amp; Decision Transparency", "Edit Patient Data",
                 "New Prediction", "Explore Model Fairness", "not a diagnosis"]:
        assert text in html, text
    factors = _json_block(html, "page-data")["factors"]
    assert len(factors) == 10
    assert factors[0]["contribution"] == pytest.approx(out["explanation"]["all_factors"][0]["contribution"])
    for g, t in predictor.thresholds.items():
        assert f"{t * 100:.1f}%" in html                 # the applied threshold(s) shown
    if not predictor.uses_age:
        assert "Decision threshold" in html and "age-group threshold" not in html


# ----------------------------------------------------------------- research data
def test_dashboard_numbers_come_from_the_output_files(client):
    sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
    dup = json.loads((C.TABLE_DIR / "data_duplicates.json").read_text())
    test = pd.read_csv(C.TABLE_DIR / "mitigation_comparison_test.csv")
    html = client.get("/").get_data(as_text=True)
    assert "Model Accuracy" in html
    assert f"{sel['test']['accuracy'] * 100:.1f}%" in html
    assert f"{sel['test']['recall_TPR'] * 100:.1f}%" in html
    assert f"{dup['rows']:,}" in html
    b = test.loc[test.approach == "baseline", "worst_EO_stable"].iloc[0]
    f = test.loc[test.final_model, "worst_EO_stable"].iloc[0]
    assert f"{(b - f) / b * 100:.1f}%" in html
    assert str(len(test) - 1) in html                    # number of mitigation techniques


def test_models_page_lists_every_approach_and_marks_the_final_one(client):
    val = pd.read_csv(C.TABLE_DIR / "mitigation_comparison_validation.csv")
    data = _json_block(client.get("/models").get_data(as_text=True), "page-data")
    for split in ("validation", "test"):
        rows = data["comparison"][split]
        assert len(rows) == len(val) == 7
        assert sum(r["final_model"] for r in rows) == 1
        assert {r["category"] for r in rows} == {"Baseline", "Pre-processing",
                                                 "In-processing", "Post-processing"}
    # every approach is shown, eligible or not (an ineligible one is not hidden)
    assert {r["approach"] for r in data["comparison"]["validation"]} == set(val["approach"])
    shown = {r["approach"]: r for r in data["comparison"]["validation"]}
    for _, row in val.iterrows():
        assert bool(shown[row["approach"]]["eligible_on_validation"]) == bool(row["eligible"])


def test_fairness_page_reports_regressions_too(client):
    html = client.get("/fairness").get_data(as_text=True)
    data = _json_block(html, "page-data")
    assert [a for a, _ in data["attributes"].items()] == ["age_group", "race", "gender"]
    assert {m["label"] for m in data["metrics"]} == {
        "Equalized Odds", "Equal Opportunity", "Demographic Parity", "Disparate Impact",
        "TPR Gap", "FPR Gap", "FNR Gap"}
    summ = pd.read_csv(C.TABLE_DIR / "mitigation_test_fairness_summary.csv")
    v = summ[(summ.candidate == "baseline") & (summ.attribute == "race") &
             (summ.scope == "stable groups")]["equalized_odds_difference"].iloc[0]
    assert data["summary"]["test"]["stable groups"]["equalized_odds_difference"]["race"]["baseline"] == pytest.approx(v)
    # every attribute's wording follows the numbers, increases included
    from readmission_fairness.results import ResearchResults
    for i in ResearchResults().insights():
        if i.get("attribute") and "values" in i:
            (vb, vf), (tb, tf) = i["values"]["validation"], i["values"]["test"]
            expected = ("positive" if vf < vb and tf < tb else
                        "negative" if vf > vb and tf > tb else "mixed")
            assert i["tone"] == expected, i["title"]


def test_missing_result_files_show_not_available(tmp_path, predictor):
    from readmission_fairness.results import ResearchResults
    from readmission_fairness.webapp import create_app
    app = create_app(predictor, research=ResearchResults(tmp_path))
    app.testing = True
    c = app.test_client()
    for path in ["/", "/fairness", "/models", "/dataset", "/about"]:
        r = c.get(path)
        assert r.status_code == 200, path
    assert "Not available" in c.get("/").get_data(as_text=True)


def test_research_pages_work_without_the_model(monkeypatch):
    from readmission_fairness import webapp

    def broken():
        raise FileNotFoundError("final_model.joblib")
    monkeypatch.setattr(webapp, "Predictor", broken)
    app = webapp.create_app()
    app.testing = True
    c = app.test_client()
    assert c.get("/fairness").status_code == 200
    assert "Model not loaded" in c.get("/").get_data(as_text=True)
    assert c.get("/predict").status_code == 503
    assert c.post("/api/predict", json={}).status_code == 503


def test_templates_contain_no_research_numbers():
    """Results must be read from outputs/tables, never typed into the HTML."""
    sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
    numbers = {f"{sel['test']['recall_TPR'] * 100:.1f}", f"{sel['validation']['EO_age_group']:.3f}",
               f"{sel['test']['EO_race']:.3f}", "101,766", "99,340", "69,987",
               f"{sel['test']['accuracy'] * 100:.1f}",
               *(f"{t:.3f}" for t in (sel["group_thresholds"] or {"all": sel["threshold"]}).values())}
    tdir = C.ROOT / "src" / "readmission_fairness" / "templates"
    for path in list(tdir.rglob("*.html")) + list((tdir.parent / "static" / "js").glob("*.js")):
        text = path.read_text(encoding="utf-8")
        for n in numbers:
            assert n not in text, f"{n} hard-coded in {path.name}"


def test_about_page_explains_the_clinical_and_ethical_impact(client):
    html = client.get("/about").get_data(as_text=True)
    sec = html[html.index('id="clinicalImpact"'):html.index("Dataset Source")]
    for text in ("Clinical &amp; Ethical Impact", "The Medical Problem", "False Negative (FN)",
                 "False Positive (FP)", "Why FN Is Treated as More Dangerous", "Equalized Odds",
                 "How Unequal Errors Harm Groups", "Recall vs. the Accuracy Requirement",
                 "not clinically validated"):
        assert text in sec, text


def test_fairness_page_explains_fn_fp_fnr_fpr(client):
    html = client.get("/fairness").get_data(as_text=True)
    sec = html[html.index('id="errorTypes"'):html.index("Fairness Metrics by Protected Attribute")]
    for text in ("False Negative", "False Positive", "FN / (FN + TP)", "FP / (FP + TN)",
                 'href="/about#clinicalImpact"'):
        assert text in sec, text


# ----------------------------------------------------------------- final corrections before submission
@pytest.fixture(scope="module")
def research():
    from readmission_fairness.results import ResearchResults
    return ResearchResults()


def _visible(html):
    return re.sub(r"<script.*?</script>", "", html, flags=re.S)


def test_parameter_experiments_match_the_catboost_result_files(research):
    """All stage-C candidates plus the other age thresholds of the locked model; one choice per method."""
    px = research.parameter_experiments()
    lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text(encoding="utf-8"))
    tab = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv").set_index("candidate")
    assert [m["approach"] for m in px["methods"]] == [a for a in tab["approach"].unique() if a != "baseline"]
    assert len(px["methods"]) == 6
    shown = [r["candidate"] for m in px["methods"] for r in m["rows"]]
    assert set(tab.index) - {"baseline"} <= set(shown)
    base = tab.loc["baseline"]
    for m in px["methods"]:
        assert sum(r["selected"] for r in m["rows"]) == 1 and len(m["rows"]) >= 2
        assert len({tuple(r["params"]) for r in m["rows"]}) == len(m["rows"])      # no unlabelled duplicates
        for r in m["rows"]:
            c, v = r["confusion"], r["metrics"]
            assert len(r["params"]) == len(m["columns"])
            assert sum(c.values()) == base["n"] and c["TP"] + c["FN"] == base["positives"]
            assert v["accuracy"] == pytest.approx((c["TP"] + c["TN"]) / base["n"])
            assert v["recall_TPR"] == pytest.approx(c["TP"] / base["positives"])
            assert v["precision"] == pytest.approx(c["TP"] / (c["TP"] + c["FP"]))
            if r["candidate"] in tab.index:
                assert v["worst_EO_stable"] == pytest.approx(tab.loc[r["candidate"], "worst_EO_stable"])
            ok = (v["accuracy"] >= C.MIN_ACCURACY and v["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY
                  and v["worst_EO_stable"] <= C.MAX_EO_GAP)
            assert (not r["missed"]) == ok
        assert m["confusion"]["validation"] == next(r["confusion"] for r in m["rows"] if r["selected"])
        assert sum(m["confusion"]["test"].values()) == 19869
    final = [r for m in px["methods"] for r in m["rows"] if r["final"]]
    assert len(final) == 1 and final[0]["confusion"] == {k: lock["validation"][k] for k in ("TP", "FP", "FN", "TN")}


@pytest.mark.real_data
def test_threshold_search_rows_are_the_locked_model(real_clean, research):
    """Re-applying the listed age thresholds to the saved CatBoost model gives the listed counts."""
    import joblib
    from readmission_fairness import data, mitigation as M, models
    _, val, _ = data.split(real_clean)
    s = models.predict_proba(joblib.load(C.MODEL_DIR / "selected_base_model.joblib")["pipeline"], val)
    y = val[C.TARGET].to_numpy()
    key = json.loads((C.TABLE_DIR / "locked_selection.json").read_text(encoding="utf-8"))["key"]
    rows = research._threshold_search(key, set())
    assert len(rows) == 7
    for r, _ in rows:
        d = M.apply_group_thresholds(s, val["age_group"], json.loads(r["threshold"]))
        assert (((d == 1) & (y == 1)).sum(), ((d == 1) & (y == 0)).sum()) == (r["TP"], r["FP"])


def test_parameter_experiments_need_the_locked_model(tmp_path):
    """Results of any other base model are never shown as CatBoost experiments."""
    import shutil
    from readmission_fairness.results import ResearchResults
    for f in ("mitigation_validation_overall.csv", "locked_selection.json"):
        shutil.copy(C.TABLE_DIR / f, tmp_path / f)
    other = json.loads((C.TABLE_DIR / "selected_mitigation.json").read_text(encoding="utf-8"))
    (tmp_path / "selected_mitigation.json").write_text(json.dumps({**other, "base_model": "lightgbm_tuned"}))
    assert ResearchResults(tmp_path).parameter_experiments() is None


def test_parameter_experiments_section(client):
    html = client.get("/models").get_data(as_text=True)
    part = html.split('id="parameterExperiments"')[1].split("</details>")[0]
    assert part.count('class="px-method"') == 6 and part.count("<option") == 6
    assert part.count(" hidden>") == 5                       # one method visible at a time
    assert part.count("cm-table") == 12 and part.count("Chosen setting") == 5 and part.count("Final model<") == 1
    for column in ("Decision threshold", "Accuracy", "Recall", "Precision", "F1", "Bal. Acc.", "EO gap", "Requirements"):
        assert part.count(f">{column}") >= 6, column


def test_age_group_is_shown_as_30_59(client):
    from readmission_fairness.samples import SAMPLE_PATIENTS
    pages = [client.get(p).get_data(as_text=True) for p in PAGES]
    pages.append(client.post("/predict", data=_form(SAMPLE_PATIENTS["B"]["record"])).get_data(as_text=True))
    assert not any("30-60" in _visible(h) for h in pages)
    assert "30–59 age-group threshold" in pages[-1]
    assert "30-60" in C.GROUP_ORDER["age_group"] and C.AGE_GROUPS["[50-60)"] == "30-60"      # keys unchanged


def test_requirements_verdict_is_split_between_validation_and_test(client):
    for path in ("/", "/models", "/about"):
        html = client.get(path).get_data(as_text=True)
        assert "met on validation only" in html and "fairness requirement is not met" in html, path


def test_wording_corrections(client, research):
    from readmission_fairness.results import nearly_same
    from readmission_fairness.samples import SAMPLE_PATIENTS
    assert "Previous LightGBM Model" in client.get("/about").get_data(as_text=True)
    result = client.post("/predict", data=_form(SAMPLE_PATIENTS["A"]["record"])).get_data(as_text=True)
    assert "calibrated probability" in result and "raise every score" not in result
    assert "does not prove that the result is statistically stable" in client.get("/fairness").get_data(as_text=True)
    assert nearly_same(0.01446, 0.01359) and not nearly_same(0.5, 0.5) and not nearly_same(0.014, 0.016)
    gender = next(i for i in research.insights() if i["attribute"] == "gender")
    assert "nearly unchanged on validation" in gender["title"]


def test_prior_encounters_use_no_future_records():
    """Deleting every later record must not change the feature of an earlier one."""
    from readmission_fairness.data import add_engineered_features
    n = 60
    df = pd.DataFrame({C.ENCOUNTER_ID: [(i * 37) % 101 for i in range(n)], C.PATIENT_ID: [i % 7 for i in range(n)],
                       "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0, "time_in_hospital": 1,
                       "num_lab_procedures": 1, "num_medications": 1, **{m: "No" for m in C.MEDICATIONS}})
    full = add_engineered_features(df).set_index(C.ENCOUNTER_ID)["prior_encounters_in_data"]
    for cut in sorted(df[C.ENCOUNTER_ID])[::9]:
        past = add_engineered_features(df[df[C.ENCOUNTER_ID] <= cut]).set_index(C.ENCOUNTER_ID)["prior_encounters_in_data"]
        assert (past == full.loc[past.index]).all()


# ----------------------------------------------------------------- sampling ratios and learning rates
def test_five_sampling_ratios_per_method(research):
    """Both random-sampling methods show the same five ratios with every requested value."""
    assert C.SAMPLING_RATIOS == (0.3, 0.5, 0.7, 0.85, 1.0)
    methods = {m["approach"]: m for m in research.parameter_experiments()["methods"]}
    for a in ("random_oversampling", "random_undersampling"):
        rows = methods[a]["rows"]
        assert [r["candidate"] for r in rows] == [f"pre_{a}_ratio{x}" for x in C.SAMPLING_RATIOS]
        assert [r["params"] for r in rows] == [[f"{x} : 1"] for x in C.SAMPLING_RATIOS]
        assert all(v is not None for r in rows for v in r["metrics"].values())
        assert all(0 < float(r["threshold_text"].split()[-1]) < 1 for r in rows)


def test_learning_rates_match_the_stored_search(research):
    cv = pd.read_csv(C.OUTPUT_DIR / "stage_F" / "tables" / "tuning_cv_train.csv")
    tuned = json.loads((C.OUTPUT_DIR / "stage_F" / "tables" / "tuned_params.json").read_text())
    val = pd.read_csv(C.TABLE_DIR / "baseline_selection_validation.csv").set_index("key")
    lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text(encoding="utf-8"))
    lr = research.learning_rates()
    boosted = cv[cv["algo"].isin(["catboost", "lightgbm", "xgboost"])]
    assert lr["n"] == len(boosted) == sum(r["n"] for r in lr["rows"])
    for algo, name in (("catboost", "CatBoost"), ("lightgbm", "LightGBM"), ("xgboost", "XGBoost")):
        rows = [r for r in lr["rows"] if r["model"] == name]
        chosen = [r for r in rows if r["chosen"]]
        assert len(chosen) == 1 and chosen[0]["rate"] == tuned[algo]["learning_rate"]
        assert chosen[0]["pr_auc"] == max(r["pr_auc"] for r in rows)                       # the rule of the search
        assert chosen[0]["pr_auc"] == pytest.approx(boosted[boosted["algo"] == algo]["cv_pr_auc_mean"].max())
        assert chosen[0]["validation"]["accuracy"] == pytest.approx(val.loc[f"{algo}_tuned_without_fe", "accuracy"])
        assert all(r["validation"] is None for r in rows if not r["chosen"])               # nothing is invented
    final = [r for r in lr["rows"] if r["final"]]
    assert len(final) == 1 and final[0]["rate"] == lock["params"]["learning_rate"]


def test_default_learning_rate_is_the_one_in_the_code():
    from readmission_fairness import improvement as I, results
    pipe = I.make_estimator("xgboost", {}, I.features(False, True))
    assert pipe.named_steps["clf"].get_params()["learning_rate"] == results.DEFAULT_LEARNING_RATE


def test_learning_rate_section(client):
    html = client.get("/models").get_data(as_text=True)
    stage_b = html.split('id="stageB"')[1].split('id="stageC"')[0]
    part = stage_b.split('id="learningRates"')[1].split("</details>")[0]
    assert "Learning Rate Experiments" in part and part.count("Final model<") == 1 and part.count("Chosen value<") == 2
    assert "3-fold cross-validation inside the training data" in part and "Not measured" in part
