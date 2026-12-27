"""Stage B base-model search, the final model and the archives.

Checks that the base model was selected by the project rule on VALIDATION only,
that stage C and the app use exactly that model, that the statements shown in
the app follow from the result files, that the Dummy reference is reported, and that the earlier versions were archived
unchanged (and are not read by the app).
"""
import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from readmission_fairness import config as C, data, models

T = C.TABLE_DIR
ARCHIVE = C.OUTPUT_DIR / "archive" / "v1_xgboost"
ARCHIVE_V2 = C.OUTPUT_DIR / "archive" / "v2_clinical"
pytestmark = pytest.mark.skipif(
    not (T / "baseline_selection_validation.csv").exists()
    or not (C.MODEL_DIR / "final_model.joblib").exists(),
    reason="stage B / C result files missing (run scripts/02_baseline.py and 03_mitigation.py)")


@pytest.fixture(scope="module")
def sel():
    return json.loads((T / "selected_baseline.json").read_text())


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(T / "baseline_selection_validation.csv")


def test_base_model_follows_the_validation_rule(sel, table):
    pool = table[(table["protected"] == "without") & (table["family"] != "reference")]
    win = pool.sort_values(["age_accuracy", "age_worst_EO"], ascending=[False, True]).iloc[0]
    assert win["key"] == sel["key"]
    assert sel["threshold_rule"] == C.THRESHOLD_RULE == "accuracy_first"
    assert sel["protected_attributes"] == "without"
    assert "test not used" in sel["data_used"]
    met = pool[pool["age_accuracy"].notna()]
    assert len(met) == sel["candidates_meeting_criteria_with_age_thresholds"]
    assert (met["age_accuracy"] >= C.MIN_ACCURACY).all()
    assert (met["age_balanced_accuracy"] >= C.SELECT_MIN_BALANCED_ACCURACY - 1e-9).all()
    assert (met["age_worst_EO"] <= C.SELECT_MAX_EO_GAP + 1e-9).all()
    # disclosed: with one threshold another model is more accurate
    top = pool.loc[pool["accuracy"].idxmax()]
    assert sel["most_accurate_with_one_threshold"]["key"] == top["key"]


def test_one_threshold_of_the_base_model_follows_the_rule(sel):
    """No threshold of the saved validation curve beats the exact one."""
    c = pd.read_csv(T / "threshold_curve_validation_selected_base.csv")
    ok = c[c["balanced_accuracy"] >= C.SELECT_MIN_BALANCED_ACCURACY - 1e-9]
    assert ok["accuracy"].max() == pytest.approx(sel["validation_accuracy"])
    assert c["accuracy"].max() >= sel["validation_accuracy"]     # unguarded max is higher


def test_dummy_reference_is_reported(sel):
    d = sel["dummy_reference_validation"]["dummy_most_frequent"]
    assert d["recall_TPR"] == 0 and d["balanced_accuracy"] == pytest.approx(0.5)
    # the majority-class model is more accurate than the selected base model,
    # but useless: this is exactly what the guard protects against
    assert d["accuracy"] > sel["validation_accuracy"]
    assert sel["validation_balanced_accuracy"] > d["balanced_accuracy"] + 0.05


def test_every_candidate_has_validation_and_test_reports(table):
    v = pd.read_csv(T / "validation_overall.csv")
    t = pd.read_csv(T / "baseline_overall.csv")
    keys = set(table["key"])
    assert keys == set(v["key"]) == set(t["key"])
    assert {"classical baseline", "tuned", "ensemble"} <= set(table["family"])
    assert len(keys) >= 40
    for split in (v, t):                       # three threshold rules per candidate
        assert (split.groupby("key")["rule"].nunique() == 3).all()


def test_classical_xgboost_reproduces_version_1(table):
    """The refitted stage-B XGBoost is the version-1 base model (same validation PR-AUC)."""
    old = json.loads((ARCHIVE / "tables" / "selected_baseline.json").read_text())
    row = table[table["key"] == "xgboost_stageB_without"].iloc[0]
    assert row["pr_auc"] == pytest.approx(old["validation_pr_auc"], abs=1e-6)
    # same model, different threshold rule: version 1 used the clinical criterion
    assert old["threshold"] < row["threshold"]


def test_goal_table_covers_the_dummy():
    g = pd.read_csv(T / "accuracy_goals_validation.csv")
    dummy = g[g["key"] == "dummy_most_frequent"].iloc[0]
    assert dummy["val_recall_at_max_accuracy"] == 0 and pd.isna(dummy["val_guarded_max_accuracy"])


def test_scenarios_use_validation_thresholds_on_test():
    sc = pd.read_csv(T / "selected_base_scenarios.csv")
    v = sc[sc["split"] == "validation"].set_index("scenario")["threshold"]
    t = sc[sc["split"] == "test"].set_index("scenario")["threshold"]
    pd.testing.assert_series_equal(v, t, check_names=False)


def test_final_model_is_built_on_the_selected_base(sel):
    fm = json.loads((T / "selected_final_model.json").read_text())
    saved = models.load("final_model")
    assert fm["base_model"]["key"] == sel["key"]
    assert saved["features"] == sel["input_features"] == fm["input_features"]
    assert not set(C.PROTECTED_FEATURES) & set(saved["features"])
    assert set(saved["input_schema"]["categories"]) == {f for f in saved["features"] if f in C.CATEGORICAL}
    pipe = saved["pipeline"]
    if sel["algorithm"] == "ensemble":
        assert hasattr(pipe, "members") and sorted(pipe.members) == sorted(sel["members"])
    else:
        expected = {"xgboost": "XGBClassifier", "catboost": "CatBoostClassifier",
                    "lightgbm": "LGBMClassifier", "logreg": "LogisticRegression",
                    "random_forest": "RandomForestClassifier", "extra_trees": "ExtraTreesClassifier"}
        assert type(pipe.named_steps["clf"]).__name__ == expected[sel["algorithm"]]


def test_earlier_versions_archived_unchanged():
    old = joblib.load(ARCHIVE / "models" / "final_model.joblib")
    assert old["thresholds"]["threshold"] == {"<30": 0.07, "30-60": 0.085, "60+": 0.1}
    assert type(old["pipeline"].named_steps["clf"]).__name__ == "XGBClassifier"
    v2 = joblib.load(ARCHIVE_V2 / "models" / "final_model.joblib")
    assert v2["thresholds"]["threshold"] == {"<30": 0.065, "30-60": 0.08, "60+": 0.1}
    v2sel = json.loads((ARCHIVE_V2 / "tables" / "selected_baseline.json").read_text())
    assert v2sel["threshold_rule"] == "clinical"


def test_version_3_archived_unchanged():
    old = joblib.load(C.OUTPUT_DIR / "archive" / "v3_accuracy_priority" / "models" / "final_model.joblib")
    assert old["thresholds"]["threshold"] == {"<30": 0.6, "30-60": 0.6, "60+": 0.59}
    assert type(old["pipeline"].named_steps["clf"]).__name__ == "LGBMClassifier"


def test_no_active_code_uses_the_old_criterion():
    """The earlier requirements (recall >= 70%, recall >= 30%, accuracy 90%) are history: only the
    model-search / review scripts that reproduce archived tables may read the V3_* constants."""
    src = C.ROOT / "src" / "readmission_fairness"
    files = list(src.glob("*.py")) + list((src / "templates").rglob("*.html")) \
        + list((src / "static" / "js").glob("*.js")) + list((C.ROOT / "scripts").glob("*.py"))
    bad = re.compile(r"MIN_RECALL\b(?<!V3_MIN_RECALL)|MAX_FPR|clinical_threshold|recall70|Recall ≥ 70|recall ≥ 70|FPR ≤ 50"
                     r"|MIN_RECALL_GUARD|(?<!V3_)ACCURACY_TARGET")
    hits = [f.name for f in files if bad.search(f.read_text(encoding="utf-8"))]
    assert not hits, hits
    history = {"config.py", "models.py", "improvement.py", "plots_stage_f.py", "05_model_improvement.py",
               "07_ensembles.py", "08_accuracy85_review.py", "10_accuracy_sweep.py"}
    v3 = {f.name for f in files if re.search(r"V3_|accuracy_priority_threshold", f.read_text(encoding="utf-8"))}
    assert v3 <= history, v3 - history
    for name in ("MIN_RECALL", "MAX_FPR", "ACCURACY_TARGET", "MIN_RECALL_GUARD"):
        assert not hasattr(C, name)


def test_no_page_shows_the_old_targets():
    from readmission_fairness.webapp import create_app
    app = create_app()
    app.testing = True
    c = app.test_client()
    for path in ("/", "/predict", "/fairness", "/models", "/dataset", "/about"):
        html = re.sub(r"<script.*?</script>", "", c.get(path).get_data(as_text=True), flags=re.S)
        for gone in ("90%", "recall ≥ 30%", "LightGBM + Group", "accuracy target"):
            assert gone not in html, (path, gone)


def test_engineered_inputs_match_the_dataset_features(clean_synth):
    """The app computes the derived features exactly as stage A does."""
    eng = data.engineered_from_inputs(clean_synth)
    for c in eng:
        np.testing.assert_allclose(eng[c], clean_synth[c])


def test_models_page_shows_the_four_sections():
    """The page answers: what was tested, what was chosen, why, and what it achieves."""
    from readmission_fairness.webapp import create_app
    app = create_app()
    app.testing = True
    html = app.test_client().get("/models").get_data(as_text=True)
    titles = ["Selected Final Model", "Base Model Comparison", "Bias Mitigation Comparison",
              "Final Model Results"]
    pos = [html.index(t) for t in titles]
    assert pos == sorted(pos)                            # four sections, in this order
    for ctrl in ('id="stageBTable"', 'id="stageCTable"', 'id="tradeoffChart"', 'id="resSplit"',
                 'id="thresholdTable"'):
        assert ctrl in html, ctrl
    # no detailed experiment views on this screen (they stay in outputs/ and docs/), except the
    # Learning Rate table, which has to name the conditions of its experiments
    before, rest = html.split('id="learningRates"')
    other = before + rest.split("</details>", 1)[1]
    for gone in ("Advanced Details", 'id="allCandidates"', 'id="scenarioTable"', "Cross-validation",
                 "90%", "accuracy target"):
        assert gone not in other, gone
    # requirements, confusion matrices and parameters are shown; nothing is oversold
    for part in ('id="requirementsTable"', 'id="methodParameters"', "Confusion matrices", "safety margin",
                 "The price of accuracy", "The lead is small"):
        assert part in html, part
    assert html.split('id="finalResults"')[1].count('class="tbl compact cm-table"') == 4            # final + base, two splits
    # age groups as defined in config.AGE_GROUPS, and the score is not called a risk
    for label in ("Under 30", "30–59", "60 and over"):
        assert label in html
    assert "predicted risk" not in html.lower() and "model score" in html.lower()
    assert "earlier project versions had already been viewed" in html
    for wrong in ("the most accurate of", "Most accurate of the"):
        assert wrong not in html, wrong
    for old in ('id="v1Table"', "Version 1", "version 2", "recallChart", "Stage F", "Lecturer Feedback",
                "previous_selection"):
        assert old not in html, old
    # stage B: the selected base model is highlighted in the per-algorithm table
    sel = json.loads((T / "selected_baseline.json").read_text())
    table = re.search(r'id="stageBTable".*?</table>', html, re.S).group(0)
    assert table.count("Selected") == 1 and sel["model"] in table
    # both splits of the final results are rendered, test shown first
    assert re.search(r'class="mc-split" data-split="validation"\s+hidden', html)
    assert re.search(r'class="mc-split" data-split="test"\s*>', html)


def test_every_element_models_js_needs_is_in_the_page():
    """models.js fills these elements; a template / script mismatch left the
    Model Comparison tables and charts empty (old cached template, new script)."""
    from readmission_fairness.webapp import create_app
    app = create_app()
    app.testing = True
    html = app.test_client().get("/models").get_data(as_text=True)
    js = (C.ROOT / "src" / "readmission_fairness" / "static" / "js" / "models.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'getElementById\("([\w-]+)"\)', js)) | set(re.findall(r'querySelector(?:All)?\("#([\w-]+)', js))
    ids |= set(re.findall(r'chart\("([\w-]+)"', js)) | set(re.findall(r'naBox\("([\w-]+)"\)', js))
    missing = sorted(i for i in ids if f'id="{i}"' not in html)
    assert not missing, missing


def test_algorithm_table_uses_eligible_models_only():
    from readmission_fairness.results import ResearchResults
    res = ResearchResults()
    ms = res.model_search()
    ov = res.models_overview(ms, res.final_model())
    pool = {r["model"] for r in ms["rows"] if r["in_pool"]}
    assert all(a["model"] in pool for a in ov["algorithms"]) and len(ov["algorithms"]) == 8
    assert [a["algorithm"] for a in ov["algorithms"] if a["selected"]] == ["CatBoost"]


def test_prior_encounters_matches_its_training_definition(clean_synth):
    """The form field = the patient's earlier encounters in the records, any year, this one excluded."""
    from readmission_fairness.service import NUMERIC_RANGES
    from readmission_fairness.webapp import FIELD_HELP
    d = clean_synth.sort_values(C.ENCOUNTER_ID)
    seen, expected = {}, {}
    for enc, pat in zip(d[C.ENCOUNTER_ID], d[C.PATIENT_ID]):
        expected[enc] = seen.get(pat, 0)
        seen[pat] = seen.get(pat, 0) + 1
    got = dict(zip(clean_synth[C.ENCOUNTER_ID], clean_synth["prior_encounters_in_data"]))
    assert got == expected
    text = FIELD_HELP["prior_encounters_in_data"]
    assert "not counting this one" in text and "any year" in text
    assert NUMERIC_RANGES["prior_encounters_in_data"][0] == 0


@pytest.mark.real_data
def test_prior_encounters_range_covers_the_data(real_clean):
    from readmission_fairness.service import NUMERIC_RANGES
    assert real_clean["prior_encounters_in_data"].max() <= NUMERIC_RANGES["prior_encounters_in_data"][1]


@pytest.mark.real_data
def test_app_decides_like_the_research_code_on_real_patients(real_clean):
    """200 validation patients through the API: same score, threshold and decision, SHAP adds up."""
    from readmission_fairness.mitigation import apply_group_thresholds
    from readmission_fairness.service import Predictor
    p = Predictor()
    _, va, _ = data.split(real_clean)
    rec = va.sample(200, random_state=1)
    s = models.predict_proba(p.pipeline, rec)
    d = apply_group_thresholds(s, rec["age_group"], p.thresholds)
    for i, (_, r) in enumerate(rec.iterrows()):
        out = p.predict({f: r[f] for f in ["age", *p.numeric, *p.categorical]})
        assert out["probability"] == pytest.approx(s[i], abs=1e-9) and out["flagged_high_risk"] == bool(d[i])
        e = out["explanation"]
        z = e["base_value_log_odds"] + sum(f["contribution"] for f in e["all_factors"])
        assert 1 / (1 + np.exp(-z)) == pytest.approx(s[i], abs=1e-6)
