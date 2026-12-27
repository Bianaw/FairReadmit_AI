"""Stage F: engineered features, model zoo, threshold scenarios, group thresholds."""
import numpy as np
import pandas as pd
import pytest

from readmission_fairness import config as C, data, improvement as I, metrics


@pytest.fixture(scope="module")
def fe_synth(clean_synth):
    return I.add_engineered_features(clean_synth)


# ------------------------------------------------------------------ features
def test_engineered_features_are_row_wise_and_target_free(clean_synth, fe_synth):
    assert len(fe_synth) == len(clean_synth)
    for c in I.ENGINEERED_NUMERIC:
        assert c in fe_synth and fe_synth[c].notna().all()
    assert (fe_synth["total_prior_visits"] == clean_synth["number_outpatient"]
            + clean_synth["number_emergency"] + clean_synth["number_inpatient"]).all()
    # the target never enters a feature
    flipped = clean_synth.assign(**{C.TARGET: 1 - clean_synth[C.TARGET]})
    pd.testing.assert_frame_equal(I.add_engineered_features(flipped)[I.ENGINEERED_NUMERIC],
                                  fe_synth[I.ENGINEERED_NUMERIC])
    assert not set(I.features(False, True)) & set(C.NON_FEATURES)


def test_prior_encounters_counts_own_earlier_encounters_only():
    df = pd.DataFrame({C.ENCOUNTER_ID: [30, 10, 20, 40], C.PATIENT_ID: [1, 1, 2, 1],
                       "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
                       "time_in_hospital": 1, "num_lab_procedures": 1, "num_medications": 1,
                       **{m: "No" for m in C.MEDICATIONS}})
    out = I.add_engineered_features(df)
    assert list(out["prior_encounters_in_data"]) == [1, 0, 0, 2]


def test_split_unchanged_by_engineered_columns(clean_synth, fe_synth):
    a, b = data.split(clean_synth), data.split(fe_synth)
    for x, y in zip(a, b):
        assert list(x[C.ENCOUNTER_ID]) == list(y[C.ENCOUNTER_ID])


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("algo,enc", [("logreg", None), ("xgboost", None), ("xgboost", "target"),
                                      ("lightgbm", None), ("lightgbm", "onehot"),
                                      ("catboost", None), ("random_forest", None),
                                      ("extra_trees", None), ("dummy_most_frequent", None)])
def test_every_estimator_fits_and_predicts(fe_synth, algo, enc):
    pytest.importorskip("lightgbm") if algo == "lightgbm" else None
    pytest.importorskip("catboost") if algo == "catboost" else None
    small = {"lightgbm": {"n_estimators": 20}, "catboost": {"iterations": 20},
             "xgboost": {"n_estimators": 20}, "random_forest": {"n_estimators": 20},
             "extra_trees": {"n_estimators": 20}}.get(algo, {})
    tr, va, _ = data.split(fe_synth)
    cols = I.features(False, True)
    pipe = I.make_estimator(algo, small, cols, enc)
    pipe.fit(tr[cols], tr[C.TARGET])
    p = pipe.predict_proba(va[cols])[:, 1]
    assert p.shape == (len(va),) and np.all((p >= 0) & (p <= 1))


def test_search_space_keeps_python_types():
    s = I.search_space("random_forest", 7.8)
    for _ in range(20):
        p = I.clean_params(s())
        assert p["max_depth"] is None or isinstance(p["max_depth"], int)
        assert p["max_features"] == "sqrt" or isinstance(p["max_features"], float)


# ------------------------------------------------------------------ thresholds
def _synthetic(n=8000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"race": rng.choice(["Caucasian", "AfricanAmerican"], n),
                       "age_group": rng.choice(["<30", "30-60", "60+"], n),
                       "gender": rng.choice(["Female", "Male"], n)})
    y = (rng.random(n) < 0.11).astype(int)
    s = 1 / (1 + np.exp(-(1.0 * y + rng.normal(0, 1, n) - 2.2)))
    return y, s, df


def test_threshold_table_matches_classification_metrics():
    y, s, df = _synthetic()
    tab = I.threshold_table(y, s, df)
    for t in (0.1, 0.2, 0.35):
        row = tab.loc[(tab["threshold"] - t).abs().idxmin()]
        m = metrics.classification_metrics(y, s >= row["threshold"])
        assert np.isclose(row["accuracy"], m["accuracy"])
        assert np.isclose(row["recall"], m["recall_TPR"])
        assert np.isclose(row["FPR"], m["FPR"])
        _, _, summ = metrics.full_report(y, (s >= row["threshold"]).astype(int), s, df)
        st = summ[(summ["attribute"] == "age_group") & (summ["scope"] == "stable groups")]
        assert np.isclose(row["EO_age_group"], st["equalized_odds_difference"].iloc[0])


def test_scenarios_respect_their_constraints():
    y, s, df = _synthetic()
    tab = I.threshold_table(y, s, df)
    r, ok = I.pick_threshold(tab, "acc80_max_recall")
    assert ok and r["accuracy"] >= 0.80
    assert r["recall"] == tab[tab["accuracy"] >= 0.80]["recall"].max()
    r, ok = I.pick_threshold(tab, "accuracy_priority")
    guard = tab[(tab["recall"] >= C.V3_MIN_RECALL)
                & (tab["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY)]
    assert ok and r["accuracy"] == guard["accuracy"].max()
    r, ok = I.pick_threshold(tab, "best_f1")
    assert r["f1"] == tab["f1"].max()
    r, ok = I.pick_threshold(tab, "max_accuracy")
    assert r["accuracy"] == tab["accuracy"].max()
    # with an 11% base rate, accuracy >= 90% leaves (almost) no recall
    r, ok = I.pick_threshold(tab, "acc90_max_recall")
    assert not ok or r["recall"] < 0.2


def test_ece_is_zero_for_perfect_calibration():
    p = np.repeat([0.1, 0.5, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(500), np.zeros(500)],
                        np.r_[np.ones(900), np.zeros(100)]])
    assert I.ece(y, p) < 1e-9
