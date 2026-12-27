"""Stage C: resampling, reweighing, per-group thresholds and the selection rule."""
import json

import numpy as np
import pandas as pd
import pytest

from readmission_fairness import config as C, data, mitigation as M, models


@pytest.fixture(scope="module")
def train_synth(clean_synth):
    return data.split(clean_synth)[0]


def _scores(n=6000, seed=0):
    """Synthetic scores: 3 groups with different base rates and score shifts."""
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b", "c"], n, p=[.1, .3, .6])
    y = (rng.random(n) < np.select([g == "a", g == "b"], [.1, .12], .15)).astype(int)
    shift = np.select([g == "a", g == "b"], [-0.4, 0.0], 0.5)
    s = 1 / (1 + np.exp(-(1.2 * y + shift + rng.normal(0, 1, n) - 2)))
    return y, s, g


# ------------------------------------------------------------------ groups
def test_group_key_intersection():
    df = pd.DataFrame({"race": ["A", "B"], "age_group": ["<30", "60+"]})
    assert list(M.group_key(df, "race")) == ["A", "B"]
    assert list(M.group_key(df, ["race", "age_group"])) == ["A|<30", "B|60+"]


# ------------------------------------------------------------------ in-processing
@pytest.mark.parametrize("balance", [False, True])
def test_reweighing_makes_label_independent_of_group(train_synth, balance):
    g = M.group_key(train_synth, "age_group")
    y = train_synth[C.TARGET]
    w = M.reweighing_weights(y, g, balance_classes=balance)
    assert np.isclose(w.mean(), 1) and (w > 0).all()
    weighted_rate = pd.Series(w * y.to_numpy()).groupby(g.to_numpy()).sum() / \
        pd.Series(w).groupby(g.to_numpy()).sum()
    target = 0.5 if balance else y.mean()
    assert np.allclose(weighted_rate, target)


# ------------------------------------------------------------------ pre-processing
@pytest.mark.parametrize("balance", [False, True])
def test_resample_hits_cell_targets_and_keeps_rows(train_synth, balance):
    res = M.resample(train_synth, ["age_group"], balance_classes=balance, seed=0)
    assert abs(len(res) - len(train_synth)) <= 2 * 3            # rounding per cell
    assert set(res[C.ENCOUNTER_ID]) <= set(train_synth[C.ENCOUNTER_ID])  # no new rows
    rate = res.groupby("age_group")[C.TARGET].mean()
    target = 0.5 if balance else train_synth[C.TARGET].mean()
    assert np.allclose(rate, target, atol=0.01)


def test_resample_is_reproducible(train_synth):
    a = M.resample(train_synth, ["race", "age_group"], seed=1)
    b = M.resample(train_synth, ["race", "age_group"], seed=1)
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------------ post-processing
def test_apply_group_thresholds():
    s = np.array([0.1, 0.1, 0.3, 0.3])
    g = np.array(["a", "b", "a", "b"])
    assert list(M.apply_group_thresholds(s, g, {"a": 0.05, "b": 0.2})) == [1, 0, 1, 1]


def _acc(y, pred):
    return float((pred == y).mean())


def test_group_accuracy_rule_per_group():
    y, s, g = _scores()
    for grp, t in M.group_thresholds_accuracy(y, s, g).items():
        m = g == grp
        assert t == models.accuracy_first_threshold(y[m], s[m])[0]


def _frame_for_search(n=900, seed=3):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age_group": rng.choice(["<30", "30-60", "60+"], n), "gender": rng.choice(["Female", "Male"], n),
                       "race": rng.choice(["Caucasian", "AfricanAmerican"], n)})
    y = (rng.random(n) < 0.3).astype(int)
    return df, y, np.round(np.clip(0.35 * y + 0.65 * rng.random(n), 0, 1), 2)   # few distinct scores


def test_exact_search_equals_brute_force():
    """The exact search finds the same maximum accuracy as trying every threshold combination."""
    import itertools
    from readmission_fairness.threshold_search import Exact, stable_groups
    df, y, s = _frame_for_search(400)
    s = np.round(s, 1)
    groups = stable_groups(y, df)
    ex = Exact(y, s, df, groups, per_age=True, amin=0.5, bmin=0.5)
    j, _ = ex.best(0.6, 0.25)
    best = 0
    for combo in itertools.product(np.r_[np.unique(s), 2.0], repeat=3):
        p = M.apply_group_thresholds(s, df["age_group"], dict(zip(["<30", "30-60", "60+"], combo)))
        eo = max(np.ptp([p[(df[a] == v) & (y == c)].mean() for v in vs]) for a, vs in groups.items() for c in (0, 1))
        if (p[y == 1].mean() + 1 - p[y == 0].mean()) / 2 >= 0.6 - 1e-9 and eo <= 0.25 + 1e-9:
            best = max(best, (p == y).mean())
    assert best > 0 and ex.acc[j] == pytest.approx(best)
    pred = M.apply_group_thresholds(s, df["age_group"], ex.thr(j))       # rounded thresholds decide the same
    assert (pred == y).mean() == pytest.approx(best)


def test_group_thresholds_exact_raises_when_criteria_impossible():
    df, y, s = _frame_for_search()
    with pytest.raises(ValueError):
        M.group_thresholds_exact(y, s, df, min_balanced_accuracy=0.999)


def test_threshold_optimizer_accepts_float32_model(train_synth):
    pipe = models.fit(models.make_model("xgboost", include_protected=False), train_synth)
    X = train_synth[pipe.features_]
    to = M.threshold_optimizer(pipe, X, train_synth[C.TARGET], train_synth["age_group"])
    y = to.predict(X, sensitive_features=train_synth["age_group"], random_state=0)
    assert set(np.unique(y)) <= {0, 1}


# ------------------------------------------------------------------ selection
def test_representative_of_every_approach():
    c = pd.DataFrame({
        "approach": ["a", "a", "a", "b", "b", "c", "c"],
        "candidate": ["margin", "limit", "unfair", "far", "near", "corner", "weak"],
        "accuracy": [0.860, 0.868, 0.870, 0.866, 0.861, 0.886, 0.70],
        "balanced_accuracy": [0.57, 0.551, 0.57, 0.56, 0.56, 0.508, 0.60],
        "recall_TPR": 0.2, "worst_EO_stable": [0.04, 0.09, 0.15, 0.20, 0.12, 0.01, 0.04]})
    sel = M.select(c).set_index("approach")["candidate"]
    assert sel["a"] == "margin"       # 'limit' meets the requirements but not the safety margin
    assert sel["b"] == "near"         # none meets them: the smallest gap among those that perform
    assert sel["c"] == "weak"         # the majority-class corner never represents an approach


def test_stage_c_selection_used_validation_only():
    path = C.TABLE_DIR / "selected_mitigation.json"
    if not path.exists():
        pytest.skip("run scripts/03_mitigation.py first")
    sel = json.loads(path.read_text())
    assert "test not used" in sel["data_used"]
    v = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv")
    expected = M.select(v[v["approach"] != "baseline"])
    assert {r["approach"]: r["candidate"] for _, r in expected.iterrows()} == \
        {m: d["candidate"] for m, d in sel["selected"].items()}


@pytest.mark.real_data
def test_real_reference_baseline_reproduced(real_clean):
    """Stage C starts from exactly the stage-B baseline (validation numbers)."""
    ref = json.loads((C.TABLE_DIR / "selected_baseline.json").read_text())
    tr, va, _ = data.split(real_clean)
    pipe = models.fit(models.make_from_selection(ref), tr)       # the stage-B selection
    s = models.predict_proba(pipe, va)
    t, _ = models.accuracy_first_threshold(va[C.TARGET], s)
    assert t == ref["threshold"]
    from sklearn.metrics import average_precision_score
    assert abs(average_precision_score(va[C.TARGET], s) - ref["validation_pr_auc"]) < 1e-6


# ------------------------------------------------------------------ random over / under-sampling
@pytest.mark.parametrize("ratio", C.SAMPLING_RATIOS)
def test_random_oversample_only_adds_positives(train_synth, ratio):
    res = M.random_oversample(train_synth, ratio, seed=0)
    y0 = train_synth[C.TARGET]
    assert (res[C.TARGET] == 0).sum() == (y0 == 0).sum()            # negatives untouched
    assert abs((res[C.TARGET] == 1).sum() / (y0 == 0).sum() - ratio) < 1e-3
    assert set(train_synth[C.ENCOUNTER_ID]) <= set(res[C.ENCOUNTER_ID])   # nothing dropped
    dup = res[res[C.ENCOUNTER_ID].duplicated()]
    assert (dup[C.TARGET] == 1).all()                               # only positives duplicated


@pytest.mark.parametrize("ratio", C.SAMPLING_RATIOS)
def test_random_undersample_only_drops_negatives(train_synth, ratio):
    res = M.random_undersample(train_synth, ratio, seed=0)
    y0 = train_synth[C.TARGET]
    assert (res[C.TARGET] == 1).sum() == (y0 == 1).sum()            # positives untouched
    assert abs((res[C.TARGET] == 1).sum() / (res[C.TARGET] == 0).sum() - ratio) < 1e-2
    assert not res[C.ENCOUNTER_ID].duplicated().any()               # nothing duplicated
    assert set(res[C.ENCOUNTER_ID]) <= set(train_synth[C.ENCOUNTER_ID])


def test_class_resampling_rejects_bad_ratio(train_synth):
    with pytest.raises(ValueError):
        M.random_oversample(train_synth, 0.01)     # below the current ratio
    with pytest.raises(ValueError):
        M.random_undersample(train_synth, 1.5)


def test_distribution_counts_rows(train_synth):
    d = M.distribution(train_synth)
    for attr in ["all"] + C.PROTECTED:
        assert d[d["attribute"] == attr]["n"].sum() == len(train_synth)


# ------------------------------------------------------------------ final model selection
def test_final_selection_rule():
    c = pd.DataFrame({
        "candidate": ["base", "a", "b", "c"],
        "accuracy": [0.870, 0.865, 0.886, 0.84],
        "balanced_accuracy": [0.56, 0.56, 0.51, 0.60],     # b: majority-class corner
        "recall_TPR": [0.17, 0.05, 0.02, 0.45],            # recall never decides
        "worst_EO_stable": [0.15, 0.04, 0.01, 0.02],
    })
    assert M.select_final(c)["candidate"] == "a"
    assert M.eligibility(c.iloc[0]).startswith("Equalized Odds")
    assert M.eligibility(c.iloc[1]) == ""
    assert M.eligibility(c.iloc[2]).startswith("balanced accuracy")
    assert M.eligibility(c.iloc[3]).startswith("accuracy")
    with pytest.raises(ValueError):
        M.select_final(c.iloc[2:])


def test_saved_final_model_matches_validation_rule():
    path = C.TABLE_DIR / "selected_final_model.json"
    if not path.exists():
        pytest.skip("run scripts/03_mitigation.py first")
    sel = json.loads(path.read_text())
    v = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv")
    assert M.select_final(v[v["selected_in_approach"]])["candidate"] == sel["candidate"]
    assert "test not used" in sel["data_used_for_selection"]
    m = models.load("final_model")
    assert m["features"] == sel["input_features"]
    assert not set(C.PROTECTED_FEATURES) & set(m["features"])
    assert m["thresholds"]["candidate"] == sel["candidate"]


def test_final_model_equals_the_locked_selection():
    """The approved choice was frozen before the test run and nothing changed afterwards."""
    lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text())
    sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
    m = models.load("final_model")
    assert lock["group_thresholds"] == {"<30": 0.572, "30-60": 0.48, "60+": 0.4493}
    assert m["thresholds"]["threshold"] == sel["group_thresholds"] == lock["group_thresholds"]
    assert m["thresholds"]["group_attribute"] == "age_group"
    assert sel["base_model"]["key"] == lock["key"] and m["features"] == lock["input_features"]
    assert not set(m["features"]) & {"race", "gender", "age", "age_group"}
    for k in ("TP", "TN", "FP", "FN", "accuracy", "worst_EO_stable"):
        assert sel["validation"][k] == pytest.approx(lock["validation"][k])
    assert type(m["pipeline"].named_steps["clf"]).__name__ == "CatBoostClassifier"


def test_every_method_was_applied_to_the_final_base_algorithm():
    """No LightGBM result may appear in the CatBoost comparison."""
    for a in ("random_oversampling", "random_undersampling", "hybrid_resampling", "weighted_loss",
              "group_threshold", "threshold_optimizer"):
        m = models.load(f"mitigation_{a}")
        clf = m["pipeline"].named_steps["clf"]
        assert type(clf).__name__ == "CatBoostClassifier", a
        lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text())
        assert {k: clf.get_params()[k] for k in lock["params"]} == pytest.approx(lock["params"]), a
        assert m["features"] == lock["input_features"], a


@pytest.mark.real_data
def test_locked_scores_and_decisions_reproduced_on_validation(real_clean):
    lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text())
    _, va, _ = data.split(real_clean)
    m = models.load("final_model")
    p = M.apply_group_thresholds(models.predict_proba(m["pipeline"], va), va["age_group"], lock["group_thresholds"])
    y = va[C.TARGET].to_numpy()
    assert (int((p & y).sum()), int((p & (1 - y)).sum())) == (lock["validation"]["TP"], lock["validation"]["FP"])
