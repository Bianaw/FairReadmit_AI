"""Model pipelines, threshold rules and prediction sanity."""
import numpy as np
import pytest

from readmission_fairness import config as C, data, models


@pytest.fixture(scope="module")
def splits(clean_synth):
    return data.split(clean_synth)


@pytest.mark.parametrize("name", ["logreg", "xgboost"])
@pytest.mark.parametrize("with_prot", [True, False])
def test_predictions_are_valid_probabilities(splits, name, with_prot):
    tr, va, te = splits
    pipe = models.fit(models.make_model(name, include_protected=with_prot), tr)
    p = models.predict_proba(pipe, te)
    assert p.shape == (len(te),)
    assert np.all((p >= 0) & (p <= 1))
    yhat = models.predict(pipe, te, 0.5)
    assert set(np.unique(yhat)) <= {0, 1}
    if not with_prot:
        assert not set(C.PROTECTED_FEATURES) & set(pipe.features_)


def test_preprocessing_fitted_on_train_only(splits):
    tr, va, te = splits
    pipe = models.fit(models.make_model("logreg"), tr)
    enc = pipe.named_steps["prep"].named_transformers_["cat"]
    # categories come only from train; unseen values in test must not break predict
    te = te.copy()
    te.loc[te.index[0], "medical_specialty"] = "NeverSeenSpecialty"
    models.predict_proba(pipe, te)
    assert "NeverSeenSpecialty" not in set(np.concatenate(enc.categories_))


def _imbalanced(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.12).astype(int)                         # imbalanced, like the data
    return y, np.clip(y * 0.25 + rng.random(n) * 0.6, 0, 1)        # informative scores


def test_accuracy_first_threshold_is_the_exact_maximum():
    """No threshold with enough balanced accuracy is more accurate (brute force over all scores)."""
    y, score = _imbalanced()
    t, note = models.accuracy_first_threshold(y, score)

    def rates(th):
        p = score >= th
        rec, fpr = p[y == 1].mean(), p[y == 0].mean()
        return (p == y).mean(), (rec + 1 - fpr) / 2
    acc, bal = rates(t)
    assert bal >= C.SELECT_MIN_BALANCED_ACCURACY - 1e-9
    every = [rates(th) for th in np.unique(score)]
    assert acc == pytest.approx(max(a for a, b in every if b >= C.SELECT_MIN_BALANCED_ACCURACY - 1e-9))
    assert max(a for a, _ in every) >= acc                          # the unguarded maximum
    assert note == ("ok" if acc >= C.MIN_ACCURACY else "accuracy_below_minimum")


def test_accuracy_first_threshold_guard_not_met():
    rng = np.random.default_rng(1)
    y, score = rng.integers(0, 2, 2000), rng.random(2000)           # uninformative
    assert models.accuracy_first_threshold(y, score, min_balanced_accuracy=0.9)[1] == "guard_not_met"


def test_history_rule_v3_still_reproducible():
    y, score = _imbalanced()
    t, _ = models.accuracy_priority_threshold(y, score)
    curve = models.threshold_curve(y, score)
    ok = curve[(curve["recall"] >= C.V3_MIN_RECALL) & (curve["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY)]
    assert curve[curve["threshold"] == t]["accuracy"].iloc[0] == ok["accuracy"].max()


def test_best_f1_threshold_in_grid():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 500)
    t = models.best_f1_threshold(y, rng.random(500))
    assert t in models.THRESHOLD_GRID


def test_baseline_selection_uses_validation_tables_only():
    import importlib.util
    import pandas as pd
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "baseline", Path(__file__).resolve().parents[1] / "scripts" / "02_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys = ["a_with", "a_without", "b_without", "c_without", "dummy"]
    table = pd.DataFrame({"key": keys, "protected": ["with"] + ["without"] * 4,
                          "family": ["tuned", "tuned", "tuned", "ensemble", "reference"],
                          "accuracy": [0.90, 0.870, 0.864, 0.86, 0.886],
                          "age_accuracy": [0.90, 0.861, 0.867, np.nan, 0.886],
                          "age_worst_EO": [0.01, 0.01, 0.04, np.nan, 0.0]})
    # a_with has protected inputs, the dummy is a reference, c_without meets the criteria with no
    # thresholds. b_without wins with age thresholds although a_without is better with one threshold.
    assert mod.select_baseline(table)["key"] == "b_without"
