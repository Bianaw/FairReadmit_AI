"""Model factories, threshold rules, training and persistence.

Every model is a scikit-learn Pipeline (preprocessing + estimator). All
preprocessing (one-hot categories, rare-category grouping, scaling) is fitted
inside `Pipeline.fit`, i.e. on the training split only.

Extension points for stage C:
  * pre-processing  -> resample the training frame before `fit`
  * in-processing   -> `fit(..., sample_weight=w)` or a fairlearn wrapper
  * post-processing -> per-group thresholds on `predict_proba`
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .data import feature_columns

MODEL_NAMES = {"logreg": "Logistic regression", "xgboost": "XGBoost"}


def _preprocessor(features: list[str]) -> ColumnTransformer:
    cat = [c for c in features if c in C.CATEGORICAL]
    num = [c for c in features if c in C.NUMERIC]
    return ColumnTransformer([
        # Categories seen < 20 times in TRAIN are merged into one "infrequent" column.
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
        ("num", StandardScaler(), num),
    ])


def make_model(name: str, include_protected: bool = True) -> Pipeline:
    """Untrained pipeline. name in {'logreg', 'xgboost'}.

    Baseline on purpose: no class weights, no resampling, no weighted loss.
    """
    features = feature_columns(include_protected)
    if name == "logreg":
        est = LogisticRegression(max_iter=3000, C=1.0)
    elif name == "xgboost":
        est = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=C.SEED, n_jobs=-1)
    else:
        raise ValueError(f"unknown model {name!r}")
    pipe = Pipeline([("prep", _preprocessor(features)), ("clf", est)])
    pipe.features_ = features
    return pipe


def make_from_selection(sel: dict):
    """Untrained base model described by outputs/tables/selected_baseline.json
    (stage B): a classical stage-B pipeline, a tuned model-search pipeline or an
    ensemble of tuned pipelines. Stage C builds every candidate from it."""
    if sel.get("family", "classical baseline") == "classical baseline":
        key = {"XGBoost": "xgboost", "Logistic regression": "logreg"}.get(sel["model"], sel.get("algorithm"))
        return make_model(key, include_protected=sel["protected_attributes"] == "with")
    from . import improvement as I
    cols = list(sel["input_features"])
    if sel["algorithm"] == "ensemble":
        tuned = sel["member_params"]
        members = {a: I.make_estimator(a, tuned[a], cols) for a in sel["members"]}
        p = sel["params"]
        return I.LogitEnsemble(members, p["weights"], p.get("intercept") or 0.0,
                               mode="prob" if p["kind"] == "vote_prob" else "logit")
    return I.make_estimator(sel["algorithm"], sel["params"], cols, sel["encoding"])


MODEL_TYPE = {"xgboost": "XGBoost", "logreg": "Logistic regression", "catboost": "CatBoost",
              "lightgbm": "LightGBM", "random_forest": "Random Forest", "extra_trees": "Extra Trees"}


def describe(sel: dict) -> str:
    """Human-readable model type of the stage-B selection."""
    if sel.get("family", "classical baseline") == "classical baseline":
        return f"{sel['model']} (scikit-learn Pipeline: one-hot + scaling)"
    if sel["algorithm"] == "ensemble":
        return sel["model"]
    feats = " + engineered features" if "engineered" in sel.get("features", "") else ""
    enc = {"native_str": "native categorical handling", "native": "native categories",
           "onehot": "one-hot encoding", "target": "target encoding"}.get(sel.get("encoding"), "")
    return f"{MODEL_TYPE.get(sel['algorithm'], sel['algorithm'])} (tuned, {enc}{feats})"


def fit(pipe: Pipeline, df_train, sample_weight=None) -> Pipeline:
    kw = {} if sample_weight is None else {"clf__sample_weight": sample_weight}
    pipe.fit(df_train[pipe.features_], df_train[C.TARGET], **kw)
    return pipe


def predict_proba(pipe: Pipeline, df) -> np.ndarray:
    return pipe.predict_proba(df[pipe.features_])[:, 1]


def predict(pipe: Pipeline, df, threshold: float) -> np.ndarray:
    return (predict_proba(pipe, df) >= threshold).astype(int)


# ----------------------------------------------------------------- thresholds
THRESHOLD_GRID = np.round(np.arange(0.01, 0.996, 0.005), 3)


def threshold_curve(y_true, y_score, grid=THRESHOLD_GRID):
    """Accuracy, balanced accuracy, recall, FPR, precision, F1 at each candidate
    threshold (validation only)."""
    import pandas as pd
    y_true = np.asarray(y_true).astype(int)
    rows = []
    for t in grid:
        tn, fp, fn, tp = confusion_matrix(y_true, y_score >= t, labels=[0, 1]).ravel()
        rec = tp / (tp + fn) if tp + fn else np.nan
        fpr = fp / (fp + tn) if fp + tn else np.nan
        rows.append({"threshold": t,
                     "accuracy": (tp + tn) / len(y_true),
                     "balanced_accuracy": (rec + 1 - fpr) / 2,
                     "recall": rec, "FNR": fn / (tp + fn) if tp + fn else np.nan, "FPR": fpr,
                     "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                     "selection_rate": (tp + fp) / len(y_true)})
    return pd.DataFrame(rows)


def best_f1_threshold(y_true, y_score) -> float:
    """Global threshold maximising F1 on the validation set (comparison rule)."""
    c = threshold_curve(y_true, y_score)
    return float(c.loc[c["f1"].idxmax(), "threshold"])


def accuracy_first_threshold(y_true, y_score, min_balanced_accuracy=C.SELECT_MIN_BALANCED_ACCURACY,
                             min_accuracy=C.MIN_ACCURACY):
    """Active rule for ONE threshold (config.THRESHOLD_RULE): the highest accuracy with
    balanced accuracy >= min_balanced_accuracy, over every score of a positive patient
    (exact, no grid). Performance only: the fairness gap is measured afterwards.

    Returns (threshold, note): 'ok', or 'accuracy_below_minimum' / 'guard_not_met' (then the
    threshold with the highest balanced accuracy)."""
    y, s = np.asarray(y_true).astype(int), np.asarray(y_score, float)
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    cuts = np.unique(pos)
    tpr = 1 - np.searchsorted(pos, cuts) / len(pos)
    fp = len(neg) - np.searchsorted(neg, cuts)
    acc = (tpr * len(pos) + len(neg) - fp) / len(y)
    bal = (tpr + 1 - fp / len(neg)) / 2
    ok = np.flatnonzero(bal >= min_balanced_accuracy - 1e-9)
    if len(ok):
        j = ok[np.lexsort((-tpr[ok], -np.round(acc[ok], 9)))[0]]
        note = "ok" if acc[j] >= min_accuracy - 1e-9 else "accuracy_below_minimum"
    else:
        j, note = int(bal.argmax()), "guard_not_met"
    # half-way to the next lower score: same decisions, not glued to one patient
    alls = np.unique(s)
    k = np.searchsorted(alls, cuts[j])
    lo = alls[k - 1] if k else -np.inf
    mid = (lo + cuts[j]) / 2 if k else cuts[j]
    t = next((round(mid, d) for d in range(3, 9) if lo < round(mid, d) <= cuts[j]), mid)
    return float(t), note


def passes_guard(recall, balanced_accuracy, min_recall=C.V3_MIN_RECALL,
                 min_balanced_accuracy=C.MIN_BALANCED_ACCURACY):
    """HISTORY (rule version 3, scripts 05 / 07 / 08): recall and balanced-accuracy guard."""
    return (np.asarray(recall) >= min_recall) & (np.asarray(balanced_accuracy) >= min_balanced_accuracy)


def accuracy_priority_threshold(y_true, y_score, min_recall=C.V3_MIN_RECALL,
                                min_balanced_accuracy=C.MIN_BALANCED_ACCURACY):
    """HISTORY: rule version 3 (config.V3_*), used by the model-search scripts only.

    1. Candidates: thresholds whose validation recall >= min_recall and balanced
       accuracy >= min_balanced_accuracy (the quality guard).
    2. Pick the candidate with the highest accuracy; ties -> higher recall.
    Returns (threshold, note): note is 'accuracy_target_met' when that accuracy
    reaches config.V3_ACCURACY_TARGET, otherwise 'accuracy_target_not_met'.
    If no threshold passes the guard: the threshold with the highest balanced
    accuracy and the note 'guard_not_met'.
    """
    c = threshold_curve(y_true, y_score)
    ok = c[passes_guard(c["recall"], c["balanced_accuracy"], min_recall, min_balanced_accuracy)]
    if ok.empty:
        return float(c.loc[c["balanced_accuracy"].idxmax(), "threshold"]), "guard_not_met"
    row = ok.sort_values(["accuracy", "recall"], ascending=False).iloc[0]
    note = "accuracy_target_met" if row["accuracy"] >= C.V3_ACCURACY_TARGET else "accuracy_target_not_met"
    return float(row["threshold"]), note


# ----------------------------------------------------------------- persistence
def input_schema(train, features) -> dict:
    """What a user of the saved model may enter, learned from TRAIN only:
    the categories of every categorical input and the mean of every numeric
    input (form starting values). Stored with the final model so the app does
    not depend on the preprocessing of a particular algorithm."""
    cat = [f for f in features if f in C.CATEGORICAL]
    num = [f for f in features if f not in C.CATEGORICAL]
    return {"categories": {f: sorted(train[f].astype(str).unique()) for f in cat},
            "numeric_means": {f: float(train[f].mean()) for f in num}}


def save(pipe: Pipeline, name: str, thresholds: dict, input_schema: dict | None = None) -> None:
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    obj = {"pipeline": pipe, "features": pipe.features_, "thresholds": thresholds}
    if input_schema is not None:
        obj["input_schema"] = input_schema
    joblib.dump(obj, C.MODEL_DIR / f"{name}.joblib")


def load(name: str) -> dict:
    return joblib.load(C.MODEL_DIR / f"{name}.joblib")
