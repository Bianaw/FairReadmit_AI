"""Stage B model search: building blocks (feature handling, model zoo, threshold scenarios).

Used by scripts/05_model_improvement.py, 07_ensembles.py and 02_baseline.py.
Nothing here changes the dataset, the split or the target.

* feature engineering  : `add_engineered_features` - row-wise, from information
                          recorded during or before the stay (known at discharge)
* categorical handling : one-hot (stage B), native categories (LightGBM /
                          CatBoost) or target encoding (cross-fitted, train only)
* model zoo            : `make_estimator` - dummy, logreg, xgboost, lightgbm,
                          catboost, random forest, extra trees, all as Pipelines
* thresholds           : `threshold_table` - accuracy, recall, precision, FPR and
                          fairness gaps at every threshold, and the scenario rules
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from . import config as C
from . import data as _data
from .data import feature_columns

# ======================================================================= features
ENGINEERED_NUMERIC = C.ENGINEERED     # defined in config, built in data (stage A)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kept for the model-search scripts: see data.add_engineered_features."""
    return _data.add_engineered_features(df)


def features(include_protected: bool, engineered: bool) -> list[str]:
    cols = feature_columns(include_protected)
    return cols + ENGINEERED_NUMERIC if engineered else cols


def _split_cols(cols):
    cat = [c for c in cols if c in C.CATEGORICAL]
    num = [c for c in cols if c not in C.CATEGORICAL]
    return cat, num


class CategoryDtype(BaseEstimator, TransformerMixin):
    """Cast categorical columns to pandas 'category' with the categories seen
    in TRAIN (unseen values -> NaN). LightGBM uses them natively."""

    def __init__(self, cat_cols=()):
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        self.categories_ = {c: sorted(X[c].astype(str).unique()) for c in self.cat_cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        return X

    def set_output(self, *, transform=None):
        return self


def preprocessor(cols, encoding: str, scale: bool):
    """encoding in {'onehot', 'target', 'native', 'native_str'}."""
    cat, num = _split_cols(cols)
    if encoding == "onehot":
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
            ("num", StandardScaler() if scale else "passthrough", num)])
    if encoding == "target":
        # sklearn's TargetEncoder cross-fits internally on the data given to fit
        # (TRAIN only), so a row's own label never encodes its category.
        return ColumnTransformer([
            ("cat", TargetEncoder(target_type="binary", random_state=C.SEED), cat),
            ("num", StandardScaler() if scale else "passthrough", num)])
    if encoding == "native":
        return CategoryDtype(cat)
    if encoding == "native_str":     # CatBoost: raw strings, cat_features by name
        return "passthrough"
    raise ValueError(encoding)


# ======================================================================= models
ALGORITHMS = {
    "dummy_most_frequent": "Dummy (most frequent)",
    "dummy_stratified": "Dummy (stratified random)",
    "logreg": "Logistic Regression",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
}
DEFAULT_ENCODING = {"logreg": "onehot", "xgboost": "onehot", "lightgbm": "native",
                    "catboost": "native_str", "random_forest": "onehot",
                    "extra_trees": "onehot", "dummy_most_frequent": "onehot",
                    "dummy_stratified": "onehot"}
N_JOBS = 4


def make_estimator(algo: str, params: dict | None, cols: list[str],
                   encoding: str | None = None) -> Pipeline:
    params = dict(params or {})
    encoding = encoding or DEFAULT_ENCODING[algo]
    cat, _ = _split_cols(cols)
    if algo == "dummy_most_frequent":
        est = DummyClassifier(strategy="most_frequent")
    elif algo == "dummy_stratified":
        est = DummyClassifier(strategy="stratified", random_state=C.SEED)
    elif algo == "logreg":
        est = LogisticRegression(max_iter=4000, solver="saga" if params.get("l1_ratio") else "lbfgs",
                                 **params)
    elif algo == "xgboost":
        from xgboost import XGBClassifier
        base = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8)
        base.update(params)
        est = XGBClassifier(**base, eval_metric="logloss", random_state=C.SEED, n_jobs=N_JOBS)
    elif algo == "lightgbm":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(**params, random_state=C.SEED, n_jobs=N_JOBS, verbose=-1)
    elif algo == "catboost":
        from catboost import CatBoostClassifier
        est = CatBoostClassifier(**params, cat_features=cat if encoding == "native_str" else None,
                                 random_seed=C.SEED, thread_count=N_JOBS, verbose=0,
                                 allow_writing_files=False)
    elif algo == "random_forest":
        est = RandomForestClassifier(**params, random_state=C.SEED, n_jobs=N_JOBS)
    elif algo == "extra_trees":
        est = ExtraTreesClassifier(**params, random_state=C.SEED, n_jobs=N_JOBS)
    else:
        raise ValueError(algo)
    pipe = Pipeline([("prep", preprocessor(cols, encoding, scale=algo == "logreg")),
                     ("clf", est)])
    pipe.features_ = list(cols)
    return pipe


# Random-search spaces (sampled with a fixed seed). Class weights and
# regularisation are part of every space.
def search_space(algo: str, pos_ratio: float):
    rng = np.random.default_rng(C.SEED)

    class _R:  # choice() that keeps python types (np.choice turns [None, 12] into strings)
        uniform, integers = rng.uniform, rng.integers

        @staticmethod
        def choice(options):
            return options[int(rng.integers(len(options)))]
    r = _R()
    spw = [1.0, float(np.sqrt(pos_ratio)), float(pos_ratio)]  # negatives / positives
    if algo == "logreg":
        return lambda: {"C": float(10 ** r.uniform(-3, 1)),
                        "class_weight": r.choice([None, "balanced"]),
                        "l1_ratio": float(r.choice([0.0, 0.0, 1.0]))}
    if algo == "xgboost":
        return lambda: {"n_estimators": int(r.choice([200, 400, 700])),
                        "max_depth": int(r.integers(3, 8)),
                        "learning_rate": float(r.choice([0.02, 0.03, 0.05, 0.08])),
                        "min_child_weight": float(r.choice([1, 5, 10, 20])),
                        "subsample": float(r.uniform(0.6, 1.0)),
                        "colsample_bytree": float(r.uniform(0.5, 1.0)),
                        "reg_lambda": float(10 ** r.uniform(-1, 1.5)),
                        "reg_alpha": float(r.choice([0, 0.1, 1.0])),
                        "scale_pos_weight": float(r.choice(spw))}
    if algo == "lightgbm":
        return lambda: {"n_estimators": int(r.choice([300, 600, 900])),
                        "learning_rate": float(r.choice([0.02, 0.03, 0.05])),
                        "num_leaves": int(r.choice([15, 31, 63])),
                        "min_child_samples": int(r.choice([20, 50, 100, 200])),
                        "subsample": float(r.uniform(0.6, 1.0)), "subsample_freq": 1,
                        "colsample_bytree": float(r.uniform(0.5, 1.0)),
                        "reg_lambda": float(10 ** r.uniform(-1, 1.5)),
                        "cat_smooth": float(r.choice([10, 30, 100])),
                        "scale_pos_weight": float(r.choice(spw))}
    if algo == "catboost":
        return lambda: {"iterations": int(r.choice([300, 500])),
                        "depth": int(r.integers(4, 8)),
                        "learning_rate": float(r.choice([0.03, 0.05, 0.08])),
                        "l2_leaf_reg": float(10 ** r.uniform(0, 1.3)),
                        "scale_pos_weight": float(r.choice(spw))}
    if algo in ("random_forest", "extra_trees"):
        return lambda: {"n_estimators": int(r.choice([300, 500])),
                        "max_depth": r.choice([None, 12, 20]),
                        "min_samples_leaf": int(r.choice([5, 10, 20, 50])),
                        "max_features": r.choice(["sqrt", 0.2, 0.35]),
                        "class_weight": r.choice([None, "balanced_subsample"])}
    raise ValueError(algo)


def clean_params(p: dict) -> dict:
    """numpy scalars -> python (json / sklearn friendly); 'None' strings -> None."""
    out = {}
    for k, v in p.items():
        if isinstance(v, np.generic):
            v = v.item()
        if v == "None":
            v = None
        out[k] = v
    return out


# ======================================================================= thresholds
GRID = np.round(np.arange(0.005, 0.996, 0.005), 3)


def _gap(a):
    """max - min over groups, per threshold column (NaN rows ignored)."""
    return np.nanmax(a, axis=0) - np.nanmin(a, axis=0)


def threshold_table(y, score, df_eval, grid=GRID, attrs=C.PROTECTED) -> pd.DataFrame:
    """Every metric at every threshold, vectorised. Fairness gaps are over
    STABLE groups (>= 30 positives and negatives in df_eval; race 'Unknown'
    excluded), the same rule as stages B and C."""
    from .metrics import is_stable
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    pred = score[None, :] >= grid[:, None]
    P, N = int(y.sum()), int((1 - y).sum())
    tp = (pred & (y == 1)).sum(1)
    fp = (pred & (y == 0)).sum(1)
    fn, tn = P - tp, N - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "threshold": grid, "accuracy": (tp + tn) / len(y),
            "recall": tp / P, "FPR": fp / N, "FNR": fn / P,
            "precision": np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan),
            "f1": 2 * tp / (2 * tp + fp + fn), "selection_rate": (tp + fp) / len(y),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn})
        out["balanced_accuracy"] = (out["recall"] + (1 - out["FPR"])) / 2
        worst = np.zeros(len(grid))
        for a in attrs:
            g = np.asarray(df_eval[a]).astype(str)
            tprs, fprs, srs = [], [], []
            for v in pd.unique(g):
                m = g == v
                p, n = int(y[m].sum()), int((1 - y[m]).sum())
                if not is_stable(p, n, v):
                    continue
                pm = pred[:, m]
                tprs.append((pm & (y[m] == 1)).sum(1) / p)
                fprs.append((pm & (y[m] == 0)).sum(1) / n)
                srs.append(pm.mean(1))
            tprs, fprs, srs = map(np.array, (tprs, fprs, srs))
            eopp, fgap = _gap(tprs), _gap(fprs)
            out[f"EO_{a}"] = np.maximum(eopp, fgap)
            out[f"EOpp_{a}"] = eopp
            out[f"DP_{a}"] = _gap(srs)
            mx = srs.max(0)
            out[f"DI_{a}"] = np.where(mx > 0, srs.min(0) / np.where(mx > 0, mx, 1), np.nan)
            worst = np.maximum(worst, np.nan_to_num(out[f"EO_{a}"].to_numpy(), nan=0))
        out["worst_EO"] = worst
    return out


# Threshold scenarios, applied to the VALIDATION threshold table. They describe
# the accuracy / recall trade-off of a score. "accuracy_priority" is version 3 of the
# project rule (history, config.V3_*); the active rule is models.accuracy_first_threshold.
SCENARIOS = {
    "accuracy_priority": f"highest accuracy with recall >= {C.V3_MIN_RECALL:.2f} and balanced "
                         f"accuracy >= {C.MIN_BALANCED_ACCURACY:.2f} (rule version 3, history)",
    "max_accuracy": "highest accuracy (ties -> highest recall), no guard",
    "acc90_max_recall": "accuracy >= 0.90, then highest recall (may be infeasible)",
    "acc85_max_recall": "accuracy >= 0.85, then highest recall",
    "acc80_max_recall": "accuracy >= 0.80, then highest recall",
    "best_f1": "highest F1",
    "best_balanced_accuracy": "highest balanced accuracy",
}


def pick_threshold(tab: pd.DataFrame, scenario: str):
    """Returns (row, feasible). An infeasible scenario returns the closest row
    (max accuracy for accuracy targets, max balanced accuracy for the project rule)."""
    t = tab.dropna(subset=["accuracy", "recall"])
    if scenario == "accuracy_priority":
        ok = t[(t["recall"] >= C.V3_MIN_RECALL) & (t["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY)]
        if ok.empty:
            return t.loc[t["balanced_accuracy"].idxmax()], False
        return ok.sort_values(["accuracy", "recall"], ascending=False).iloc[0], True
    if scenario == "max_accuracy":
        return t.sort_values(["accuracy", "recall"], ascending=False).iloc[0], True
    if scenario in ("acc80_max_recall", "acc85_max_recall", "acc90_max_recall"):
        floor = {"acc80_max_recall": 0.80, "acc85_max_recall": 0.85, "acc90_max_recall": 0.90}[scenario]
        ok = t[t["accuracy"] >= floor]
        if ok.empty:
            return t.sort_values("accuracy", ascending=False).iloc[0], False
        # a "positive" prediction must exist, otherwise recall is 0 by construction
        return ok.sort_values(["recall", "accuracy"], ascending=False).iloc[0], bool(
            ok["recall"].max() > 0)
    if scenario == "best_f1":
        return t.loc[t["f1"].idxmax()], True
    if scenario == "best_balanced_accuracy":
        return t.loc[t["balanced_accuracy"].idxmax()], True
    raise ValueError(scenario)


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean()
                     for k in range(bins) if (b == k).any()))


# ======================================================================= ensembles
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class LogitEnsemble:
    """Ensemble of FITTED pipelines that share the same input columns.

    mode='logit': p = sigmoid(intercept + sum_k w_k * logit(p_k)). With equal
                  weights summing to 1 and intercept 0 this is soft voting in
                  log-odds; with weights / intercept from a logistic regression
                  fitted on OUT-OF-FOLD member scores (train only) it is stacking.
                  Log-odds are additive, so per-member explanations combine
                  exactly: contribution = sum_k w_k * contribution_k.
    mode='prob' : p = sum_k w_k * p_k (classic soft voting on probabilities).
    """

    def __init__(self, members: dict, weights: dict, intercept: float = 0.0, mode: str = "logit"):
        self.members, self.weights = dict(members), dict(weights)
        self.intercept, self.mode = float(intercept), mode
        cols = [list(p.features_) for p in self.members.values()]
        assert all(c == cols[0] for c in cols), "members must share their input columns"
        self.features_ = cols[0]
        self.classes_ = np.array([0, 1])

    def fit(self, X, y, clf__sample_weight=None):
        """Refit every member on (X, y) (optionally with sample weights); the
        combination weights stay as they were chosen (out-of-fold, on TRAIN)."""
        kw = {} if clf__sample_weight is None else {"clf__sample_weight": clf__sample_weight}
        for p in self.members.values():
            p.fit(X[p.features_], y, **kw)
        return self

    def member_scores(self, X) -> dict:
        return {k: np.asarray(p.predict_proba(X[p.features_])[:, 1], float)
                for k, p in self.members.items()}

    def predict_proba(self, X):
        s = self.member_scores(X)
        if self.mode == "prob":
            p = sum(self.weights[k] * s[k] for k in s)
        else:
            z = self.intercept + sum(self.weights[k] * _logit(s[k]) for k in s)
            p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
