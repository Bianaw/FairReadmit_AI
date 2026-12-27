"""Stage C - bias-mitigation building blocks (pre / in / post-processing).

All functions are fitted or tuned on the data they are given; the stage-C
script passes them TRAIN (pre / in) or VALIDATION (post) data only.

* pre-processing  : `random_oversample`   - duplicate positives (class only, no groups)
                    `random_undersample`  - drop negatives (class only, no groups)
                    `resample`            - hybrid: over- AND under-sample so that
                                            every (group x class) cell has a target size
* in-processing   : `reweighing_weights`  - per-row sample weights by (group x class),
                                            used in the loss of the base model via `models.fit`
* post-processing : `group_thresholds_*`  - one decision threshold per group of the
                                            score of an already-trained model;
                                            `threshold_optimizer` wraps fairlearn's
                                            ThresholdOptimizer for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config as C
from .models import accuracy_first_threshold
from .threshold_search import AGES, Exact, stable_groups


# ======================================================================= groups
def group_key(df: pd.DataFrame, attrs) -> pd.Series:
    """One label per row: the attribute itself, or the intersection 'a|b|c'."""
    attrs = [attrs] if isinstance(attrs, str) else list(attrs)
    key = df[attrs[0]].astype(str)
    for a in attrs[1:]:
        key = key + "|" + df[a].astype(str)
    return key.rename("|".join(attrs))


def _cell_targets(y, groups, balance_classes: bool) -> pd.DataFrame:
    """Observed and target size of every (group, class) cell.

    * balance_classes=False (Kamiran & Calders): target = n_g * n_y / n, i.e. the
      class balance becomes the same in every group as overall (label independent
      of group), total size unchanged.
    * balance_classes=True: target = n_g / 2 per class, i.e. 50/50 classes inside
      every group (also removes the overall 1:7.8 imbalance).
    """
    y = pd.Series(np.asarray(y).astype(int), name="y")
    g = pd.Series(np.asarray(groups).astype(str), name="g")
    obs = pd.crosstab(g, y).stack().rename("observed").reset_index()
    n, n_g = len(y), g.value_counts()
    n_y = y.value_counts()
    if balance_classes:
        obs["target"] = obs["g"].map(n_g) / 2
    else:
        obs["target"] = obs["g"].map(n_g) * obs["y"].map(n_y) / n
    return obs


def reweighing_weights(y, groups, balance_classes: bool = False) -> np.ndarray:
    """Sample weight = target cell size / observed cell size (mean weight 1).

    Rows of a cell that is empty in the data cannot be weighted and do not occur.
    """
    cells = _cell_targets(y, groups, balance_classes)
    cells = cells[cells["observed"] > 0]
    w = dict(zip(zip(cells["g"], cells["y"]), cells["target"] / cells["observed"]))
    keys = zip(np.asarray(groups).astype(str), np.asarray(y).astype(int))
    out = np.array([w[k] for k in keys], dtype=float)
    return out / out.mean()


def resample(df: pd.DataFrame, attrs, balance_classes: bool = False,
             seed: int = C.SEED) -> pd.DataFrame:
    """Random over/under-sampling of each (group x class) cell to its target size.

    Cells larger than the target are sampled without replacement, smaller ones
    with replacement (duplicates). Apply to the TRAINING split only.
    """
    rng = np.random.default_rng(seed)
    groups = group_key(df, attrs).to_numpy()
    y = df[C.TARGET].to_numpy().astype(int)
    cells = _cell_targets(y, groups, balance_classes)
    parts = []
    for g, cls, obs, target in cells[["g", "y", "observed", "target"]].itertuples(index=False):
        idx = np.flatnonzero((groups == g) & (y == cls))
        if len(idx) == 0:
            continue
        k = int(round(target))
        parts.append(rng.choice(idx, size=k, replace=k > len(idx)))
    take = rng.permutation(np.concatenate(parts))
    return df.iloc[take].reset_index(drop=True)


def _class_resample(df: pd.DataFrame, ratio: float, over: bool, seed: int) -> pd.DataFrame:
    y = df[C.TARGET].to_numpy().astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not 0 < ratio <= 1 or len(pos) / len(neg) >= ratio:
        raise ValueError("ratio must be in (0, 1] and above the current positive/negative ratio")
    rng = np.random.default_rng(seed)
    if over:   # keep every row, add positives drawn with replacement
        extra = rng.choice(pos, size=int(round(ratio * len(neg))) - len(pos), replace=True)
        take = np.concatenate([pos, neg, extra])
    else:      # keep every positive, keep a random subset of negatives
        keep = rng.choice(neg, size=int(round(len(pos) / ratio)), replace=False)
        take = np.concatenate([pos, keep])
    return df.iloc[rng.permutation(take)].reset_index(drop=True)


def random_oversample(df: pd.DataFrame, ratio: float = 1.0, seed: int = C.SEED) -> pd.DataFrame:
    """Random oversampling ONLY: duplicate random positives until
    positives / negatives = ratio. No row is removed; groups are ignored.
    Apply to the TRAINING split only."""
    return _class_resample(df, ratio, over=True, seed=seed)


def random_undersample(df: pd.DataFrame, ratio: float = 1.0, seed: int = C.SEED) -> pd.DataFrame:
    """Random undersampling ONLY: drop random negatives until
    positives / negatives = ratio. No row is duplicated; groups are ignored.
    Apply to the TRAINING split only."""
    return _class_resample(df, ratio, over=False, seed=seed)


def distribution(df: pd.DataFrame, attrs=C.PROTECTED) -> pd.DataFrame:
    """Row counts per (attribute, group, class): the data before / after resampling."""
    rows = []
    for a in attrs:
        t = df.groupby([a, C.TARGET], observed=True).size()
        for (g, y), n in t.items():
            rows.append({"attribute": a, "group": str(g), "class": int(y), "n": int(n)})
    for y, n in df[C.TARGET].value_counts().items():
        rows.append({"attribute": "all", "group": "all", "class": int(y), "n": int(n)})
    return pd.DataFrame(rows)


# ======================================================================= post-processing
def apply_group_thresholds(scores, groups, thresholds: dict) -> np.ndarray:
    """Predict 1 when score >= the threshold of the row's group."""
    groups = np.asarray(groups).astype(str)
    t = np.array([thresholds[g] for g in groups], dtype=float)
    return (np.asarray(scores) >= t).astype(int)


def group_thresholds_accuracy(y, scores, groups) -> dict:
    """The one-threshold rule (models.accuracy_first_threshold) applied separately inside
    every group. No fairness criterion: shows what per-group thresholds do on their own."""
    y, scores = np.asarray(y).astype(int), np.asarray(scores)
    groups = np.asarray(groups).astype(str)
    return {g: accuracy_first_threshold(y[groups == g], scores[groups == g])[0]
            for g in pd.unique(groups)}


def group_thresholds_exact(y, scores, df, min_balanced_accuracy=C.SELECT_MIN_BALANCED_ACCURACY,
                           max_eo=C.SELECT_MAX_EO_GAP) -> dict:
    """One threshold per age group: the highest overall accuracy with balanced accuracy >=
    min_balanced_accuracy and worst-case EO gap (age, race, gender; stable groups) <= max_eo.
    Exact search over every useful threshold. Raises if no combination qualifies."""
    ex = Exact(y, scores, df, stable_groups(y, df), per_age=True)
    j, _ = ex.best(min_balanced_accuracy, max_eo)
    if j is None:
        raise ValueError("no age-threshold combination meets the selection criteria")
    return {g: ex.thr(j)[g] for g in AGES}


class _Float64Scores(ClassifierMixin, BaseEstimator):
    """Fitted-model adapter: fairlearn's ThresholdOptimizer fails with pandas 3
    when the model returns float32 probabilities (XGBoost does), so cast."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.classes_ = np.array([0, 1])          # marks it as fitted

    def fit(self, X, y, **kw):  # never called (prefit=True)
        raise NotImplementedError

    def predict(self, X):
        return self.pipe.predict(X)

    def predict_proba(self, X):
        return np.asarray(self.pipe.predict_proba(X), dtype=np.float64)


def threshold_optimizer(pipe, X_val, y_val, groups, constraints="equalized_odds",
                        objective="balanced_accuracy_score"):
    """fairlearn ThresholdOptimizer on a fitted pipeline, tuned on VALIDATION.

    Its predictions are randomised between two thresholds per group, so
    `predict` needs a random_state for reproducibility.
    """
    from fairlearn.postprocessing import ThresholdOptimizer
    to = ThresholdOptimizer(estimator=_Float64Scores(pipe), constraints=constraints, objective=objective,
                            prefit=True, predict_method="predict_proba")
    to.fit(X_val, np.asarray(y_val).astype(int), sensitive_features=np.asarray(groups).astype(str))
    return to


# ======================================================================= selection
def worst_eo(summary: pd.DataFrame, scope: str = "stable groups") -> float:
    """Worst-case EO difference: max over the audited attributes (stable groups)."""
    s = summary[summary["scope"] == scope]
    return float(s["equalized_odds_difference"].astype(float).max())


def eligibility(row, min_accuracy=C.MIN_ACCURACY, max_eo=C.MAX_EO_GAP,
                min_balanced_accuracy=C.MIN_BALANCED_ACCURACY) -> str:
    """'' when the row meets the three requirements, otherwise which ones it misses.
    Recall, precision and F1 are reported and never decide."""
    why = []
    if not row["accuracy"] >= min_accuracy - 1e-9:
        why.append(f"accuracy {row['accuracy']:.3f} < {min_accuracy:.2f}")
    if not row["balanced_accuracy"] >= min_balanced_accuracy - 1e-9:
        why.append(f"balanced accuracy {row['balanced_accuracy']:.3f} < {min_balanced_accuracy:.2f}")
    if not row["worst_EO_stable"] <= max_eo + 1e-9:
        why.append(f"Equalized Odds gap {row['worst_EO_stable']:.3f} > {max_eo:.2f}")
    return "; ".join(why)


def with_margin(row) -> bool:
    """Requirements plus the safety margin used when choosing (config.SELECT_*)."""
    return eligibility(row, max_eo=C.SELECT_MAX_EO_GAP,
                       min_balanced_accuracy=C.SELECT_MIN_BALANCED_ACCURACY) == ""


def _most_accurate(ok: pd.DataFrame) -> pd.Series:
    return ok.sort_values(["accuracy", "worst_EO_stable"], ascending=[False, True]).iloc[0]


def select_final(candidates: pd.DataFrame) -> pd.Series:
    """ONE final model (VALIDATION results only): the most accurate candidate that meets
    the requirements with the safety margin. Raises if there is none."""
    ok = candidates[candidates.apply(with_margin, axis=1)]
    if ok.empty:
        raise ValueError("no candidate meets the selection criteria")
    return _most_accurate(ok)


def select(candidates: pd.DataFrame, by: str = "approach") -> pd.DataFrame:
    """One representative per approach (VALIDATION results only): the most accurate
    candidate with margin; else the most accurate one that meets the requirements; else,
    among those accurate enough and above the balanced-accuracy limit, the smallest EO
    gap; else the highest balanced accuracy. The last two do not meet the requirements
    and are shown as such."""
    rows = []
    for _, part in candidates.groupby(by, sort=False):
        margin = part[part.apply(with_margin, axis=1)]
        meets = part[part.apply(eligibility, axis=1) == ""]
        performs = part[part.apply(lambda r: eligibility(r, max_eo=np.inf), axis=1) == ""]
        if len(margin) or len(meets):
            rows.append(_most_accurate(margin if len(margin) else meets))
        elif len(performs):
            rows.append(performs.sort_values(["worst_EO_stable", "accuracy"], ascending=[True, False]).iloc[0])
        else:
            rows.append(part.sort_values("balanced_accuracy", ascending=False).iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)
