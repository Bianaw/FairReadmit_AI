"""Performance and fairness metrics, overall and per protected group.

Implemented with numpy/sklearn so every number is traceable for the report;
cross-checked against `fairlearn.metrics` in scripts/02_baseline.py and tests.

Conventions: positive class (1) = readmitted within 30 days.
* TPR / recall   = TP / (TP + FN)   share of truly high-risk patients we catch
* FNR            = FN / (TP + FN)   high-risk patients we miss (the costly error)
* FPR            = FP / (FP + TN)   low-risk patients flagged unnecessarily
* precision      = TP / (TP + FP)
* selection rate = share predicted positive (demographic parity / disparate impact)

A metric whose denominator is 0 is returned as NaN ("undefined"), never as 0,
so that an undefined value cannot masquerade as a perfect or terrible score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from . import config as C


def _div(a, b) -> float:
    return float(a) / float(b) if b else float("nan")


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Standard metrics for one set of predictions (NaN where undefined)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pos, neg = tp + fn, tn + fp
    tpr, tnr = _div(tp, pos), _div(tn, neg)
    out = {
        "n": len(y_true), "positives": int(pos), "negatives": int(neg),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "base_rate": _div(pos, len(y_true)),
        "selection_rate": _div(tp + fp, len(y_true)),
        "accuracy": _div(tp + tn, len(y_true)),
        "balanced_accuracy": (tpr + tnr) / 2,
        "precision": _div(tp, tp + fp),
        "recall_TPR": tpr,
        "FNR": _div(fn, pos),
        "FPR": _div(fp, neg),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float("nan"), "pr_auc": float("nan"),
    }
    if y_score is not None and pos and neg:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def wilson_ci(k, n, z: float = 1.96):
    """95% Wilson score interval for a proportion k/n (vectorised, NaN if n=0)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def is_stable(positives, negatives, group=None) -> bool:
    """Enough positives and negatives for rates to mean something, and a real
    demographic group (race 'Unknown' is missing data, not a group)."""
    return bool(positives >= C.MIN_POSITIVES_FOR_STABLE
                and negatives >= C.MIN_NEGATIVES_FOR_STABLE
                and group != C.UNKNOWN_RACE)


def by_group(y_true, y_pred, y_score, groups) -> pd.DataFrame:
    """Per-group confusion matrix and metrics for one protected attribute."""
    name = getattr(groups, "name", None)
    groups = np.asarray(groups).astype(str)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_score = None if y_score is None else np.asarray(y_score)
    rows = {}
    for g in pd.unique(groups):
        m = groups == g
        rows[g] = classification_metrics(y_true[m], y_pred[m],
                                         None if y_score is None else y_score[m])
    df = pd.DataFrame(rows).T
    order = [g for g in C.GROUP_ORDER.get(name, []) if g in df.index]
    df = df.loc[order + [g for g in df.index if g not in order]]
    df["stable"] = [is_stable(p, n, g) for g, p, n in
                    zip(df.index, df["positives"], df["negatives"])]
    df["recall_ci_low"], df["recall_ci_high"] = wilson_ci(df["TP"], df["positives"])
    df["FPR_ci_low"], df["FPR_ci_high"] = wilson_ci(df["FP"], df["negatives"])
    df.index.name = name
    return df


def _gap(s: pd.Series) -> float:
    s = s.astype(float).dropna()
    return float(s.max() - s.min()) if len(s) >= 2 else float("nan")


def fairness_summary(group_df: pd.DataFrame, stable_only: bool = False) -> dict:
    """Collapse a per-group table into the stage-B fairness metrics.

    Gaps are max - min over groups where the metric is defined; with fewer than
    two such groups the gap is NaN and a note says why. 0 means equal rates
    (1 for the DI ratio).
    * TPR gap = Equal Opportunity difference (= FNR gap)
    * equalized_odds_difference = max(TPR gap, FPR gap)
    * demographic_parity_difference = selection-rate gap
    * disparate_impact_ratio = min / max selection rate (< 0.8 fails the "80% rule")
    """
    g = group_df[group_df["stable"].astype(bool)] if stable_only else group_df
    out = {"groups_compared": len(g), "groups": ", ".join(map(str, g.index)), "note": ""}
    if len(g) < 2:
        out["note"] = "fewer than 2 groups with enough data: gaps undefined"
    tpr_gap, fpr_gap = _gap(g["recall_TPR"]), _gap(g["FPR"])
    sr = g["selection_rate"].astype(float)
    out.update({
        "TPR_gap": tpr_gap,
        "equal_opportunity_difference": tpr_gap,
        "FNR_gap": _gap(g["FNR"]),
        "FPR_gap": fpr_gap,
        "equalized_odds_difference": (np.nan if np.isnan(tpr_gap) or np.isnan(fpr_gap)
                                      else max(tpr_gap, fpr_gap)),
        "demographic_parity_difference": _gap(sr),
        "disparate_impact_ratio": (_div(sr.min(), sr.max()) if len(sr) >= 2
                                   else float("nan")),
    })
    rec = g["recall_TPR"].astype(float).dropna()
    out["worst_recall_group"] = rec.idxmin() if len(rec) else None
    out["best_recall_group"] = rec.idxmax() if len(rec) else None
    if len(sr) >= 2 and sr.max() == 0:
        out["note"] = "nobody predicted positive: disparate impact undefined"
    return out


def full_report(y_true, y_pred, y_score, df_eval: pd.DataFrame,
                attributes=C.PROTECTED):
    """Overall metrics + per-group tables + fairness summaries.

    Returns (overall: dict, per_group: {attr: DataFrame}, summary: DataFrame).
    The summary holds one row per (attribute, scope), scope in
    {'all groups', 'stable groups'}.
    """
    overall = classification_metrics(y_true, y_pred, y_score)
    per_group, rows = {}, []
    for attr in attributes:
        per_group[attr] = by_group(y_true, y_pred, y_score, df_eval[attr].rename(attr))
        for scope, stable in (("all groups", False), ("stable groups", True)):
            rows.append({"attribute": attr, "scope": scope,
                         **fairness_summary(per_group[attr], stable_only=stable)})
    return overall, per_group, pd.DataFrame(rows)


def fairlearn_crosscheck(y_true, y_pred, sensitive, group_df: pd.DataFrame):
    """Compare our all-groups EO and DP differences with fairlearn's.

    Run only when TPR and FPR are defined for every group. Returns None when
    skipped, True when the numbers match, raises AssertionError otherwise.
    """
    try:
        from fairlearn.metrics import (demographic_parity_difference,
                                       equalized_odds_difference)
    except ImportError:
        return None
    if group_df[["recall_TPR", "FPR"]].astype(float).isna().any().any():
        return None
    ours = fairness_summary(group_df)
    eo = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
    dp = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    assert abs(eo - ours["equalized_odds_difference"]) < 1e-9, (eo, ours)
    assert abs(dp - ours["demographic_parity_difference"]) < 1e-9, (dp, ours)
    return True
