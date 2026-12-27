"""Performance and fairness metrics on hand-checkable examples."""
import math

import numpy as np
import pandas as pd

from readmission_fairness import metrics

#          TP TP FN FP TN TN
Y_TRUE = [1, 1, 1, 0, 0, 0]
Y_PRED = [1, 1, 0, 1, 0, 0]


def test_classification_metrics_known_values():
    m = metrics.classification_metrics(Y_TRUE, Y_PRED)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (2, 1, 1, 2)
    assert math.isclose(m["recall_TPR"], 2 / 3)
    assert math.isclose(m["FNR"], 1 / 3)
    assert math.isclose(m["FPR"], 1 / 3)
    assert math.isclose(m["precision"], 2 / 3)
    assert math.isclose(m["f1"], 2 / 3)
    assert math.isclose(m["accuracy"], 4 / 6)
    assert math.isclose(m["recall_TPR"] + m["FNR"], 1)


def test_undefined_metrics_are_nan_not_zero():
    m = metrics.classification_metrics([0, 0, 0], [0, 0, 0], [0.1, 0.2, 0.3])
    assert math.isnan(m["recall_TPR"]) and math.isnan(m["FNR"])
    assert math.isnan(m["precision"])           # nobody predicted positive
    assert math.isnan(m["roc_auc"])             # one class only
    assert m["FPR"] == 0


def _two_groups():
    y = np.array([1, 1, 0, 0] * 50 + [1, 1, 0, 0] * 50)
    p = np.array([1, 1, 1, 0] * 50 + [1, 0, 0, 0] * 50)    # A: TPR 1, FPR .5 / B: TPR .5, FPR 0
    g = pd.Series(["A"] * 200 + ["B"] * 200, name="grp")
    return y, p, g


def test_by_group_and_gaps():
    y, p, g = _two_groups()
    tab = metrics.by_group(y, p, None, g)
    assert tab.loc["A", "recall_TPR"] == 1 and tab.loc["B", "recall_TPR"] == 0.5
    assert {"TP", "FP", "FN", "TN", "positives", "negatives"} <= set(tab.columns)
    s = metrics.fairness_summary(tab)
    assert math.isclose(s["TPR_gap"], 0.5)
    assert math.isclose(s["FNR_gap"], 0.5)
    assert math.isclose(s["FPR_gap"], 0.5)
    assert math.isclose(s["equalized_odds_difference"], 0.5)
    assert math.isclose(s["equal_opportunity_difference"], s["TPR_gap"])
    assert math.isclose(s["demographic_parity_difference"], 0.75 - 0.25)
    assert math.isclose(s["disparate_impact_ratio"], 0.25 / 0.75)


def test_matches_fairlearn():
    y, p, g = _two_groups()
    tab = metrics.by_group(y, p, None, g)
    assert metrics.fairlearn_crosscheck(y, p, g, tab) in (True, None)


def test_small_and_unknown_groups_flagged_unstable():
    y = np.array([1] * 40 + [0] * 40 + [1] * 5 + [0] * 5 + [1] * 40 + [0] * 40)
    p = y.copy()
    g = pd.Series(["Big"] * 80 + ["Tiny"] * 10 + ["Unknown"] * 80, name="race")
    tab = metrics.by_group(y, p, None, g)
    assert tab.loc["Big", "stable"]
    assert not tab.loc["Tiny", "stable"]
    assert not tab.loc["Unknown", "stable"]      # missing race is not a group


def test_not_enough_stable_groups_gives_nan_and_note():
    y = np.array([1] * 40 + [0] * 40 + [1] * 5 + [0] * 5)
    g = pd.Series(["Big"] * 80 + ["Tiny"] * 10, name="x")
    tab = metrics.by_group(y, y, None, g)
    s = metrics.fairness_summary(tab, stable_only=True)
    assert math.isnan(s["equalized_odds_difference"])
    assert s["note"]


def test_gap_ignores_groups_where_metric_undefined():
    y = np.array([1, 0] * 50 + [0] * 100)        # group B has no positives
    p = np.array([1, 0] * 50 + [0] * 100)
    g = pd.Series(["A"] * 100 + ["B"] * 100, name="x")
    tab = metrics.by_group(y, p, None, g)
    assert math.isnan(tab.loc["B", "recall_TPR"])
    s = metrics.fairness_summary(tab)
    assert math.isnan(s["TPR_gap"])              # only one group defined
    assert metrics.fairlearn_crosscheck(y, p, g, tab) is None   # skipped, not wrong


def test_wilson_ci_contains_estimate():
    lo, hi = metrics.wilson_ci(np.array([30]), np.array([100]))
    assert lo[0] < 0.3 < hi[0]
