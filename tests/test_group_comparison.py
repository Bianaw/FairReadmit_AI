"""Fairness screen: Majority vs. Minority Group Comparison.

Roles must follow the actual record counts, 'Unknown' race must never be a
group, every number must equal the stage-C per-group files, and the combined
minority row must equal the sum of its groups' confusion counts.
"""
import json
import re

import pandas as pd
import pytest

from readmission_fairness import config as C
from readmission_fairness.results import ResearchResults

pytestmark = pytest.mark.skipif(
    not (C.TABLE_DIR / "mitigation_test_by_group.csv").exists(),
    reason="stage-C result files missing (run scripts/03_mitigation.py first)")


@pytest.fixture(scope="module")
def gc():
    return ResearchResults().group_comparison()


def test_roles_follow_actual_record_counts(gc):
    for attr in ("age_group", "race", "gender"):
        rep = pd.read_csv(C.TABLE_DIR / f"eda_representation_{attr}.csv")
        real = rep[rep[attr].astype(str) != C.UNKNOWN_RACE]
        assert gc["roles"][attr]["majority"] == str(real.loc[real["n"].idxmax(), attr])
    age = gc["roles"]["age_group"]["roles"]
    assert age == {"60+": "majority", "30-60": "intermediate", "<30": "minority"}
    race = gc["roles"]["race"]
    assert race["majority"] == "Caucasian"
    assert set(race["minorities"]) == {"AfricanAmerican", "Hispanic", "Other", "Asian"}
    assert gc["roles"]["gender"]["balanced"] is True


def test_unknown_race_is_never_a_compared_group(gc):
    assert gc["roles"]["race"]["roles"]["Unknown"] == "missing"
    assert "Unknown" not in gc["roles"]["race"]["minorities"]
    for split in gc["data"].values():
        for per_attr in split.values():
            unk = [r for r in per_attr["race"] if r["group"] == "Unknown"]
            assert all(r["role"] == "missing" for r in unk)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_values_equal_the_stage_c_files(gc, split):
    df = pd.read_csv(C.TABLE_DIR / f"mitigation_{split}_by_group.csv")
    comp = pd.read_csv(C.TABLE_DIR / f"mitigation_comparison_{split}.csv")
    for _, m in comp.iterrows():
        for attr, rows in gc["data"][split][m["approach"]].items():
            for r in rows:
                if r["role"] == "minority_combined":
                    continue
                src = df[(df["approach"] == m["approach"]) & (df["candidate"] == m["candidate"])
                         & (df["attribute"] == attr) & (df["group"].astype(str) == r["group"])]
                assert len(src) == 1
                for k in ("n", "accuracy", "balanced_accuracy", "recall_TPR", "precision",
                          "FPR", "FNR", "f1"):
                    v = src[k].iloc[0]
                    assert (pd.isna(v) and r[k] is None) or r[k] == pytest.approx(v)
                assert r["stable"] == bool(src["stable"].iloc[0])


def test_combined_minority_row_is_the_sum_of_its_groups(gc):
    rows = gc["data"]["test"]["group_threshold"]["race"]
    comb = next(r for r in rows if r["role"] == "minority_combined")
    mins = [r for r in rows if r["role"] == "minority"]
    for k in ("TP", "FP", "FN", "TN", "n"):
        assert comb[k] == pytest.approx(sum(r[k] for r in mins))
    assert comb["recall_TPR"] == pytest.approx(comb["TP"] / (comb["TP"] + comb["FN"]))
    assert comb["FPR"] == pytest.approx(comb["FP"] / (comb["FP"] + comb["TN"]))


def test_unstable_groups_are_flagged(gc):
    rows = {r["group"]: r for r in gc["data"]["test"]["baseline"]["race"]}
    for g, r in rows.items():
        if r["role"] in ("minority", "majority"):
            expect = (r["positives"] >= C.MIN_POSITIVES_FOR_STABLE
                      and r["negatives"] >= C.MIN_NEGATIVES_FOR_STABLE)
            assert r["stable"] == expect, g


@pytest.mark.skipif(not (C.MODEL_DIR / "final_model.joblib").exists(), reason="no final model")
def test_fairness_page_shows_the_section():
    from readmission_fairness.webapp import create_app
    app = create_app()
    app.testing = True
    html = app.test_client().get("/fairness").get_data(as_text=True)
    assert "Majority vs. Minority Group Comparison" in html
    for ctrl in ('id="mAttr"', 'id="mSplit"', 'id="mMetric"', 'id="mModel"', 'id="mChart"',
                 'id="mTable"'):
        assert ctrl in html
    data = json.loads(re.search(r'<script id="page-data" type="application/json">(.*?)</script>',
                                html, re.S).group(1))
    assert set(data["gc"]["data"]) == {"validation", "test"}
    labels = [m["label"] for m in data["gc"]["metrics"]]
    assert labels == ["Accuracy", "Balanced Accuracy", "Recall", "Precision", "FPR", "FNR",
                      "F1-score"]
    # the final model is pre-selected as "after"
    assert re.search(r'<option value="group_threshold" selected>', html)
