"""Freeze the approved final model BEFORE any test evaluation.

    python scripts/13_lock_selection.py

Reads the approved option from the validation-only search (outputs/max_accuracy/tables/
finalists.csv, written by script 12), re-measures it on VALIDATION and writes
outputs/tables/locked_selection.json. Stages B and C must reproduce this file; they stop
otherwise. An existing lock is never overwritten: a different choice is an error.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from readmission_fairness import config as C, data, metrics, mitigation as M, models  # noqa: E402

OPTION = f"max accuracy, BA>={C.SELECT_MIN_BALANCED_ACCURACY}, EO<={C.SELECT_MAX_EO_GAP}"
FILE = C.TABLE_DIR / "locked_selection.json"


def main():
    r = pd.read_csv(C.OUTPUT_DIR / "max_accuracy" / "tables" / "finalists.csv").set_index("option").loc[OPTION]
    thr = {g: json.loads(r["threshold"])[g] for g in C.GROUP_ORDER["age_group"]}
    _, val, _ = data.split(data.load())
    cached = joblib.load(C.OUTPUT_DIR / "stage_F" / "cache" / f"{r['model']}.joblib")
    pipe = cached["pipe"]
    s = models.predict_proba(pipe, val)
    assert np.abs(s - cached["val"]).max() < 1e-12
    pred = M.apply_group_thresholds(s, val["age_group"], thr)
    o, _, summ = metrics.full_report(val[C.TARGET], pred, s, val)
    assert all(int(o[k]) == int(r[k]) for k in ("TP", "TN", "FP", "FN"))
    feats = list(pipe.features_)
    assert not set(feats) & set(C.PROTECTED_FEATURES + C.NON_FEATURES)
    lock = {
        "locked_on": "2026-12-25", "status": "approved by the project owner; locked before the test evaluation",
        "source": f"outputs/max_accuracy/tables/finalists.csv, option '{OPTION}'",
        "key": r["model"], "algorithm": "catboost", "encoding": "native_str",
        "params": json.loads((C.OUTPUT_DIR / "stage_F" / "tables" / "tuned_params.json").read_text())["catboost"],
        "input_features": feats, "protected_attributes_as_model_inputs": False,
        "group_attribute": "age_group", "group_thresholds": thr,
        "age_bands_of_groups": {g: [b for b, x in C.AGE_GROUPS.items() if x == g] for g in thr},
        "criteria": {"min_accuracy": C.MIN_ACCURACY, "max_equalized_odds_gap": C.MAX_EO_GAP,
                     "min_balanced_accuracy": C.MIN_BALANCED_ACCURACY},
        "selection_margin": {"min_balanced_accuracy": C.SELECT_MIN_BALANCED_ACCURACY,
                             "max_equalized_odds_gap": C.SELECT_MAX_EO_GAP},
        "validation": {k: float(o[k]) for k in ("accuracy", "balanced_accuracy", "recall_TPR", "precision", "f1",
                                                "TP", "TN", "FP", "FN")} | {"worst_EO_stable": M.worst_eo(summ)},
        "validation_scores_sha256": hashlib.sha256(np.round(s, 9).tobytes()).hexdigest(),
    }
    if FILE.exists():
        assert json.loads(FILE.read_text()) == json.loads(json.dumps(lock)), "a different selection is already locked"
        print("already locked, identical")
        return
    FILE.write_text(json.dumps(lock, indent=2))
    print(json.dumps({k: lock[k] for k in ("key", "group_thresholds", "age_bands_of_groups", "validation")}, indent=1))


if __name__ == "__main__":
    main()
