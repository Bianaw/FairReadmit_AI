"""Write down the decision rules behind the two Fairlearn ThresholdOptimizer configurations.

Stage C stored "randomised per group (fairlearn)" as their threshold. This script re-creates
the two rules from the SAVED CatBoost model and the validation set (no model is trained),
checks that they give exactly the confusion counts already reported in
mitigation_validation_overall.csv, and only then writes the thresholds and probabilities.

    python scripts/15_threshold_optimizer_rules.py   -> outputs/tables/threshold_optimizer_rules.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from readmission_fairness import config as C, data, mitigation as M  # noqa: E402


def number(x):
    return float(x) if np.isfinite(x) else ("never" if x > 0 else "always")


def rule(name, objective, pipe, val, row):
    g = M.group_key(val, ("age_group",))
    X, y = val[pipe.features_], val[C.TARGET].to_numpy().astype(int)
    to = M.threshold_optimizer(pipe, X, y, g, objective=objective)
    p = np.asarray(to.predict(X, sensitive_features=g, random_state=C.SEED)).astype(int)
    got = {"TP": int(((p == 1) & (y == 1)).sum()), "FP": int(((p == 1) & (y == 0)).sum()),
           "FN": int(((p == 0) & (y == 1)).sum()), "TN": int(((p == 0) & (y == 0)).sum())}
    want = {k: int(row[k]) for k in got}
    assert got == want, f"{name}: {got} differs from the reported {want}"
    out = {}
    for grp, d in to.interpolated_thresholder_.interpolation_dict.items():
        assert d.operation0._operator == d.operation1._operator == ">"
        out[str(grp)] = {"parts": [{"probability": float(q), "score_above": number(o._threshold)}
                                   for q, o in ((d.p0, d.operation0), (d.p1, d.operation1))],
                         "p_ignore": float(d.get("p_ignore", 0)),
                         "prediction_constant": float(d.get("prediction_constant", 0))}
    return name, {g_: out[g_] for g_ in C.GROUP_ORDER["age_group"]}


if __name__ == "__main__":
    base = joblib.load(C.MODEL_DIR / "selected_base_model.joblib")
    lock = json.loads((C.TABLE_DIR / "locked_selection.json").read_text(encoding="utf-8"))
    assert base["spec"]["key"] == lock["key"]
    _, val, _ = data.split(data.load())
    tab = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv").set_index("candidate")
    jobs = [(f"post_threshold_optimizer_age_group_{k}", f"{k}_score") for k in ("accuracy", "balanced_accuracy")]
    with ThreadPoolExecutor(2) as pool:
        rules = dict(pool.map(lambda j: rule(*j, base["pipeline"], val, tab.loc[j[0]]), jobs))
    (C.TABLE_DIR / "threshold_optimizer_rules.json").write_text(
        json.dumps({"base_model": lock["key"], "split": "validation", "rules": rules}, indent=2), encoding="utf-8")
    print(json.dumps(rules, indent=1))
