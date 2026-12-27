"""Model search, part 2 - ensemble learning: soft voting and stacking.

Run from the repository root, after scripts/05_model_improvement.py:
    python scripts/07_ensembles.py

Members: the tuned CatBoost, LightGBM, XGBoost and Random Forest of the model
search (hyperparameters tuned by patient-grouped CV inside TRAIN; no protected
attributes as inputs; stage-B features + engineered features). Logistic
regression is not a member: one fit takes ~6 minutes and it is the weakest model.

Variants (all fitted on TRAIN only, compared on VALIDATION only)
  * soft voting  - mean of member probabilities, or mean of member log-odds
  * stacking     - logistic regression on the members' log-odds. Its inputs are
                   OUT-OF-FOLD member scores on TRAIN (5-fold patient-grouped CV),
                   so the meta-model never sees a score of a row the member was
                   trained on. Validation is not used to fit any weight.

Writes outputs/stage_F/tables/ensembles_validation.csv,
ensembles_scenarios_validation.csv and the fitted ensembles to the cache (with
their validation and test scores; test scores are only read by stage B at the
end, after selection). Nothing is selected here: stage B (scripts/02_baseline.py)
compares these ensembles with every single model under one rule.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from readmission_fairness import config as C, data, metrics, models  # noqa: E402
from readmission_fairness import improvement as I  # noqa: E402
from readmission_fairness import mitigation as M  # noqa: E402

OUT = C.OUTPUT_DIR / "stage_F"
T, CACHE = OUT / "tables", OUT / "cache"
MEMBERS = ["catboost", "lightgbm", "xgboost", "random_forest"]
N_OOF_FOLDS = 5
VARIANTS = {   # name -> (members, kind)
    "ens_vote_prob_cat_lgbm_xgb": (["catboost", "lightgbm", "xgboost"], "vote_prob"),
    "ens_vote_logit_cat_lgbm_xgb": (["catboost", "lightgbm", "xgboost"], "vote_logit"),
    "ens_vote_logit_all4": (MEMBERS, "vote_logit"),
    "ens_stack_cat_lgbm_xgb": (["catboost", "lightgbm", "xgboost"], "stack"),
    "ens_stack_all4": (MEMBERS, "stack"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def proba(pipe, df):
    return np.asarray(pipe.predict_proba(df[pipe.features_])[:, 1], float)


def oof_scores(algo, params, cols, train, folds):
    """Out-of-fold scores of one member on TRAIN (cached)."""
    path = CACHE / f"oof_stack_{algo}.joblib"
    if path.exists():
        c = joblib.load(path)
        if c["params"] == params and c["cols"] == cols and c["n"] == len(train):
            return c["oof"]
    oof = np.full(len(train), np.nan)
    for k, (a, b) in enumerate(folds):
        t0 = time.time()
        pipe = I.make_estimator(algo, params, cols)
        pipe.fit(train.iloc[a][cols], train.iloc[a][C.TARGET])
        oof[b] = proba(pipe, train.iloc[b])
        log(f"  OOF {algo:<14} fold {k + 1}/{len(folds)} ({time.time() - t0:.0f}s)")
    joblib.dump({"params": params, "cols": cols, "n": len(train), "oof": oof}, path)
    return oof


def accuracy_priority_row(y, s, df_eval):
    """Metrics at the accuracy-priority threshold (config.THRESHOLD_RULE), validation."""
    t, note = models.accuracy_priority_threshold(y, s)
    yhat = (s >= t).astype(int)
    over, _, summ = metrics.full_report(y, yhat, s, df_eval)
    return {"ap_threshold": t, "ap_note": note, "ap_accuracy": over["accuracy"],
            "ap_balanced_accuracy": over["balanced_accuracy"],
            "ap_recall": over["recall_TPR"], "ap_FPR": over["FPR"],
            "ap_precision": over["precision"], "ap_f1": over["f1"],
            "ap_worst_EO": M.worst_eo(summ)}


def main():
    df = I.add_engineered_features(data.load())
    train, val, test = data.split(df)
    data.assert_no_patient_overlap(train, val, test)
    yv, ytr = val[C.TARGET].to_numpy(), train[C.TARGET].to_numpy()
    tuned = json.loads((T / "tuned_params.json").read_text())
    cols = I.features(False, True)

    # members fitted on the whole TRAIN split: the verified model-search cache
    full = {}
    for a in MEMBERS:
        c = joblib.load(CACHE / f"{a}_tuned_without_fe.joblib")
        assert list(c["pipe"].features_) == cols
        assert np.allclose(proba(c["pipe"], val), c["val"], atol=1e-9), f"{a}: cache not reproduced"
        full[a] = c
    log("members loaded and reproduced on validation")

    folds = list(StratifiedGroupKFold(N_OOF_FOLDS, shuffle=True, random_state=C.SEED)
                 .split(train, data._strata(train), groups=train[C.PATIENT_ID]))
    oof = {a: oof_scores(a, I.clean_params(tuned[a]), cols, train, folds) for a in MEMBERS}

    rows, scen = [], []
    for name, (mem, kind) in VARIANTS.items():
        pipes = {a: full[a]["pipe"] for a in mem}
        if kind == "vote_prob":
            ens = I.LogitEnsemble(pipes, {a: 1 / len(mem) for a in mem}, mode="prob")
            oof_s = np.mean([oof[a] for a in mem], axis=0)
        elif kind == "vote_logit":
            ens = I.LogitEnsemble(pipes, {a: 1 / len(mem) for a in mem})
            oof_s = 1 / (1 + np.exp(-np.mean([I._logit(oof[a]) for a in mem], axis=0)))
        else:
            Z = np.column_stack([I._logit(oof[a]) for a in mem])
            meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z, ytr)
            ens = I.LogitEnsemble(pipes, dict(zip(mem, map(float, meta.coef_[0]))),
                                  intercept=float(meta.intercept_[0]))
            oof_s = meta.predict_proba(Z)[:, 1]
        sv, st = proba(ens, val), proba(ens, test)
        joblib.dump({"pipe": ens, "fit_seconds": None, "val": sv, "test": st}, CACHE / f"{name}.joblib")
        tab = I.threshold_table(yv, sv, val)
        row = {"model": name, "kind": kind, "members": "+".join(mem),
               "weights": json.dumps({k: round(v, 4) for k, v in ens.weights.items()}),
               "intercept": ens.intercept, "oof_train_pr_auc": average_precision_score(ytr, oof_s),
               "roc_auc": roc_auc_score(yv, sv), "pr_auc": average_precision_score(yv, sv),
               "accuracy_at_0.5": float(((sv >= 0.5) == yv).mean()),
               "recall_at_0.5": float((sv[yv == 1] >= 0.5).mean()),
               "max_accuracy": float(tab["accuracy"].max()), **accuracy_priority_row(yv, sv, val)}
        rows.append(row)
        for sc in I.SCENARIOS:
            r, ok = I.pick_threshold(tab, sc)
            scen.append({"model": name, "scenario": sc, "feasible": ok,
                         **{k: r[k] for k in ["threshold", "accuracy", "balanced_accuracy", "recall",
                                              "precision", "f1", "FPR", "FNR", "worst_EO",
                                              "EO_race", "EO_age_group", "EO_gender",
                                              "selection_rate"]}})
        log(f"{name:<30} ROC {row['roc_auc']:.4f} PR {row['pr_auc']:.4f} "
            f"max acc {row['max_accuracy']:.3f} accuracy-priority acc {row['ap_accuracy']:.3f} "
            f"recall {row['ap_recall']:.3f} EO {row['ap_worst_EO']:.3f}")

    # single members for reference (same validation, same code)
    for a in MEMBERS:
        sv = full[a]["val"]
        tab = I.threshold_table(yv, sv, val)
        rows.append({"model": f"{a}_tuned_without_fe", "kind": "single", "members": a,
                     "weights": "", "intercept": np.nan,
                     "oof_train_pr_auc": average_precision_score(ytr, oof[a]),
                     "roc_auc": roc_auc_score(yv, sv), "pr_auc": average_precision_score(yv, sv),
                     "accuracy_at_0.5": float(((sv >= 0.5) == yv).mean()),
                     "recall_at_0.5": float((sv[yv == 1] >= 0.5).mean()),
                     "max_accuracy": float(tab["accuracy"].max()), **accuracy_priority_row(yv, sv, val)})
    res = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    res.to_csv(T / "ensembles_validation.csv", index=False)
    pd.DataFrame(scen).to_csv(T / "ensembles_scenarios_validation.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["weights"]).round(4).to_string(index=False))
    sc = pd.DataFrame(scen)
    print(sc[sc["scenario"].isin(["acc90_max_recall", "acc80_max_recall", "max_accuracy"])]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
