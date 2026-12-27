"""Stage B, model search: tuning, feature and encoding experiments.

Run from the repository root (after stage A):
    python scripts/05_model_improvement.py

Writes ONLY to outputs/stage_F/ (tables, figures, cache; the folder keeps the
name of the experiment round that first produced it). It does not touch the
dataset, outputs/tables, outputs/models or the app. The stage-B XGBoost of
version 1 (read from outputs/archive/v1_xgboost) is reproduced as a reference.
Its candidates feed stage B (scripts/02_baseline.py), which applies the
selection rule (accuracy priority, config.V3_*) and picks the base model.
This script selects nothing.

Protocol
  1. Same cleaned data, same patient-grouped split, same target as stages A-C.
  2. Hyperparameter tuning: random search, 3-fold patient-grouped CV inside
     TRAIN only, scored by PR-AUC (threshold-free ranking quality; the decision
     threshold is chosen later, on validation). Class weights and
     regularisation are part of every search space.
  3. Every model is then fitted on TRAIN and scored on VALIDATION:
     algorithms x {with, without protected attributes} x {stage-B features,
     + engineered features}; categorical-encoding and feature-selection
     experiments on top. Validation and test scores are cached; test scores
     are only read by stage B for reporting, never for a choice.
  4. Threshold scenarios on VALIDATION (improvement.SCENARIOS), including the
     accuracy-priority rule used for selection in stage B.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from readmission_fairness import config as C, data, metrics, models  # noqa: E402
from readmission_fairness import improvement as I  # noqa: E402
from readmission_fairness import mitigation as M  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

OUT = C.OUTPUT_DIR / "stage_F"
T, FIG, MOD, CACHE = OUT / "tables", OUT / "figures", OUT / "models", OUT / "cache"
TUNED_ALGOS = ["logreg", "xgboost", "lightgbm", "catboost", "random_forest", "extra_trees"]
N_ITER = {"logreg": 8, "xgboost": 10, "lightgbm": 10, "catboost": 5,
          "random_forest": 6, "extra_trees": 6}
N_TUNE_FOLDS = 3
SMOKE = bool(os.environ.get("STAGE_F_SMOKE"))   # quick code check on a subsample
if SMOKE:
    OUT = C.OUTPUT_DIR / "stage_F_smoke"
    T, FIG, MOD, CACHE = OUT / "tables", OUT / "figures", OUT / "models", OUT / "cache"
    N_ITER = {k: 1 for k in N_ITER}
STAGE_B_XGB = {}          # empty -> the stage-B XGBoost settings (make_estimator defaults)
STAGE_B_LOGREG = {"C": 1.0}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# =================================================================== helpers
def fit(pipe, df, sample_weight=None):
    kw = {} if sample_weight is None else {"clf__sample_weight": sample_weight}
    pipe.fit(df[pipe.features_], df[C.TARGET], **kw)
    return pipe


def proba(pipe, df):
    return np.asarray(pipe.predict_proba(df[pipe.features_])[:, 1], dtype=float)


CACHE_CHECKS = []


def _same_params(a: dict, b: dict) -> bool:
    """Parameter dicts equal, treating NaN == NaN (XGBoost's missing=nan)."""
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
            continue
        if x != y:
            return False
    return True


def _cache_matches(key, cached, make, frames):
    """A cached model is reused only if it is the model the current code would
    build (same features, same preprocessing, same estimator parameters) and its
    stored validation scores are reproduced by the stored pipeline."""
    pipe, exp = cached["pipe"], make()
    checks = {
        "features": list(pipe.features_) == list(exp.features_),
        "preprocessing": repr(pipe.named_steps["prep"]) == repr(exp.named_steps["prep"]),
        "estimator": (type(pipe.named_steps["clf"]) is type(exp.named_steps["clf"])
                      and _same_params(pipe.named_steps["clf"].get_params(),
                                       exp.named_steps["clf"].get_params())),
    }
    diff = np.nan
    if all(checks.values()) and "val" in frames and "val" in cached:
        diff = float(np.abs(proba(pipe, frames["val"]) - cached["val"]).max())
    checks["scores_reproduced"] = bool(diff <= 1e-9) if diff == diff else "val" not in frames
    CACHE_CHECKS.append({"key": key, **checks, "max_abs_score_diff": diff,
                         "reused": all(checks.values())})
    return all(checks.values())


def scores_cached(key, make, train, frames):
    """Fit once, cache validation/test scores and the pipeline by key. With
    make=None the cached entry is loaded as is (it was verified when first used)."""
    path = CACHE / f"{key}.joblib"
    if path.exists():
        cached = joblib.load(path)
        if make is None or _cache_matches(key, cached, make, frames):
            return cached
        log(f"cache {key}: does not match the current code -> refit")
    pipe = make()
    t0 = time.time()
    fit(pipe, train)
    out = {"pipe": pipe, "fit_seconds": time.time() - t0,
           **{name: proba(pipe, f) for name, f in frames.items()}}
    joblib.dump(out, path)
    return out


def threshold_free(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "brier": brier_score_loss(y, s), "log_loss": log_loss(y, s), "ECE": I.ece(y, s)}


FAIR = {"equalized_odds_difference": "EO", "equal_opportunity_difference": "EOpp",
        "demographic_parity_difference": "DP", "disparate_impact_ratio": "DI"}


def evaluate(y, score, pred, df_eval, **meta):
    """Overall + per-group metrics at a decision rule (stage-C conventions)."""
    over, per_group, summ = metrics.full_report(y, pred, score, df_eval)
    row = {**meta, **over, "worst_EO_stable": M.worst_eo(summ)}
    for attr in C.PROTECTED:
        s = summ[(summ["attribute"] == attr) & (summ["scope"] == "stable groups")].iloc[0]
        for col, short in FAIR.items():
            row[f"{short}_{attr}"] = s[col]
    groups = pd.concat([t.reset_index(names="group").assign(attribute=a, **meta)
                        for a, t in per_group.items()], ignore_index=True)
    return row, groups


PERF = ["accuracy", "balanced_accuracy", "recall_TPR", "precision", "f1", "FPR", "FNR",
        "roc_auc", "pr_auc"]
FAIR_COLS = [f"{s}_{a}" for a in C.PROTECTED for s in FAIR.values()]


# =================================================================== 1. tuning
def tune(train):
    """Random search, patient-grouped CV inside TRAIN. Results appended to a CSV
    so an interrupted run resumes where it stopped."""
    path = T / "tuning_cv_train.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    cols = I.features(False, True)
    folds = list(StratifiedGroupKFold(N_TUNE_FOLDS, shuffle=True, random_state=C.SEED)
                 .split(train, data._strata(train), groups=train[C.PATIENT_ID]))
    ratio = float((train[C.TARGET] == 0).sum() / train[C.TARGET].sum())
    for algo in TUNED_ALGOS:
        sample = I.search_space(algo, ratio)
        configs = [sample() for _ in range(N_ITER[algo])]
        if algo == "xgboost":
            configs = [dict(STAGE_B_XGB)] + configs
        if algo == "logreg":
            configs = [dict(STAGE_B_LOGREG)] + configs
        for k, p in enumerate(configs):
            p = I.clean_params(p)
            if len(done) and ((done["algo"] == algo) & (done["config"] == k)).any():
                continue
            t0, res = time.time(), []
            for fi, (a, b) in enumerate(folds):
                tr, ho = train.iloc[a], train.iloc[b]
                pipe = fit(I.make_estimator(algo, p, cols), tr)
                s = proba(pipe, ho)
                res.append((average_precision_score(ho[C.TARGET], s),
                            roc_auc_score(ho[C.TARGET], s)))
            res = np.array(res)
            row = {"algo": algo, "config": k, "params": json.dumps(p),
                   "cv_pr_auc_mean": res[:, 0].mean(), "cv_pr_auc_std": res[:, 0].std(),
                   "cv_roc_auc_mean": res[:, 1].mean(), "cv_roc_auc_std": res[:, 1].std(),
                   "seconds": time.time() - t0}
            for fi in range(len(res)):
                row[f"fold{fi}_pr_auc"] = res[fi, 0]
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(path, index=False)
            log(f"tune {algo:<14} cfg {k:>2}  PR-AUC {row['cv_pr_auc_mean']:.4f} "
                f"± {row['cv_pr_auc_std']:.4f}  ({row['seconds']:.0f}s)")
    best = done.sort_values("cv_pr_auc_mean", ascending=False).groupby("algo").head(1)
    return {r["algo"]: json.loads(r["params"]) for _, r in best.iterrows()}, done


# =================================================================== 2. validation grid
def scenario_rows(name, y, s, df_eval, meta):
    tab = I.threshold_table(y, s, df_eval)
    rows = []
    for sc in I.SCENARIOS:
        r, ok = I.pick_threshold(tab, sc)
        rows.append({**meta, "model": name, "scenario": sc, "feasible": ok,
                     **{k: r[k] for k in ["threshold", "accuracy", "balanced_accuracy", "recall",
                                          "precision", "f1", "FPR", "FNR", "worst_EO",
                                          "EO_race", "EO_age_group", "EO_gender",
                                          "selection_rate"]}})
    return tab, rows


def ap_cols(ap: dict) -> dict:
    """Columns of validation_models.csv at the accuracy-priority threshold."""
    return {"accuracy_priority_feasible": ap["feasible"],
            "threshold_at_accuracy_priority": ap["threshold"],
            "accuracy_at_accuracy_priority": ap["accuracy"],
            "recall_at_accuracy_priority": ap["recall"],
            "balanced_accuracy_at_accuracy_priority": ap["balanced_accuracy"],
            "worst_EO_at_accuracy_priority": ap["worst_EO"]}


def main():
    for d in (T, FIG, MOD, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    V1 = C.OUTPUT_DIR / "archive" / "v1_xgboost"   # version-1 stage B/C files = the reference here
    ref = json.loads((V1 / "tables" / "selected_baseline.json").read_text())

    df = I.add_engineered_features(data.load())
    train, val, test = data.split(df)
    data.assert_no_patient_overlap(train, val, test)
    # the split must be the stage A-C split (adding columns cannot change it)
    tr0, va0, te0 = data.split(data.load())
    assert set(train[C.ENCOUNTER_ID]) == set(tr0[C.ENCOUNTER_ID])
    assert set(val[C.ENCOUNTER_ID]) == set(va0[C.ENCOUNTER_ID])
    assert set(test[C.ENCOUNTER_ID]) == set(te0[C.ENCOUNTER_ID])
    del tr0, va0, te0
    if SMOKE:
        train = train.sample(8000, random_state=0).reset_index(drop=True)
    log(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | "
        f"val base rate {val[C.TARGET].mean():.4f}")
    yv = val[C.TARGET].to_numpy()

    # ---------------------------------------------------------------- 1. tuning
    best_params, tuning = tune(train)
    (T / "tuned_params.json").write_text(json.dumps(best_params, indent=2))
    log("tuned:", json.dumps(best_params))

    # ---------------------------------------------------------------- 2. main grid
    specs = []  # (name, algo, params, protected, engineered, encoding, group)
    specs += [("dummy_most_frequent", "dummy_most_frequent", {}, False, False, None, "dummy"),
              ("dummy_stratified", "dummy_stratified", {}, False, False, None, "dummy")]
    for prot in (True, False):
        tag = "with" if prot else "without"
        # stage-B reference rows: the ORIGINAL factory (models.make_model), so they
        # reproduce the saved stage-B models bit for bit
        specs += [(f"logreg_stageB_{tag}", "logreg", STAGE_B_LOGREG, prot, False,
                   "stageB_original", "stage B"),
                  (f"xgboost_stageB_{tag}", "xgboost", STAGE_B_XGB, prot, False,
                   "stageB_original", "stage B")]
        for algo in TUNED_ALGOS:
            for eng in (False, True):
                specs.append((f"{algo}_tuned_{tag}_{'fe' if eng else 'base'}", algo,
                              best_params[algo], prot, eng, None, "tuned"))
    # categorical handling (without protected, engineered features)
    for algo, encs in (("lightgbm", ["onehot", "target"]), ("xgboost", ["target"]),
                       ("catboost", ["onehot"])):
        for enc in encs:
            specs.append((f"{algo}_tuned_without_fe_{enc}", algo, best_params[algo], False,
                          True, enc, "encoding"))

    frames = {"val": val, "test": test}
    val_rows, scen, curves = [], [], {}
    for name, algo, p, prot, eng, enc, grp in specs:
        cols = I.features(prot, eng)
        if enc == "stageB_original":
            def make(algo=algo, prot=prot):
                return models.make_model(algo, prot)
        else:
            def make(algo=algo, p=p, cols=cols, enc=enc):
                return I.make_estimator(algo, p, cols, enc)
        res = scores_cached(name, make, train, frames)
        s = res["val"]
        meta = {"group": grp, "algo": algo, "algorithm": I.ALGORITHMS[algo],
                "protected": "with" if prot else "without",
                "features": "stage B + engineered" if eng else "stage B",
                "encoding": ("onehot + scaling (original stage-B pipeline)"
                             if enc == "stageB_original" else enc or I.DEFAULT_ENCODING[algo]),
                "n_features": len(cols)}
        tf = threshold_free(yv, s) if algo != "dummy_most_frequent" else {
            "roc_auc": 0.5, "pr_auc": yv.mean(), "brier": brier_score_loss(yv, s),
            "log_loss": np.nan, "ECE": I.ece(yv, s)}
        tab, rows = scenario_rows(name, yv, s, val, meta)
        curves[name] = tab
        ap = next(r for r in rows if r["scenario"] == "accuracy_priority")
        acc_at_05 = float(((s >= 0.5) == yv).mean())
        val_rows.append({"model": name, **meta, **tf, "accuracy_at_0.5": acc_at_05,
                         "recall_at_0.5": float(((s >= 0.5) & (yv == 1)).sum() / yv.sum()),
                         **ap_cols(ap),
                         "fit_seconds": res["fit_seconds"]})
        scen += rows
        log(f"val {name:<38} ROC {tf['roc_auc']:.4f} PR {tf['pr_auc']:.4f} "
            f"acc@0.5 {acc_at_05:.3f}  accuracy-priority acc {ap['accuracy']:.3f} "
            f"recall {ap['recall']:.3f}")
    vt = pd.DataFrame(val_rows)

    # reference = the SAVED stage-B model file (outputs/models, read only) + reproduction check
    saved = joblib.load(V1 / "models" / "baseline_xgboost_without_protected.joblib")
    sv_pipe = saved["pipeline"]
    sv = {"pipe": sv_pipe, "fit_seconds": 0.0,
          "val": np.asarray(sv_pipe.predict_proba(val[saved["features"]])[:, 1], float),
          "test": np.asarray(sv_pipe.predict_proba(test[saved["features"]])[:, 1], float)}
    joblib.dump(sv, CACHE / "xgboost_stageB_without_saved.joblib")
    meta = {"group": "stage B (saved file)", "algo": "xgboost", "algorithm": "XGBoost",
            "protected": "without", "features": "stage B",
            "encoding": "onehot + scaling (original stage-B pipeline)",
            "n_features": len(saved["features"])}
    tab, rows = scenario_rows("xgboost_stageB_without_saved", yv, sv["val"], val, meta)
    curves["xgboost_stageB_without_saved"] = tab
    scen += rows
    ap = next(r for r in rows if r["scenario"] == "accuracy_priority")
    vt = pd.concat([vt, pd.DataFrame([{
        "model": "xgboost_stageB_without_saved", **meta, **threshold_free(yv, sv["val"]),
        "accuracy_at_0.5": float(((sv["val"] >= 0.5) == yv).mean()),
        "recall_at_0.5": float(((sv["val"] >= 0.5) & (yv == 1)).sum() / yv.sum()),
        **ap_cols(ap),
        "fit_seconds": 0.0}])], ignore_index=True)
    refrow = vt[vt["model"] == "xgboost_stageB_without_saved"].iloc[0]
    refit = scores_cached("xgboost_stageB_without", None, train, frames)
    reproduced = bool(np.abs(refit["val"] - sv["val"]).max() == 0
                      and abs(refrow["pr_auc"] - ref["validation_pr_auc"]) < 1e-8)  # float32 scores
    # how much do implementation details alone move the PR-AUC? (same data, same params)
    repro = [{"variant": "saved stage-B model file (outputs/models)", "pr_auc": refrow["pr_auc"],
              "max_abs_score_diff_vs_saved": 0.0},
             {"variant": "refit with the original code (models.make_model)",
              "pr_auc": average_precision_score(yv, refit["val"]),
              "max_abs_score_diff_vs_saved": float(np.abs(refit["val"] - sv["val"]).max())}]
    cols_b = I.features(False, False)
    for label, jobs, scale in (("stage-F tree pipeline: no scaling, n_jobs=4", 4, False),
                               ("no scaling, n_jobs=-1", -1, False),
                               ("with scaling, n_jobs=4", 4, True)):
        I.N_JOBS = jobs
        pipe = I.make_estimator("xgboost", STAGE_B_XGB, cols_b)
        if scale:
            pipe.steps[0] = ("prep", models._preprocessor(cols_b))
        fit(pipe, train)
        s_ = proba(pipe, val)
        repro.append({"variant": label, "pr_auc": average_precision_score(yv, s_),
                      "max_abs_score_diff_vs_saved": float(np.abs(s_ - sv["val"]).max())})
    I.N_JOBS = 4
    rp = pd.DataFrame(repro)
    rp["value_in_selected_baseline_json"] = ref["validation_pr_auc"]
    rp.to_csv(T / "reference_reproduction.csv", index=False)
    log("reference reproduction:\n" + rp.round(5).to_string(index=False))

    # ---------------------------------------------------------------- 3. feature selection
    cand = vt[vt["group"].isin(["tuned", "encoding"])]
    top = cand.sort_values("pr_auc", ascending=False).iloc[0]
    fs_spec = next(s for s in specs if s[0] == top["model"])
    _, fs_algo, fs_p, fs_prot, fs_eng, fs_enc, _ = fs_spec
    # importance from a native-category LightGBM fitted on TRAIN (1 column = 1 feature)
    imp_cols = I.features(fs_prot, fs_eng)
    lgb = scores_cached(f"importance_lgbm_{'with' if fs_prot else 'without'}_"
                        f"{'fe' if fs_eng else 'base'}",
                        lambda: I.make_estimator("lightgbm", best_params["lightgbm"], imp_cols,
                                                 "native"), train, {})
    clf = lgb["pipe"].named_steps["clf"]
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=imp_cols).sort_values(
        ascending=False)
    imp.rename("gain").to_csv(T / "feature_importance_train_lgbm.csv")
    fs_rows = []
    for k in (10, 15, 20, 30):
        if k >= len(imp_cols):
            continue
        cols_k = list(imp.index[:k])
        name = f"{top['model']}_top{k}"
        res = scores_cached(name, lambda: I.make_estimator(fs_algo, fs_p, cols_k, fs_enc),
                            train, frames)
        tf = threshold_free(yv, res["val"])
        meta = {"group": "feature selection", "algo": fs_algo,
                "algorithm": I.ALGORITHMS[fs_algo], "protected": top["protected"],
                "features": f"top {k} by train gain", "encoding": top["encoding"],
                "n_features": k}
        tab, rows = scenario_rows(name, yv, res["val"], val, meta)
        curves[name] = tab
        ap = next(r for r in rows if r["scenario"] == "accuracy_priority")
        fs_rows.append({"model": name, **meta, **tf,
                        "accuracy_at_0.5": float(((res["val"] >= 0.5) == yv).mean()),
                        "recall_at_0.5": float(((res["val"] >= 0.5) & (yv == 1)).sum() / yv.sum()),
                        **ap_cols(ap),
                        "fit_seconds": res["fit_seconds"]})
        scen += rows
        log(f"val {name:<38} PR {tf['pr_auc']:.4f}")
    vt = pd.concat([vt, pd.DataFrame(fs_rows)], ignore_index=True)

    # ---------------------------------------------------------------- 4. tables (no selection here)
    vt.to_csv(T / "validation_models.csv", index=False)
    sc = pd.DataFrame(scen)
    sc.to_csv(T / "validation_scenarios.csv", index=False)
    pd.DataFrame(CACHE_CHECKS).to_csv(T / "cache_verification.csv", index=False)

    real = sc[(sc["group"] != "dummy") & (sc["feasible"] == True)]  # noqa: E712
    best = {scn: real[real["scenario"] == scn].sort_values(key, ascending=False).iloc[0]
            for scn, key in (("accuracy_priority", "accuracy"), ("acc80_max_recall", "recall"),
                             ("max_accuracy", "accuracy"))
            if (real["scenario"] == scn).any()}
    summary = {
        "val_base_rate": float(yv.mean()),
        "dummy_accuracy_val": float(1 - yv.mean()),
        "stage_B_reference_reproduced": bool(reproduced),
        "stage_B_reference_val_pr_auc": float(refrow["pr_auc"]),
        "tuned_params": best_params,
        "best_on_validation_by_scenario": {
            k: {"model": r["model"], "accuracy": float(r["accuracy"]), "recall": float(r["recall"]),
                "balanced_accuracy": float(r["balanced_accuracy"]), "threshold": float(r["threshold"])}
            for k, r in best.items()},
        "acc90_with_guard_on_validation": bool(
            ((sc["scenario"] == "accuracy_priority") & (sc["group"] != "dummy")
             & (sc["feasible"] == True) & (sc["accuracy"] >= C.V3_ACCURACY_TARGET)).any()),  # noqa: E712
        "cache_entries_checked": len(CACHE_CHECKS),
        "cache_entries_refit": int(sum(not c["reused"] for c in CACHE_CHECKS)),
        "note": "Model search only: no model is selected here; stage B (02_baseline.py) selects.",
    }
    (T / "stage_F_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---------------------------------------------------------------- 5. figures
    import importlib
    figs = importlib.import_module("readmission_fairness.plots_stage_f")
    figs.make_all(vt, curves, float(yv.mean()), FIG)

    log("\nVALIDATION models:\n" + vt.sort_values("accuracy_at_accuracy_priority", ascending=False)[
        ["model", "roc_auc", "pr_auc", "accuracy_at_0.5", "recall_at_0.5",
         "accuracy_at_accuracy_priority", "recall_at_accuracy_priority",
         "worst_EO_at_accuracy_priority"]].round(4).to_string(index=False))
    log("summary:", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
