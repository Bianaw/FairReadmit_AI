"""Stage C - bias mitigation: six approaches (3 pre-, 1 in-, 2 post-processing) on the final base model.

Run from the repository root (after stages A and B and scripts/13_lock_selection.py). CatBoost needs
1-2 minutes per fit, so the fits are separate, cached (outputs/stage_C/cache) and can run in parallel:

    python scripts/03_mitigation.py fit 0 2      # fits of the pre- / in-processing candidates, part 1 of 2
    python scripts/03_mitigation.py fit 1 2      # part 2 of 2
    python scripts/03_mitigation.py validate     # thresholds, comparison and selection on VALIDATION
    python scripts/03_mitigation.py cvfit 0 2    # fits of the stability check (also in parts)
    python scripts/03_mitigation.py cvfit 1 2
    python scripts/03_mitigation.py cv           # stability check inside train + validation
    python scripts/03_mitigation.py test         # TEST, once, reporting only

Every approach is applied to the SAME base model (outputs/tables/selected_baseline.json, CatBoost):
same hyperparameters, split, threshold rule and evaluation code. Results of the earlier LightGBM
version are archived in outputs/archive/v3_accuracy_priority/ and never mixed in here.

  pre   random_oversampling   duplicate positives in TRAIN (class only)
  pre   random_undersampling  drop negatives in TRAIN (class only)
  pre   hybrid_resampling     over- and under-sample TRAIN by (group x class)
  in    weighted_loss         sample weights by (group x class) in the loss
  post  group_threshold       one threshold per age group on the base-model score
  post  threshold_optimizer   fairlearn ThresholdOptimizer (equalized odds)

Protocol
  1. Fit on TRAIN; thresholds on VALIDATION. The base model, pre- and in-processing use one
     threshold, chosen by the same performance rule (config.THRESHOLD_RULE); fairness is measured
     afterwards. Post-processing changes the decision rule itself, so its thresholds are tuned
     for fairness: that is the method, not an extra advantage given to it. What a single
     threshold tuned for fairness would reach for every approach is reported in
     mitigation_single_threshold_sensitivity.csv.
  2. Requirements: accuracy >= 85%, worst-case Equalized Odds gap <= 0.10, balanced accuracy
     >= 0.55. Selection: the most accurate candidate that meets them with the safety margin
     (config.SELECT_*). The result must equal outputs/tables/locked_selection.json.
  3. Stability (reported, not used for selection): 5-fold patient-grouped CV in TRAIN+VALIDATION.
  4. TEST: evaluated after the selection was locked. The numbers are reported as they are.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from readmission_fairness import config as C, data, metrics, models, plots  # noqa: E402
from readmission_fairness import mitigation as M  # noqa: E402
from readmission_fairness.threshold_search import Exact, stable_groups  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

LOCK = json.loads((C.TABLE_DIR / "locked_selection.json").read_text())
CACHE = C.OUTPUT_DIR / "stage_C" / "cache"


def make_base():
    """Untrained base model = the locked stage-B selection."""
    return models.make_from_selection({**LOCK, "family": "tuned"})


AGE = ("age_group",)
ALL = ("race", "age_group", "gender")
N_CV_FOLDS = 5
APPROACHES = {   # approach -> (category, display name)
    "baseline": ("baseline", "Baseline (no mitigation)"),
    "random_oversampling": ("pre", "Random Oversampling"),
    "random_undersampling": ("pre", "Random Undersampling"),
    "hybrid_resampling": ("pre", "Hybrid Resampling (group x class)"),
    "weighted_loss": ("in", "Group and Class Weighted Loss"),
    "group_threshold": ("post", "Group Threshold Adjustment (age)"),
    "threshold_optimizer": ("post", "Fairlearn ThresholdOptimizer (age)"),
}


def _cand(approach, name, **params):
    return {"approach": approach, "method": APPROACHES[approach][0], "name": name,
            "params": params}


CANDIDATES = (
    [_cand("baseline", "baseline")]
    + [_cand("random_oversampling", f"pre_random_oversampling_ratio{r}", ratio=r)
       for r in C.SAMPLING_RATIOS]
    + [_cand("random_undersampling", f"pre_random_undersampling_ratio{r}", ratio=r)
       for r in C.SAMPLING_RATIOS]
    + [_cand("hybrid_resampling", f"pre_resample_{'x'.join(a)}_{'balanced' if b else 'kamiran'}",
             groups=a, balance_classes=b) for a in (AGE, ALL) for b in (False, True)]
    + [_cand("weighted_loss", f"in_weights_{'x'.join(a)}_{'balanced' if b else 'kamiran'}",
             groups=a, balance_classes=b) for a in (AGE, ALL) for b in (False, True)]
    + [_cand("group_threshold", "post_group_accuracy_age_group", rule="group_accuracy", groups=AGE),
       _cand("group_threshold", "post_group_accuracy_EO_age_group", rule="group_accuracy_EO", groups=AGE),
       _cand("threshold_optimizer", "post_threshold_optimizer_age_group_accuracy",
             rule="fairlearn_ThresholdOptimizer_EO", objective="accuracy_score", groups=AGE),
       _cand("threshold_optimizer", "post_threshold_optimizer_age_group_balanced_accuracy",
             rule="fairlearn_ThresholdOptimizer_EO", objective="balanced_accuracy_score",
             groups=AGE)]
)


def training_frame(cand: dict, train: pd.DataFrame) -> pd.DataFrame:
    """The (possibly resampled) TRAINING frame of a pre-processing candidate."""
    a, p = cand["approach"], cand["params"]
    if a == "random_oversampling":
        return M.random_oversample(train, p["ratio"], seed=C.SEED)
    if a == "random_undersampling":
        return M.random_undersample(train, p["ratio"], seed=C.SEED)
    if a == "hybrid_resampling":
        return M.resample(train, p["groups"], p["balance_classes"], seed=C.SEED)
    return train


def fit_candidate(cand: dict, train: pd.DataFrame):
    """Fitted pipeline of a base / pre / in candidate (post-processing reuses the base model)."""
    w = None
    if cand["method"] == "in":
        w = M.reweighing_weights(train[C.TARGET], M.group_key(train, cand["params"]["groups"]),
                                 cand["params"]["balance_classes"])
    return models.fit(make_base(), training_frame(cand, train), sample_weight=w)


def cached_fit(tag: str, cand: dict, train: pd.DataFrame, may_fit: bool):
    """Pipeline from the cache; the stored specification must match the current one."""
    spec = json.dumps([cand["name"], cand["params"], LOCK["params"], LOCK["input_features"], len(train)])
    path = CACHE / f"{tag}_{cand['name']}.joblib"
    if path.exists():
        obj = joblib.load(path)
        assert obj["spec"] == spec, f"{path.name} was fitted with other settings"
        return obj["pipe"]
    if not may_fit:
        raise FileNotFoundError(f"{path.name}: run the fit commands first (see the module docstring)")
    t = time.time()
    pipe = fit_candidate(cand, train)
    CACHE.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "spec": spec}, path)
    print(f"{path.name}: {time.time() - t:.0f} s", flush=True)
    return pipe


def build(cand: dict, tune: pd.DataFrame, pipe):
    """Choose threshold(s) on `tune` for a fitted pipeline.

    Returns (predict, info): predict(df) -> (score, y_pred); info holds the
    thresholds and the pipeline.
    """
    p, method = cand["params"], cand["method"]
    y_tune = tune[C.TARGET]
    s_tune = models.predict_proba(pipe, tune)
    if method in ("baseline", "pre", "in"):               # one threshold, performance rule
        t, note = models.accuracy_first_threshold(y_tune, s_tune)

        def predict(df):
            s = models.predict_proba(pipe, df)
            return s, (s >= t).astype(int)
        return predict, {"pipeline": pipe, "threshold": t, "note": note}

    if p["rule"] == "fairlearn_ThresholdOptimizer_EO":
        to = M.threshold_optimizer(pipe, tune[pipe.features_], y_tune, M.group_key(tune, p["groups"]),
                                   objective=p["objective"])

        def predict(df):
            s = models.predict_proba(pipe, df)
            y = to.predict(df[pipe.features_], sensitive_features=M.group_key(df, p["groups"]),
                           random_state=C.SEED)
            return s, np.asarray(y).astype(int)
        return predict, {"pipeline": pipe, "threshold": "randomised per group (fairlearn)",
                         "threshold_optimizer": to}

    if p["rule"] == "group_accuracy":
        thr = M.group_thresholds_accuracy(y_tune, s_tune, M.group_key(tune, p["groups"]))
    else:
        thr = M.group_thresholds_exact(y_tune, s_tune, tune)

    def predict(df):
        s = models.predict_proba(pipe, df)
        return s, M.apply_group_thresholds(s, M.group_key(df, p["groups"]), thr)
    return predict, {"pipeline": pipe, "threshold": thr}


FAIR_COLS = {"equalized_odds_difference": "EO", "equal_opportunity_difference": "EOpp",
             "demographic_parity_difference": "DP", "disparate_impact_ratio": "DI"}


def evaluate(cand, y_true, score, pred, df_eval, **meta):
    over, per_group, summ = metrics.full_report(y_true, pred, score, df_eval)
    row = {"approach": cand["approach"], "method": cand["method"], "candidate": cand["name"],
           **meta, **over, "worst_EO_stable": M.worst_eo(summ)}
    for attr in C.PROTECTED:
        s = summ[(summ["attribute"] == attr) & (summ["scope"] == "stable groups")].iloc[0]
        for col, short in FAIR_COLS.items():
            row[f"{short}_{attr}"] = s[col]
        row[f"stable_groups_{attr}"] = s["groups_compared"]
    row["criteria_not_met"] = M.eligibility(row)
    row["selection_margin_met"] = M.with_margin(row)
    return row, per_group, summ


def _thr_str(t):
    return json.dumps({g: t[g] for g in C.GROUP_ORDER["age_group"]}) if isinstance(t, dict) else str(t)


def _summary_cols(df):
    lead = ["approach", "method", "candidate", "threshold"]
    perf = ["accuracy", "balanced_accuracy", "precision", "recall_TPR", "f1", "FPR", "FNR",
            "roc_auc", "pr_auc"]
    fair = [f"{s}_{a}" for a in C.PROTECTED for s in FAIR_COLS.values()]
    tail = ["worst_EO_stable", "TP", "FP", "FN", "TN", "criteria_not_met", "selection_margin_met"]
    return [c for c in lead + perf + fair + tail if c in df]


def splits():
    train, val, test = data.split(data.load())
    data.assert_no_patient_overlap(train, val, test)
    return train, val, test


def fitted(train, may_fit=False) -> dict:
    """{candidate name: fitted pipeline}: the locked base model, and the cached pre / in fits."""
    base = joblib.load(C.MODEL_DIR / "selected_base_model.joblib")
    assert base["spec"]["key"] == LOCK["key"] and base["features"] == LOCK["input_features"]
    return {c["name"]: (cached_fit("main", c, train, may_fit) if c["method"] in ("pre", "in")
                        else base["pipeline"]) for c in CANDIDATES}


def run_fit(part: int, parts: int):
    train, _, _ = splits()
    for c in [c for c in CANDIDATES if c["method"] in ("pre", "in")][part::parts]:
        cached_fit("main", c, train, may_fit=True)


def cv_folds(train, val):
    """5 patient-grouped folds of train + validation: fit on 4, choose thresholds on one half
    of the held-out fold (by patient), measure on the other half."""
    trval = pd.concat([train, val], ignore_index=True)
    sgkf = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (fit_idx, hold_idx) in enumerate(sgkf.split(trval, data._strata(trval), groups=trval[C.PATIENT_ID])):
        tune_df, eval_df = data._one_grouped_fold(trval.iloc[hold_idx], 2)
        yield (k, trval.iloc[fit_idx].reset_index(drop=True), tune_df.reset_index(drop=True),
               eval_df.reset_index(drop=True))


def cv_candidates():
    """The representative of every approach (chosen on validation)."""
    v = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv")
    names = set(v[v["selected_in_approach"]]["candidate"])
    return [c for c in CANDIDATES if c["name"] in names]


def run_cvfit(part: int, parts: int):
    train, val, _ = splits()
    jobs = [(f"cv{k}", c, fit_df) for k, fit_df, _, _ in cv_folds(train, val)
            for c in cv_candidates() if c["method"] != "post"]
    for tag, c, fit_df in jobs[part::parts]:
        cached_fit(tag, c, fit_df, may_fit=True)


def run_cv():
    train, val, _ = splits()
    rows = []
    for k, fit_df, tune_df, eval_df in cv_folds(train, val):
        cands = cv_candidates()
        base = cached_fit(f"cv{k}", next(c for c in cands if c["method"] == "baseline"), fit_df, False)
        for c in cands:
            pipe = base if c["method"] == "post" else cached_fit(f"cv{k}", c, fit_df, False)
            try:
                predict, info = build(c, tune_df, pipe)
            except ValueError as e:              # no threshold combination meets the criteria on this half
                rows.append({"fold": k, "approach": c["approach"], "method": c["method"],
                             "candidate": c["name"], "note": str(e)})
                continue
            s, yhat = predict(eval_df)
            rows.append(evaluate(c, eval_df[C.TARGET], s, yhat, eval_df, fold=k,
                                 threshold=_thr_str(info["threshold"]))[0])
    cv = pd.DataFrame(rows)
    cv.to_csv(C.TABLE_DIR / "mitigation_cv_folds.csv", index=False)
    cols = ["accuracy", "recall_TPR", "FPR", "balanced_accuracy", "precision", "f1", "pr_auc",
            "worst_EO_stable", "EO_race", "EO_age_group", "EO_gender"]
    keys = ["approach", "method", "candidate"]
    out = cv.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    g = cv.assign(done=cv["accuracy"].notna(), acc=cv["accuracy"] >= C.MIN_ACCURACY,
                  bal=cv["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY, eo=cv["worst_EO_stable"] <= C.MAX_EO_GAP,
                  every=cv["criteria_not_met"] == "", young=cv["stable_groups_age_group"] == 3).groupby(keys, sort=False)
    for col, name in (("done", "folds_with_solution"), ("acc", "folds_accuracy_ok"), ("bal", "folds_balanced_ok"),
                      ("eo", "folds_EO_ok"), ("every", "folds_meeting_criteria"), ("young", "folds_age_<30_stable")):
        out[name] = g[col].sum()
    out.reset_index().to_csv(C.TABLE_DIR / "mitigation_cv_summary.csv", index=False)
    print(out[["accuracy_mean", "balanced_accuracy_mean", "recall_TPR_mean", "worst_EO_stable_mean", "worst_EO_stable_std",
               *[c for c in out if c.startswith("folds")]]].round(3).T.to_string())


def built_candidates(train, val) -> dict:
    pipes = fitted(train)
    return {c["name"]: (c, *build(c, val, pipes[c["name"]])) for c in CANDIDATES}


def run_validate():
    T = C.TABLE_DIR
    ref = json.loads((T / "selected_baseline.json").read_text())
    assert ref["key"] == LOCK["key"] and ref["protected_attributes"] == "without"
    train, val, _ = splits()
    groups = stable_groups(val[C.TARGET], val)
    built = built_candidates(train, val)

    # ------------------------------------------------ 1. candidates on VALIDATION
    val_rows, val_groups, val_summ, sens = [], [], [], []
    for name, (c, predict, info) in built.items():
        s, yhat = predict(val)
        row, per_group, summ = evaluate(c, val[C.TARGET], s, yhat, val, threshold=_thr_str(info["threshold"]))
        val_rows.append(row)
        meta = {"approach": c["approach"], "method": c["method"], "candidate": name}
        val_summ.append(summ.assign(**meta))
        for attr, tab in per_group.items():
            val_groups.append(tab.reset_index(names="group").assign(attribute=attr, **meta))
        if c["method"] != "post":     # what one threshold could reach if it were tuned for fairness too
            ex = Exact(val[C.TARGET], s, val, groups, per_age=False)
            for rule, b, e in (("requirements", C.MIN_BALANCED_ACCURACY, C.MAX_EO_GAP),
                               ("requirements + margin", C.SELECT_MIN_BALANCED_ACCURACY, C.SELECT_MAX_EO_GAP)):
                j, _ = ex.best(b, e)
                sens.append({**meta, "rule": rule, "feasible": j is not None,
                             **({} if j is None else {"threshold": ex.thr(j), "accuracy": ex.acc[j],
                                                      "balanced_accuracy": ex.bal[j], "worst_EO_stable": ex.eo[j]})})
    sens = pd.DataFrame(sens)
    sens.to_csv(T / "mitigation_single_threshold_sensitivity.csv", index=False)
    v = pd.DataFrame(val_rows)
    b = v[v["approach"] == "baseline"].iloc[0]
    assert abs(float(b["threshold"]) - ref["threshold"]) < 1e-9, "baseline not reproduced"
    assert abs(b["pr_auc"] - ref["validation_pr_auc"]) < 1e-9, "baseline not reproduced"

    # ------------------------------------------------ 2. selection (VALIDATION only)
    sel = M.select(v[v["approach"] != "baseline"])
    v["selected_in_approach"] = v["candidate"].isin(sel["candidate"]) | (v["approach"] == "baseline")
    final = M.select_final(v[v["selected_in_approach"]])
    v["final_model"] = v["candidate"] == final["candidate"]
    assert built[final["candidate"]][2]["threshold"] == LOCK["group_thresholds"], "differs from the locked selection"
    v.to_csv(T / "mitigation_validation_overall.csv", index=False)
    pd.concat(val_summ, ignore_index=True).to_csv(T / "mitigation_validation_fairness_summary.csv", index=False)
    pd.concat(val_groups, ignore_index=True).to_csv(T / "mitigation_validation_by_group.csv", index=False)
    comp = v[v["selected_in_approach"]].assign(
        approach_name=lambda d: d["approach"].map(lambda a: APPROACHES[a][1]),
        eligible=lambda d: d["criteria_not_met"] == "")
    comp[["approach_name", "eligible", "final_model"] + _summary_cols(comp)].to_csv(
        T / "mitigation_comparison_validation.csv", index=False)

    margin = (f"balanced accuracy >= {C.SELECT_MIN_BALANCED_ACCURACY:.2f} and worst-case EO gap <= "
              f"{C.SELECT_MAX_EO_GAP:.2f}")
    rule = (f"requirements: accuracy >= {C.MIN_ACCURACY:.0%}, worst-case Equalized Odds gap <= {C.MAX_EO_GAP:.2f} "
            f"(stable groups), balanced accuracy >= {C.MIN_BALANCED_ACCURACY:.2f}; chosen: the highest validation "
            f"accuracy with a safety margin ({margin}); recall, precision and F1 are reported without a minimum")
    used = "train (fit) + validation (thresholds and selection); test not used"
    (T / "selected_mitigation.json").write_text(json.dumps({
        "rule": rule, "data_used": used, "base_model": LOCK["key"],
        "selected": {r["approach"]: {"category": r["method"], "candidate": r["candidate"], "threshold": r["threshold"],
                                     "validation_accuracy": r["accuracy"],
                                     "validation_balanced_accuracy": r["balanced_accuracy"],
                                     "validation_recall": r["recall_TPR"], "validation_FPR": r["FPR"],
                                     "validation_pr_auc": r["pr_auc"],
                                     "validation_worst_EO_stable": r["worst_EO_stable"],
                                     "criteria_not_met": r["criteria_not_met"]} for _, r in sel.iterrows()},
        "approaches_without_eligible_candidate": {
            a: "; ".join(f"{r['candidate']}: {r['criteria_not_met']}" for _, r in v[v["approach"] == a].iterrows())
            for a in APPROACHES if a != "baseline" and (v[v["approach"] == a]["criteria_not_met"] != "").all()},
    }, indent=2))

    c_final, _, info = built[final["candidate"]]
    features = list(info["pipeline"].features_)
    drop = ("approach", "method", "candidate", "threshold", "criteria_not_met", "selection_margin_met")
    final_json = {
        "approach": APPROACHES[c_final["approach"]][1], "category": c_final["method"], "candidate": c_final["name"],
        "model_type": models.describe(ref),
        "base_model": {k: ref.get(k) for k in ("key", "model", "algorithm", "family", "features", "encoding",
                                                "params", "members")},
        "protected_attributes_as_model_inputs": False, "input_features": features,
        "decision_inputs_besides_features": ["age_group (derived from 'age' with config.AGE_GROUPS)"],
        "threshold": None, "group_thresholds": info["threshold"], "group_attribute": "age_group",
        "criteria": LOCK["criteria"], "selection_margin": LOCK["selection_margin"], "selection_rule": rule,
        "validation_meets_criteria": bool(final["criteria_not_met"] == ""),
        "dummy_reference_validation": ref.get("dummy_reference_validation"), "data_used_for_selection": used,
        "locked_selection": "outputs/tables/locked_selection.json (" + LOCK["locked_on"] + ")",
        "validation": {k: final[k] for k in _summary_cols(v) if k not in drop},
        "validation_ranking": [
            {"candidate": r["candidate"], "accuracy": r["accuracy"], "worst_EO_stable": r["worst_EO_stable"],
             "recall": r["recall_TPR"], "balanced_accuracy": r["balanced_accuracy"], "FPR": r["FPR"],
             "eligible": r["criteria_not_met"] == ""}
            for _, r in comp.sort_values("accuracy", ascending=False).iterrows()],
        "reason": "The most accurate option on validation that meets the three requirements with a safety margin "
                  f"({margin}).",
    }
    (T / "selected_final_model.json").write_text(json.dumps(final_json, indent=2, default=float))
    models.save(info["pipeline"], "final_model",
                {"approach": c_final["approach"], "candidate": c_final["name"], "threshold": info["threshold"],
                 "group_attribute": "age_group"}, input_schema=models.input_schema(train, features))
    for name in sel["candidate"]:
        c, _, i = built[name]
        models.save(i["pipeline"], f"mitigation_{c['approach']}",
                    {"selected": name, "params": c["params"], "threshold": i["threshold"]})
    plots.mitigation_candidates(v, "08_mitigation_candidates_validation.png")

    # ------------------------------------------------ 3. data before / after resampling
    before, dist = M.distribution(train), []
    for name in sel[sel["method"] == "pre"]["candidate"]:
        c = built[name][0]
        dist.append(before.merge(M.distribution(training_frame(c, train)), on=["attribute", "group", "class"],
                                 how="outer", suffixes=("_before", "_after"))
                    .fillna(0).assign(approach=c["approach"], candidate=name))
    dist = pd.concat(dist, ignore_index=True)
    dist.to_csv(T / "mitigation_resampling_distribution.csv", index=False)
    plots.resampling_distribution(dist, "11_resampling_distribution.png")
    print(v[SHOW].round(4).to_string(index=False))
    print(sens.round(4).to_string(index=False))
    print("\nFinal model (validation only):", final["candidate"], info["threshold"])


SHOW = ["candidate", "threshold", "accuracy", "balanced_accuracy", "recall_TPR", "precision", "f1", "FPR",
        "worst_EO_stable", "EO_race", "EO_age_group", "EO_gender", "TP", "FP", "FN", "TN", "criteria_not_met"]


def run_test():
    """TEST: reporting only. Nothing here can change a model, a threshold or the selection."""
    T = C.TABLE_DIR
    final_json = json.loads((T / "selected_final_model.json").read_text())
    comp = pd.read_csv(T / "mitigation_comparison_validation.csv")
    train, val, test = splits()
    built = built_candidates(train, val)
    assert built[final_json["candidate"]][2]["threshold"] == LOCK["group_thresholds"]
    rows, test_groups, test_summ = [], [], []
    crosschecks = {"passed": 0, "skipped (metric undefined in a group)": 0}
    for _, r in comp.iterrows():
        c, predict, info = built[r["candidate"]]
        s, yhat = predict(test)
        row, per_group, summ = evaluate(c, test[C.TARGET], s, yhat, test, threshold=_thr_str(info["threshold"]))
        rows.append({**row, "approach_name": r["approach_name"], "eligible_on_validation": r["eligible"],
                     "final_model": r["final_model"]})
        meta = {"approach": c["approach"], "method": c["method"], "candidate": r["candidate"]}
        test_summ.append(summ.assign(**meta))
        for attr, tab in per_group.items():
            ok = metrics.fairlearn_crosscheck(test[C.TARGET], yhat, test[attr].astype(str), tab)
            crosschecks["passed" if ok else "skipped (metric undefined in a group)"] += 1
            test_groups.append(tab.reset_index(names="group").assign(attribute=attr, **meta))
        if c["method"] != "baseline":
            plots.group_error_rates(per_group, f"Stage C, {APPROACHES[c['approach']][1]}: {r['candidate']}",
                                    f"09_group_error_rates_{c['approach']}.png")
    t = pd.DataFrame(rows)
    t = t[["approach_name", "eligible_on_validation", "final_model"] + _summary_cols(t)
          + [c for c in t if c.startswith("stable_groups")]]
    t.to_csv(T / "mitigation_comparison_test.csv", index=False)
    pd.concat(test_summ, ignore_index=True).to_csv(T / "mitigation_test_fairness_summary.csv", index=False)
    pd.concat(test_groups, ignore_index=True).to_csv(T / "mitigation_test_by_group.csv", index=False)
    (T / "mitigation_fairlearn_crosscheck.json").write_text(json.dumps(crosschecks, indent=2))
    plots.mitigation_tradeoff(t, "10_mitigation_tradeoff_test.png")

    ft = t[t["final_model"]].iloc[0]
    miss = ft["criteria_not_met"]
    final_json["test"] = {k: ft[k] for k in _summary_cols(t) if k not in
                          ("approach", "method", "candidate", "threshold", "criteria_not_met", "selection_margin_met")}
    final_json["test_meets_criteria"] = bool(miss == "")
    final_json["test_criteria_not_met"] = miss
    final_json["test_note"] = ("Test was evaluated after the model and thresholds were locked; the choice was not "
                               "revised. " + ("All three requirements are met on test." if miss == "" else
                                              f"Not every requirement is met on test: {miss}."))
    (T / "selected_final_model.json").write_text(json.dumps(final_json, indent=2, default=float))
    print(t[SHOW + ["final_model"]].round(4).to_string(index=False))
    print(final_json["test_note"], "| Fairlearn cross-check:", crosschecks)


if __name__ == "__main__":
    {"fit": run_fit, "validate": run_validate, "cvfit": run_cvfit, "cv": run_cv,
     "test": run_test}[sys.argv[1]](*map(int, sys.argv[2:]))
