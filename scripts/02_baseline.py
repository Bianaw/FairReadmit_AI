"""Stage B - base models on the raw (imbalanced) data + fairness audit + base-model selection.

Run from the repository root (after stage A and the model search):
    python scripts/01_eda.py
    python scripts/05_model_improvement.py   # model search: tuning, features, encodings (cached)
    python scripts/07_ensembles.py           # model search: soft voting and stacking
    python scripts/12_max_accuracy.py exact  # joint search of model + age thresholds (validation)
    python scripts/13_lock_selection.py      # the approved choice, frozen before any test run
    python scripts/02_baseline.py

Candidates
  1. Classical baselines (unchanged since the first version of stage B, refitted
     here): {logistic regression, XGBoost} x {with, without protected attributes},
     default settings, no resampling, no class weights.
  2. Model-search candidates, read from the verified cache of the model search
     (outputs/stage_F/cache): six tuned algorithms (logistic regression, XGBoost,
     LightGBM, CatBoost, Random Forest, Extra Trees) x {with, without protected
     attributes} x {stage-B features, + engineered features}, categorical-encoding
     and feature-selection variants, and the ensembles (soft voting, stacking).
     Hyperparameters were tuned by patient-grouped CV inside TRAIN only.

For every candidate:
  * one-threshold results, thresholds chosen on the validation split (16%) only:
        default 0.5 | best_f1 (comparison rule) | accuracy_first (project rule: highest
        accuracy with balanced accuracy >= config.SELECT_MIN_BALANCED_ACCURACY)
  * full performance + fairness report on VALIDATION (used for selection) and on
    TEST (reported only; never used for a choice).

Selection of the base model for stage C (VALIDATION only): the final system is a model
WITH age-group thresholds, so the model and its thresholds are chosen together. For every
model without protected inputs, the exact search finds the highest accuracy that meets the
three requirements with the safety margin (config.SELECT_*); the most accurate one wins.
With ONE threshold this model is not the most accurate of the list: both numbers are in
baseline_selection_validation.csv. The result must equal outputs/tables/locked_selection.json.
Dummy classifiers are reported next to it. Models with protected inputs stay in every table
for the with / without audit but are outside the selection pool.
Test results of the earlier versions had already been seen, so the test split is
not a fully independent sample (documented in docs/).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from readmission_fairness import config as C, data, metrics, models, plots  # noqa: E402
from readmission_fairness import improvement as I  # noqa: E402
from readmission_fairness.threshold_search import Exact, stable_groups  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
CLASSICAL = [(m, p) for m in models.MODEL_NAMES for p in (True, False)]
SEARCH = C.OUTPUT_DIR / "stage_F"
ALGO_LABEL = {"logreg": "Logistic regression", "xgboost": "XGBoost", "lightgbm": "LightGBM",
              "catboost": "CatBoost", "random_forest": "Random Forest", "extra_trees": "Extra Trees",
              "dummy_most_frequent": "Dummy (most frequent)",
              "dummy_stratified": "Dummy (stratified random)"}
ENS_LABEL = {"vote_prob": "Soft voting (probabilities)", "vote_logit": "Soft voting (log-odds)",
             "stack": "Stacking (logistic regression on log-odds)"}
MEMBER_SHORT = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost",
                "random_forest": "RF"}


def search_candidates() -> list[dict]:
    """Model-search candidates with their specification (no fitting here)."""
    vm = pd.read_csv(SEARCH / "tables" / "validation_models.csv")
    tuned = json.loads((SEARCH / "tables" / "tuned_params.json").read_text())
    out = []
    for r in vm.to_dict("records"):
        if r["group"] not in ("tuned", "encoding", "feature selection", "dummy"):
            continue
        enc = r["encoding"]
        feats = r["features"]
        label = ALGO_LABEL[r["algo"]]
        if r["group"] != "dummy":
            label += " (tuned"
            label += ", + engineered features" if "engineered" in feats else ""
            label += f", {feats}" if feats.startswith("top") else ""
            label += f", {enc} encoding" if r["group"] == "encoding" else ""
            label += ")"
        out.append({"key": r["model"], "label": label, "algorithm": r["algo"],
                    "family": "reference" if r["group"] == "dummy" else
                    ("feature selection" if r["group"] == "feature selection" else "tuned"),
                    "protected": r["protected"], "features": feats, "encoding": enc,
                    "params": tuned.get(r["algo"], {}), "members": None})
    ens = SEARCH / "tables" / "ensembles_validation.csv"
    if ens.exists():
        for r in pd.read_csv(ens).to_dict("records"):
            if r["kind"] == "single":
                continue
            mem = r["members"].split("+")
            out.append({"key": r["model"],
                        "label": f"{ENS_LABEL[r['kind']]}: " + " + ".join(MEMBER_SHORT[m] for m in mem),
                        "algorithm": "ensemble", "family": "ensemble", "protected": "without",
                        "features": "stage B + engineered", "encoding": "per member",
                        "params": {"kind": r["kind"], "weights": json.loads(r["weights"]),
                                   "intercept": r["intercept"]},
                        "members": mem, "member_params": {m: tuned[m] for m in mem}})
    return out


class Report:
    """Collects the validation / test tables of every candidate."""

    def __init__(self):
        self.rows = {k: [] for k in ("val_over", "val_sum", "val_grp", "over", "sum", "grp", "thr")}
        self.cross = {"passed": 0, "skipped (metric undefined in a group)": 0}

    def add(self, meta, val, test, val_score, test_score, plot_title=None, plot_file=None):
        """Thresholds on validation; reports on validation and test."""
        yv = val[C.TARGET]
        ap_t, ap_note = models.accuracy_first_threshold(yv, val_score)
        thresholds = {"default_0.5": C.DEFAULT_THRESHOLD,
                      "best_f1": models.best_f1_threshold(yv, val_score),
                      C.THRESHOLD_RULE: ap_t}
        for rule, t in thresholds.items():
            v = metrics.classification_metrics(yv, (val_score >= t).astype(int))
            self.rows["thr"].append({**meta, "rule": rule, "threshold": t,
                                     "note": ap_note if rule == C.THRESHOLD_RULE else "",
                                     **{f"val_{k}": v[k] for k in ("accuracy", "balanced_accuracy", "recall_TPR", "FNR",
                                                                     "FPR", "precision", "f1", "selection_rate")}})
            m = {**meta, "rule": rule, "threshold": t}
            o, g, s = metrics.full_report(yv, (val_score >= t).astype(int), val_score, val)
            self.rows["val_over"].append({**m, **o})
            self.rows["val_sum"].append(s.assign(**m))
            for attr, tab in g.items():
                self.rows["val_grp"].append(tab.reset_index(names="group").assign(attribute=attr, **m))
            yhat = (test_score >= t).astype(int)
            o, g, s = metrics.full_report(test[C.TARGET], yhat, test_score, test)
            self.rows["over"].append({**m, **o})
            self.rows["sum"].append(s.assign(**m))
            for attr, tab in g.items():
                ok = metrics.fairlearn_crosscheck(test[C.TARGET], yhat, test[attr].astype(str), tab)
                self.cross["passed" if ok else "skipped (metric undefined in a group)"] += 1
                self.rows["grp"].append(tab.reset_index(names="group").assign(attribute=attr, **m))
            if rule == C.THRESHOLD_RULE and plot_file:
                plots.group_error_rates(g, f"{plot_title} (threshold {t:.3f})", plot_file)
        return thresholds

    def frames(self):
        lead = ["key", "model", "family", "protected", "features", "rule"]

        def order(df, extra=()):
            return df[lead + list(extra) + [c for c in df if c not in lead + list(extra)]]
        r = self.rows
        return {
            "baseline_overall.csv": order(pd.DataFrame(r["over"])),
            "baseline_fairness_summary.csv": order(pd.concat(r["sum"], ignore_index=True)),
            "baseline_by_group.csv": order(pd.concat(r["grp"], ignore_index=True),
                                           ("threshold", "attribute", "group")),
            "baseline_thresholds_validation.csv": order(pd.DataFrame(r["thr"])),
            "validation_overall.csv": order(pd.DataFrame(r["val_over"])),
            "validation_fairness_summary.csv": order(pd.concat(r["val_sum"], ignore_index=True)),
            "validation_by_group.csv": order(pd.concat(r["val_grp"], ignore_index=True),
                                             ("threshold", "attribute", "group")),
        }


GOAL_GRID = np.round(np.arange(0.005, 0.996, 0.005), 3)


def accuracy_goals(y, s) -> dict:
    """Highest accuracy of one score with a single threshold (GOAL_GRID): without any
    condition, and with balanced accuracy >= the requirement."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(s)[None, :] >= GOAL_GRID[:, None]
    tp = (pred & (y == 1)).sum(1)
    tn = (~pred & (y == 0)).sum(1)
    acc, rec = (tp + tn) / len(y), tp / y.sum()
    ok = (rec + tn / (y == 0).sum()) / 2 >= C.MIN_BALANCED_ACCURACY
    return {"max_accuracy": float(acc.max()),
            "recall_at_max_accuracy": float(rec[np.lexsort((-rec, -acc))[0]]),
            "guarded_max_accuracy": float(acc[ok].max()) if ok.any() else None}


def joint_search(scores: dict, keys, val) -> pd.DataFrame:
    """Per model: the most accurate age-group thresholds that meet the requirements with
    the safety margin (exact search, VALIDATION only)."""
    y = val[C.TARGET].to_numpy().astype(int)
    groups = stable_groups(y, val)

    def one(k):
        ex = Exact(y, scores[k][0], val, groups, per_age=True)
        j, _ = ex.best(C.SELECT_MIN_BALANCED_ACCURACY, C.SELECT_MAX_EO_GAP)
        if j is None:
            return {"key": k, "age_thresholds": None}
        return {"key": k, "age_thresholds": json.dumps(ex.thr(j)), "age_accuracy": ex.acc[j],
                "age_balanced_accuracy": ex.bal[j], "age_recall": ex.tp[j] / ex.P, "age_worst_EO": ex.eo[j]}
    with ThreadPoolExecutor(3) as pool:
        return pd.DataFrame(list(pool.map(one, keys)))


def selection_table(v_over: pd.DataFrame, v_sum: pd.DataFrame) -> pd.DataFrame:
    """Validation metrics of every candidate at its single accuracy-first threshold."""
    c = v_over[v_over["rule"] == C.SELECTION_RULE].copy()
    s = v_sum[(v_sum["rule"] == C.SELECTION_RULE) & (v_sum["scope"] == "stable groups")]
    worst = s.groupby("key")["equalized_odds_difference"].max()
    c["worst_EO_stable"] = c["key"].map(worst)
    c["meets_performance"] = ((c["accuracy"] >= C.MIN_ACCURACY)
                              & (c["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY))
    return c[["key", "model", "family", "protected", "features", "threshold", "accuracy",
              "balanced_accuracy", "recall_TPR", "FPR", "precision", "f1", "pr_auc", "roc_auc",
              "worst_EO_stable", "meets_performance"]]


def in_pool(table: pd.DataFrame) -> pd.Series:
    """Selection pool: no protected attributes as inputs, no reference (dummy) models."""
    return (table["protected"] == "without") & (table["family"] != "reference")


def select_baseline(table: pd.DataFrame) -> pd.Series:
    """The most accurate model with age-group thresholds that meets the requirements with
    the safety margin; ties -> smaller Equalized Odds gap."""
    pool = table[in_pool(table) & table["age_accuracy"].notna()]
    if pool.empty:
        raise ValueError("no candidate meets the selection criteria")
    return pool.sort_values(["age_accuracy", "age_worst_EO"], ascending=[False, True]).iloc[0]


def dummy_reference(v_over: pd.DataFrame) -> dict:
    """The Dummy classifiers at their own predictions (default 0.5 rule): the
    'predict the majority class' yardstick for accuracy."""
    d = v_over[(v_over["family"] == "reference") & (v_over["rule"] == "default_0.5")]
    return {r["key"]: {k: _num(r[k]) for k in ("accuracy", "balanced_accuracy", "recall_TPR",
                                                "precision", "f1", "FPR")}
            for _, r in d.iterrows()}


def _num(v):
    v = float(v)
    return None if v != v else v


def main():
    for d in (C.TABLE_DIR, C.MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    T = C.TABLE_DIR
    previous = json.loads((T / "selected_baseline.json").read_text()) \
        if (T / "selected_baseline.json").exists() else None
    df = data.load()
    train, val, test = data.split(df)
    data.assert_no_patient_overlap(train, val, test)
    print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} encounters; "
          f"no patient appears in more than one split")

    rep = Report()
    specs, scores = {}, {}
    # ---------------------------------------------------------------- 1. classical baselines
    for name, with_prot in CLASSICAL:
        prot = "with" if with_prot else "without"
        tag = f"{name}_{prot}_protected"
        label = models.MODEL_NAMES[name]
        pipe = models.fit(models.make_model(name, include_protected=with_prot), train)
        vs, ts = models.predict_proba(pipe, val), models.predict_proba(pipe, test)
        meta = {"key": f"{name}_stageB_{prot}", "model": label, "family": "classical baseline",
                "protected": prot, "features": "stage B"}
        specs[meta["key"]] = {**meta, "algorithm": name, "encoding": "onehot + scaling",
                              "params": "stage-B defaults (models.make_model)", "members": None}
        scores[meta["key"]] = (vs, ts)
        thresholds = rep.add(meta, val, test, vs, ts, f"{label}, {prot} protected attrs",
                             f"05_group_error_rates_{tag}.png")
        models.threshold_curve(val[C.TARGET], vs).to_csv(
            T / f"threshold_curve_validation_{tag}.csv", index=False)
        models.save(pipe, f"baseline_{tag}", thresholds)
        if with_prot:
            plots.threshold_curves(models.threshold_curve(val[C.TARGET], vs), thresholds,
                                   f"{label} (validation)", f"06_thresholds_{name}.png")
        print(f"  {meta['key']:<38} PR-AUC {np.round(metrics.classification_metrics(val[C.TARGET], (vs >= 0.5).astype(int), vs)['pr_auc'], 4)}")

    # ---------------------------------------------------------------- 2. model-search candidates
    for c in search_candidates():
        path = SEARCH / "cache" / f"{c['key']}.joblib"
        if not path.exists():
            print(f"  {c['key']}: not in the model-search cache, skipped")
            continue
        cached = joblib.load(path)
        assert len(cached["val"]) == len(val) and len(cached["test"]) == len(test)
        meta = {k: c[k] for k in ("key", "protected", "features", "family")} | {"model": c["label"]}
        specs[c["key"]] = {**c, "model": c["label"]}
        vs, ts = np.asarray(cached["val"], float), np.asarray(cached["test"], float)
        rep.add(meta, val, test, vs, ts)
        scores[c["key"]] = (vs, ts)
        print(f"  {c['key']:<38} done")

    # ---------------------------------------------------------------- save tables
    fr = rep.frames()
    for name, frame in fr.items():
        frame.to_csv(T / name, index=False)
    (T / "fairlearn_crosscheck.json").write_text(json.dumps(rep.cross, indent=2))

    # ---------------------------------------------------------------- selection (validation)
    table = selection_table(fr["validation_overall.csv"], fr["validation_fairness_summary.csv"])
    table = table.merge(joint_search(scores, table[in_pool(table)]["key"], val), on="key", how="left")
    table.sort_values(["age_accuracy", "accuracy"], ascending=False).to_csv(
        T / "baseline_selection_validation.csv", index=False)
    win = select_baseline(table)
    lock = json.loads((T / "locked_selection.json").read_text())
    assert win["key"] == lock["key"] and json.loads(win["age_thresholds"]) == lock["group_thresholds"], \
        "differs from the locked selection"
    pool = table[in_pool(table)]
    spec = specs[win["key"]]
    selection = {
        "key": win["key"], "model": win["model"], "algorithm": spec["algorithm"],
        "family": spec["family"], "protected_attributes": "without",
        "features": spec["features"],
        "input_features": data.feature_columns(False, "engineered" in spec["features"]),
        "encoding": spec["encoding"], "params": spec["params"], "members": spec["members"],
        "member_params": spec.get("member_params"),
        "threshold_rule": C.SELECTION_RULE, "threshold": float(win["threshold"]),
        "validation_accuracy": float(win["accuracy"]),
        "validation_balanced_accuracy": float(win["balanced_accuracy"]),
        "validation_recall": float(win["recall_TPR"]), "validation_FPR": float(win["FPR"]),
        "validation_precision": float(win["precision"]), "validation_f1": float(win["f1"]),
        "validation_pr_auc": float(win["pr_auc"]), "validation_roc_auc": float(win["roc_auc"]),
        "validation_worst_EO_stable": float(win["worst_EO_stable"]),
        "with_age_thresholds": {"accuracy": float(win["age_accuracy"]), "worst_EO": float(win["age_worst_EO"]),
                                "thresholds": lock["group_thresholds"]},
        "criteria": lock["criteria"], "selection_margin": lock["selection_margin"],
        "dummy_reference_validation": dummy_reference(fr["validation_overall.csv"]),
        "candidates_evaluated": int(table["key"].nunique()),
        "candidates_in_pool": len(pool),
        "candidates_meeting_criteria_with_age_thresholds": int(pool["age_accuracy"].notna().sum()),
        "runner_up": {k: pool.sort_values("age_accuracy", ascending=False).iloc[1][k]
                      for k in ("key", "model", "age_accuracy", "age_worst_EO")},
        "most_accurate_with_one_threshold": {k: pool.sort_values("accuracy", ascending=False).iloc[0][k]
                                             for k in ("key", "model", "accuracy", "worst_EO_stable")},
        "rule": "pool: no protected attributes as inputs; model and age-group thresholds chosen "
                f"together: highest validation accuracy with balanced accuracy >= "
                f"{C.SELECT_MIN_BALANCED_ACCURACY:.2f} and worst-case EO gap <= {C.SELECT_MAX_EO_GAP:.2f}. "
                "'threshold' is the single threshold of the model before mitigation: highest "
                f"validation accuracy with balanced accuracy >= {C.SELECT_MIN_BALANCED_ACCURACY:.2f}",
        "data_used": "train (fit, hyperparameter tuning by grouped CV) + validation (threshold "
                     "and selection); test not used",
        "previous_selection": ({k: previous.get(k) for k in ("key", "model", "threshold_rule",
                                                             "threshold", "validation_accuracy",
                                                             "validation_recall")}
                               if previous and previous.get("threshold_rule") != C.THRESHOLD_RULE
                               else (previous or {}).get("previous_selection")),
    }
    (T / "selected_baseline.json").write_text(json.dumps(selection, indent=2, default=float))
    cached = joblib.load(SEARCH / "cache" / f"{win['key']}.joblib") \
        if win["family"] != "classical baseline" else None
    if cached is not None:
        joblib.dump({"pipeline": cached["pipe"], "features": list(cached["pipe"].features_),
                     "spec": {k: v for k, v in spec.items()}, "threshold": selection["threshold"]},
                    C.MODEL_DIR / "selected_base_model.joblib")

    # ---------------------------------------------------------------- accuracy goals
    goals = []
    for k, (vs, ts) in scores.items():
        sp = specs[k]
        goals.append({"key": k, "model": sp["model"], "family": sp["family"],
                      "protected": sp["protected"], "features": sp["features"],
                      **{f"val_{a}": b for a, b in accuracy_goals(val[C.TARGET], vs).items()}})
    goals = pd.DataFrame(goals)
    goals["selected_base"] = goals["key"] == win["key"]
    goals.to_csv(T / "accuracy_goals_validation.csv", index=False)
    # threshold scenarios of the selected base: chosen on VALIDATION, the same
    # thresholds then read on TEST (reported only)
    vs, ts = scores[win["key"]]
    grid = np.union1d(I.GRID, [selection["threshold"]])
    tv, tt = (I.threshold_table(val[C.TARGET], vs, val, grid=grid),
              I.threshold_table(test[C.TARGET], ts, test, grid=grid))
    keep = ["threshold", "accuracy", "balanced_accuracy", "recall", "precision", "f1", "FPR",
            "FNR", "selection_rate", "worst_EO", "EO_race", "EO_age_group", "EO_gender"]
    sc_rows = []
    shown = {C.THRESHOLD_RULE: "highest accuracy with balanced accuracy >= "
                               f"{C.SELECT_MIN_BALANCED_ACCURACY:.2f} (project rule, one threshold)",
             **{k: d for k, d in I.SCENARIOS.items() if k != "accuracy_priority"}}
    for sc, desc in shown.items():
        r, ok = ((tv.loc[(tv["threshold"] - selection["threshold"]).abs().idxmin()], True)
                 if sc == C.THRESHOLD_RULE else I.pick_threshold(tv, sc))
        rt = tt.loc[(tt["threshold"] - r["threshold"]).abs().idxmin()]
        for split, row in (("validation", r), ("test", rt)):
            sc_rows.append({"scenario": sc, "rule": desc, "feasible_on_validation": ok,
                            "split": split, **{k: row[k] for k in keep}})
    pd.DataFrame(sc_rows).to_csv(T / "selected_base_scenarios.csv", index=False)
    for split, tab in (("validation", tv), ("test", tt)):
        tab[["threshold", "accuracy", "balanced_accuracy", "recall", "precision", "f1", "FPR",
             "worst_EO"]].to_csv(T / f"threshold_curve_{split}_selected_base.csv", index=False)

    summ = fr["baseline_fairness_summary.csv"]
    classical = summ[summ["family"] == "classical baseline"]
    plots.protected_ablation(classical[classical["rule"] == C.THRESHOLD_RULE],
                             "equalized_odds_difference", "07_with_vs_without_protected_EO.png")
    plots.protected_ablation(classical[classical["rule"] == C.THRESHOLD_RULE],
                             "TPR_gap", "07_with_vs_without_protected_TPR_gap.png")
    plots.model_search_selection(table, win["key"], "08a_model_search_accuracy_validation.png")

    print("\nValidation, top 15 with age-group thresholds:\n",
          table.sort_values("age_accuracy", ascending=False)[
              ["key", "threshold", "accuracy", "worst_EO_stable", "age_thresholds", "age_accuracy", "age_worst_EO"]]
          .head(15).round(4).to_string(index=False))
    print("\nFairlearn cross-check:", rep.cross)
    print("\nSelected base model for stage C (validation only):\n", json.dumps(selection, indent=2,
                                                                           default=float))


if __name__ == "__main__":
    main()
