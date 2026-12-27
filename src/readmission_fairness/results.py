"""Stage E: read-only access to the research results for the web interface.

Every number the interface shows about the research (dataset, fairness, model
comparison) is read here from the files that stages A-C wrote to
`outputs/tables`. Nothing is recomputed, re-selected or re-thresholded, and no
result is typed into the HTML. When a file or a value is missing, the value is
`None` and the page shows "Not available" instead of a number.

Files are re-read when they change on disk (cache keyed on modification time),
so re-running the experiments updates the interface without a restart.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from . import config as C

# Display names / categories for the mitigation approaches (values of the
# `approach` and `method` columns written by stage C).
METHOD_CATEGORY = {"baseline": "Baseline", "pre": "Pre-processing",
                   "in": "In-processing", "post": "Post-processing"}
APPROACH_LABELS = {
    "baseline": "Baseline Model",
    "random_oversampling": "Random Oversampling",
    "random_undersampling": "Random Undersampling",
    "hybrid_resampling": "Hybrid Resampling",
    "weighted_loss": "Group and Class Weighted Loss",
    "group_threshold": "Group Threshold Adjustment",
    "threshold_optimizer": "Fairlearn ThresholdOptimizer",
}
PARAMETER_LABELS = {
    "iterations": "number of trees", "depth": "tree depth", "learning_rate": "learning rate",
    "l2_leaf_reg": "L2 regularisation", "scale_pos_weight": "weight of the readmitted class",
}
ATTRIBUTE_LABELS = {"age_group": "Age", "race": "Race", "gender": "Gender"}

# Fairness metrics as written in the *_fairness_summary.csv files.
# better: "lower" = a smaller value is fairer; "one" = closer to 1 is fairer.
FAIRNESS_METRICS = [
    {"key": "equalized_odds_difference", "label": "Equalized Odds", "better": "lower",
     "help": "Largest gap between groups in either TPR or FPR (max of the two)."},
    {"key": "equal_opportunity_difference", "label": "Equal Opportunity", "better": "lower",
     "help": "Largest gap between groups in recall (TPR) among patients who were readmitted."},
    {"key": "demographic_parity_difference", "label": "Demographic Parity", "better": "lower",
     "help": "Largest gap between groups in the share of patients flagged."},
    {"key": "disparate_impact_ratio", "label": "Disparate Impact", "better": "one",
     "help": "Lowest flag rate divided by highest flag rate (1.0 = equal rates)."},
    {"key": "TPR_gap", "label": "TPR Gap", "better": "lower",
     "help": "Max minus min true positive rate (recall) across groups."},
    {"key": "FPR_gap", "label": "FPR Gap", "better": "lower",
     "help": "Max minus min false positive rate across groups."},
    {"key": "FNR_gap", "label": "FNR Gap", "better": "lower",
     "help": "Max minus min false negative rate (missed readmissions) across groups."},
]

# What was configured in every mitigation candidate (scripts/03_mitigation.py), in plain words.
_CELLS = {"kamiran": "same readmission share in every group", "balanced": "50% / 50% classes in every group"}
_GROUPS = {"age_group": "age", "racexage_groupxgender": "race × age × gender"}
MITIGATION_PARAMETERS = {
    "baseline": "One threshold for every patient",
    **{f"pre_random_oversampling_ratio{x}": f"Readmitted : not readmitted = {x} : 1 after duplication" for x in C.SAMPLING_RATIOS},
    **{f"pre_random_undersampling_ratio{x}": f"Readmitted : not readmitted = {x} : 1 after removal" for x in C.SAMPLING_RATIOS},
    **{f"pre_resample_{g}_{k}": f"Groups: {gl}; target: {kl}" for g, gl in _GROUPS.items() for k, kl in _CELLS.items()},
    **{f"in_weights_{g}_{k}": f"Weights by {gl} and class; target: {kl}" for g, gl in _GROUPS.items() for k, kl in _CELLS.items()},
    "post_group_accuracy_age_group": "Threshold per age group, accuracy only",
    "post_group_accuracy_EO_age_group": "Threshold per age group, accuracy under the fairness limit",
    "post_threshold_optimizer_age_group_accuracy": "Equalized odds by age; objective: accuracy",
    "post_threshold_optimizer_age_group_balanced_accuracy": "Equalized odds by age; objective: balanced accuracy",
}

# Parameter Experiments (Model Comparison page): what was varied in each method. `values` are the
# settings of the stage-C candidates (scripts/03_mitigation.py), in the order of `columns`.
_ONE = ("Every configuration was trained on its own version of the training data and has one threshold for all "
        f"patients: the most accurate one with balanced accuracy of at least {C.SELECT_MIN_BALANCED_ACCURACY:.2f}.")
_RATIO = ("The original training ratio is about 0.13 : 1. Only the training data was resampled; validation and test keep "
          "their real class balance. ")
_WEIGHTS = ("Every configuration was trained with its own sample weights and has one threshold for all patients: "
            f"the most accurate one with balanced accuracy of at least {C.SELECT_MIN_BALANCED_ACCURACY:.2f}.")
_GROUPED = {f"{g}_{k}": [gl.capitalize(), kl.capitalize()] for g, gl in _GROUPS.items() for k, kl in _CELLS.items()}
EXPERIMENTS = {
    "random_oversampling": {
        "columns": ["Sampling ratio (readmitted : not readmitted)"], "note": _RATIO + _ONE,
        "values": {f"pre_random_oversampling_ratio{x}": [f"{x} : 1"] for x in C.SAMPLING_RATIOS}},
    "random_undersampling": {
        "columns": ["Sampling ratio (readmitted : not readmitted)"], "note": _RATIO + _ONE,
        "values": {f"pre_random_undersampling_ratio{x}": [f"{x} : 1"] for x in C.SAMPLING_RATIOS}},
    "hybrid_resampling": {
        "columns": ["Groups balanced", "Target"], "note": _ONE,
        "values": {f"pre_resample_{k}": v for k, v in _GROUPED.items()}},
    "weighted_loss": {
        "columns": ["Groups weighted", "Target"], "note": _WEIGHTS,
        "values": {f"in_weights_{k}": v for k, v in _GROUPED.items()}},
    "group_threshold": {
        "columns": ["Goal", "Balanced Accuracy limit", "Equalized Odds limit"],
        "note": ("The model is the same in every row; only the three age-group thresholds change. The final setting is "
                 "the most accurate one that keeps the full safety margin. Looser limits give higher accuracy but come "
                 "closer to missing a requirement. The setting with the highest recall finds more readmissions but is "
                 "less accurate."),
        "values": {"post_group_accuracy_age_group": ["Highest accuracy in each group", "≥ 0.560 in each group", "None"],
                   "post_group_accuracy_EO_age_group": ["Highest accuracy", "≥ 0.560", "≤ 0.05"]}},
    "threshold_optimizer": {
        "columns": ["Fairness constraint", "Objective"],
        "note": ("The model is the same in every row. Fairlearn picks one of two thresholds per age group at random, "
                 "with the probability shown. In some groups a share of the patients gets a random decision instead."),
        "values": {"post_threshold_optimizer_age_group_accuracy": ["Equalized Odds by age", "Accuracy"],
                   "post_threshold_optimizer_age_group_balanced_accuracy": ["Equalized Odds by age", "Balanced Accuracy"]}},
}

# Algorithms with a learning rate in the stage-B search, and the value used when none was listed.
LEARNING_RATE_MODELS = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
DEFAULT_LEARNING_RATE = 0.05

# Overall metrics of the comparison tables (column -> label).
PERFORMANCE_METRICS = [
    ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Accuracy"),
    ("recall_TPR", "Recall"), ("precision", "Precision"), ("f1", "F1-score"),
    ("FPR", "FPR"), ("FNR", "FNR"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
    ("worst_EO_stable", "Equalized Odds (worst, stable groups)"),
]
SPLITS = ("validation", "test")

FAMILY_LABELS = {"classical baseline": "Classical baseline", "tuned": "Tuned model",
                 "feature selection": "Tuned + feature selection", "ensemble": "Ensemble",
                 "reference": "Reference (dummy)"}

# Algorithms of the stage-B summary table (prefix of the candidate key).
ALGORITHMS = [("Logistic Regression", "logreg_"), ("Random Forest", "random_forest_"),
              ("Extra Trees", "extra_trees_"), ("XGBoost", "xgboost_"), ("LightGBM", "lightgbm_"),
              ("CatBoost", "catboost_"), ("Soft-voting ensemble", "ens_vote_"),
              ("Stacking ensemble", "ens_stack_")]


# --------------------------------------------------------------------- helpers
def _clean(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _records(df: pd.DataFrame | None) -> list[dict]:
    if df is None:
        return []
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def _fmt_thresholds(t) -> str:
    """'{"<30": 0.07, ...}' -> '<30: 0.070 · 30-60: 0.085 · 60+: 0.100' (age order)."""
    try:
        d = json.loads(t) if isinstance(t, str) else t
    except ValueError:
        return str(t)
    if not isinstance(d, dict):
        return f"{d:.4g}" if isinstance(d, float) else str(t)
    order = [g for g in C.GROUP_ORDER["age_group"] if g in d] + [g for g in d if g not in C.GROUP_ORDER["age_group"]]
    return " · ".join(f"{show_group(g)}: {float(d[g]):.4g}" for g in order)


def show_group(g) -> str:
    """Group name for the screen (the 30-60 key holds ages 30 to 59)."""
    return C.GROUP_DISPLAY.get(g, str(g))


def nearly_same(a, b, digits: int = 3) -> bool:
    """Different values that look identical once rounded for the screen."""
    return a is not None and b is not None and a != b and f"{a:.{digits}f}" == f"{b:.{digits}f}"


def _fmt_randomised(rule) -> str | None:
    """Decision rule of a Fairlearn ThresholdOptimizer (threshold_optimizer_rules.json) in words."""
    if not rule:
        return None
    out = []
    for g, r in rule.items():
        t = " or ".join(f"> {p['score_above']:.3f} ({p['probability']:.1%})" for p in r["parts"])
        rnd = (f"; {r['p_ignore']:.1%} of patients: random, flagged with probability {r['prediction_constant']:.1%}"
               if r["p_ignore"] > 0 else "")
        out.append(f"{show_group(g)}: {t}{rnd}")
    return " · ".join(out)


def _pct_change(before, after):
    if before in (None, 0) or after is None:
        return None
    return (after - before) / before


class ResearchResults:
    """Loads the stage A-C output tables on demand."""

    def __init__(self, table_dir: Path = C.TABLE_DIR):
        self.table_dir = Path(table_dir)
        self._cache: dict[str, tuple[float, object]] = {}

    # ---------------------------------------------------------------- file access
    def _load(self, name: str):
        path = self.table_dir / name
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        hit = self._cache.get(name)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            if name.endswith(".json"):
                obj = json.loads(path.read_text(encoding="utf-8"))
            else:
                obj = pd.read_csv(path)
        except (OSError, ValueError):
            return None
        self._cache[name] = (mtime, obj)
        return obj

    def csv(self, name: str) -> pd.DataFrame | None:
        obj = self._load(name)
        return obj.copy() if isinstance(obj, pd.DataFrame) else None

    def json(self, name: str) -> dict | None:
        obj = self._load(name)
        return obj if isinstance(obj, dict) else None

    def available(self) -> dict[str, bool]:
        names = ["selected_final_model.json", "mitigation_comparison_validation.csv",
                 "mitigation_comparison_test.csv", "eda_class_balance.csv",
                 "mitigation_validation_fairness_summary.csv",
                 "mitigation_test_fairness_summary.csv", "mitigation_test_by_group.csv",
                 "split_profile.csv", "missing_summary.csv"]
        return {n: (self.table_dir / n).exists() for n in names}

    # ---------------------------------------------------------------- comparison
    def comparison(self, split: str) -> list[dict]:
        """One row per approach (baseline + the winner of every approach), in the
        order of `mitigation_comparison_<split>.csv`."""
        df = self.csv(f"mitigation_comparison_{split}.csv")
        if df is None:
            return []
        eligible_col = "eligible" if "eligible" in df.columns else "eligible_on_validation"
        rows = []
        for r in _records(df):
            rows.append({
                "approach": r.get("approach"),
                "name": APPROACH_LABELS.get(r.get("approach"), r.get("approach_name")),
                "source_name": r.get("approach_name"),
                "method": r.get("method"),
                "category": METHOD_CATEGORY.get(r.get("method"), r.get("method")),
                "candidate": r.get("candidate"),
                "threshold": r.get("threshold"), "threshold_text": _fmt_thresholds(r.get("threshold")),
                "eligible_on_validation": bool(r.get(eligible_col)),
                "final_model": bool(r.get("final_model")),
                "criteria_not_met": r.get("criteria_not_met") or None,
                "parameters": MITIGATION_PARAMETERS.get(r.get("candidate")),
                "metrics": {k: r.get(k) for k, _ in PERFORMANCE_METRICS},
                "eo": {a: r.get(f"EO_{a}") for a in ATTRIBUTE_LABELS},
                "confusion": ({k: r.get(k) for k in ("TP", "FP", "FN", "TN")}
                              if "TP" in r else None),
            })
        return rows

    def _pair(self, split: str):
        """(baseline row, final row) of the comparison table, or (None, None)."""
        rows = self.comparison(split)
        base = next((r for r in rows if r["approach"] == "baseline"), None)
        final = next((r for r in rows if r["final_model"]), None)
        return base, final

    # ---------------------------------------------------------------- final model
    def final_model(self) -> dict | None:
        s = self.json("selected_final_model.json")
        if s is None:
            return None
        thresholds = s.get("group_thresholds") or {}
        order = C.GROUP_ORDER["age_group"]
        return {
            "approach": s.get("approach"),
            "category": METHOD_CATEGORY.get(s.get("category"), s.get("category")),
            "candidate": s.get("candidate"),
            "model_type": s.get("model_type"),
            "protected_inputs": s.get("protected_attributes_as_model_inputs"),
            "n_features": len(s.get("input_features") or []),
            "decision_inputs": s.get("decision_inputs_besides_features") or [],
            "group_attribute": s.get("group_attribute"),
            "group_thresholds": [{"group": g, "threshold": thresholds.get(g)}
                                 for g in order if g in thresholds],
            "threshold": s.get("threshold"),
            "requirements": {split: self.requirements(s.get(split) or {}) for split in SPLITS},
            "requirements_note": self._requirements_note(s),
            "dummy": (s.get("dummy_reference_validation") or {}).get("dummy_most_frequent"),
            "selection_rule": s.get("selection_rule"),
            "data_used_for_selection": s.get("data_used_for_selection"),
            "reason": s.get("reason"),
            "validation": s.get("validation") or {},
            "test": s.get("test") or {},
            "test_meets_criteria": s.get("test_meets_criteria"),
            "test_criteria_not_met": s.get("test_criteria_not_met"),
            "test_note": s.get("test_note"),
            "parameters": self._parameters((s.get("base_model") or {}).get("params")),
            "validation_ranking": [
                {**r, "name": self._candidate_name(r.get("candidate"))}
                for r in s.get("validation_ranking") or []],
        }

    def _candidate_name(self, candidate: str | None) -> str | None:
        for r in self.comparison("validation"):
            if r["candidate"] == candidate:
                return r["name"]
        return candidate

    @staticmethod
    def _parameters(params) -> list[dict]:
        """Tuned hyperparameters of the base model, in plain words."""
        return [{"name": k, "label": PARAMETER_LABELS.get(k, ""), "value": _clean(v)}
                for k, v in (params or {}).items()] if isinstance(params, dict) else []

    @staticmethod
    def requirements(m: dict) -> list[dict]:
        """The three project requirements against one set of metrics."""
        rows = [("Accuracy", "accuracy", "≥", C.MIN_ACCURACY, "pct"),
                ("Equalized Odds gap (worst case)", "worst_EO_stable", "≤", C.MAX_EO_GAP, "num"),
                ("Balanced Accuracy", "balanced_accuracy", "≥", C.MIN_BALANCED_ACCURACY, "num")]
        out = []
        for label, key, sign, limit, kind in rows:
            v = _clean(m.get(key))
            met = None if v is None else bool(v >= limit - 1e-9 if sign == "≥" else v <= limit + 1e-9)
            out.append({"label": label, "key": key, "sign": sign, "limit": limit, "kind": kind,
                        "value": v, "met": met})
        return out

    def _requirements_note(self, s: dict) -> str | None:
        """One sentence that keeps the validation and the test verdicts apart."""
        val, test = (self.requirements(s.get(x) or {}) for x in SPLITS)
        missed = [q for q in test if q["met"] is False]
        if any(q["met"] is not True for q in val) or not missed:
            return None
        names = "; ".join(f"{q['label']} {q['value']:.3f}, limit {q['sign']} {q['limit']:.2f}" for q in missed)
        which = "the fairness requirement is" if [q["key"] for q in missed] == ["worst_EO_stable"] else "not every requirement is"
        verb = f"{which} not met" if which.startswith("the") else f"{which} met"
        return f"All three requirements are met on validation only. On test, {verb}: {names}."

    def criteria(self) -> dict:
        return {"min_accuracy": C.MIN_ACCURACY, "max_eo": C.MAX_EO_GAP,
                "min_balanced_accuracy": C.MIN_BALANCED_ACCURACY,
                "select_min_balanced_accuracy": C.SELECT_MIN_BALANCED_ACCURACY,
                "select_max_eo": C.SELECT_MAX_EO_GAP,
                "min_pos_stable": C.MIN_POSITIVES_FOR_STABLE,
                "min_neg_stable": C.MIN_NEGATIVES_FOR_STABLE}

    def ethical_price(self) -> dict | None:
        """Missed readmissions and false alerts of the final model next to the previous
        version of the project (scripts/14_ethical_price.py)."""
        return self.json("ethical_price.json")

    def stability(self) -> dict | None:
        """The final model in the cross-validation stability check."""
        base, fin = self._pair("validation")
        rows = {r["candidate"]: r for r in self.cv_summary()}
        out, folds = rows.get((fin or {}).get("candidate")), self.csv("mitigation_cv_folds.csv")
        if out is None or folds is None:
            return None
        # Folds in which the youngest group has enough cases to enter the gap at all.
        d = folds[folds["stable_groups_age_group"] == len(C.GROUP_ORDER["age_group"])]
        gaps = {c: d[d["candidate"] == c]["worst_EO_stable"].tolist() for c in (fin["candidate"], base["candidate"])}
        thr = [json.loads(t)[C.GROUP_ORDER["age_group"][0]]
               for t in folds[folds["candidate"] == fin["candidate"]]["threshold"].dropna()]
        held = sum(g <= C.MAX_EO_GAP for g in gaps[fin["candidate"]])
        return {**out, "eo_mean_baseline": (rows.get(base["candidate"]) or {}).get("eo_mean"),
                "folds_young": len(gaps[fin["candidate"]]), "folds_young_ok": held,
                "text": (f"In {out['folds']}-fold cross-validation the {C.MAX_EO_GAP:.2f} gap limit held in "
                         f"{int(out['folds_eo_ok'])} folds, but the under-30 group had enough cases to be measured in "
                         f"only {len(gaps[fin['candidate']])}"
                         + (f": there the gap was {max(gaps[fin['candidate']]):.3f} (base model {max(gaps[base['candidate']]):.3f})"
                            if gaps[fin["candidate"]] and gaps[base["candidate"]] else "")
                         + f". The best under-30 threshold moved between {min(thr):.2f} and {max(thr):.2f} across folds."
                         " The fairness result is not proven to carry over to new patients.")}

    # ---------------------------------------------------------------- fairness
    def fairness_summary(self, split: str) -> dict:
        """{scope: {metric: {attribute: {"baseline": v, "final": v}}}} for the
        baseline and the final model, read from the stage-C summary file."""
        df = self.csv(f"mitigation_{split}_fairness_summary.csv")
        base, final = self._pair(split)
        if df is None or base is None or final is None:
            return {}
        out: dict = {}
        for scope in ("stable groups", "all groups"):
            out[scope] = {}
            for m in FAIRNESS_METRICS:
                per_attr = {}
                for a in ATTRIBUTE_LABELS:
                    vals = {}
                    for role, row in (("baseline", base), ("final", final)):
                        sel = df[(df["candidate"] == row["candidate"]) &
                                 (df["attribute"] == a) & (df["scope"] == scope)]
                        vals[role] = _clean(sel[m["key"]].iloc[0]) if len(sel) else None
                    per_attr[a] = vals
                out[scope][m["key"]] = per_attr
        return out

    def group_table(self, split: str) -> list[dict]:
        """Per-group recall / FPR for baseline vs final (stage-C by-group file)."""
        df = self.csv(f"mitigation_{split}_by_group.csv")
        base, final = self._pair(split)
        if df is None or base is None or final is None:
            return []
        rows = []
        for a in ATTRIBUTE_LABELS:
            for g in C.GROUP_ORDER[a]:
                b = df[(df.candidate == base["candidate"]) & (df.attribute == a) & (df.group == g)]
                f = df[(df.candidate == final["candidate"]) & (df.attribute == a) & (df.group == g)]
                if not len(f):
                    continue
                fr, br = _records(f)[0], (_records(b)[0] if len(b) else {})
                rows.append({
                    "attribute": a, "attribute_label": ATTRIBUTE_LABELS[a], "group": g,
                    "n": fr.get("n"), "positives": fr.get("positives"),
                    "stable": bool(fr.get("stable")),
                    "recall_baseline": br.get("recall_TPR"), "recall_final": fr.get("recall_TPR"),
                    "fpr_baseline": br.get("FPR"), "fpr_final": fr.get("FPR"),
                    "recall_ci": [fr.get("recall_ci_low"), fr.get("recall_ci_high")],
                    "selection_rate_final": fr.get("selection_rate"),
                })
        return rows

    def fairness_kpis(self) -> dict:
        out = {}
        for split in SPLITS:
            base, final = self._pair(split)
            if base is None or final is None:
                out[split] = None
                continue
            b = base["metrics"]["worst_EO_stable"]
            f = final["metrics"]["worst_EO_stable"]
            red = _pct_change(b, f)
            out[split] = {"baseline_gap": b, "final_gap": f,
                          "reduction": None if red is None else -red}
        return out

    def how_age_gap_changed(self) -> dict | None:
        """Recall of every age group on test, baseline -> final: did the gap close by helping the
        worst-served group or by serving the best-served one less ("levelling down")?"""
        df, pair = self.csv("mitigation_test_by_group.csv"), self._pair("test")
        if df is None or None in pair or "recall_TPR" not in df:
            return None
        d = df[df["attribute"] == "age_group"].set_index(["candidate", "group"])["recall_TPR"]
        try:
            rows = [(g, float(d[pair[0]["candidate"], g]), float(d[pair[1]["candidate"], g]))
                    for g in C.GROUP_ORDER["age_group"]]
        except KeyError:
            return None
        best, worst = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
        text = ("Recall on test, baseline → final: "
                + "; ".join(f"{show_group(g)} {b:.1%} → {f:.1%}" for g, b, f in rows) + ". ")
        down = best[1] - best[2] > max(worst[2] - worst[1], 0)
        if down:
            text += "A smaller gap reached this way is not a benefit for the patients who are now missed."
        return {"levelled_down": down, "text": text}

    def single_threshold_feasible(self) -> bool | None:
        """Could the base model or any pre- / in-processing variant meet the requirements with one
        threshold tuned for fairness as well? (validation, sensitivity check of stage C)"""
        df = self.csv("mitigation_single_threshold_sensitivity.csv")
        return None if df is None else bool(df[df["rule"] == "requirements"]["feasible"].any())

    def insights(self) -> list[dict]:
        """Ethical findings worded from the numbers (improvements AND regressions)."""
        items: list[dict] = []
        pairs = {s: self._pair(s) for s in SPLITS}
        if any(b is None or f is None for b, f in pairs.values()):
            return items

        def eo(split, role, a):
            b, f = pairs[split]
            return (b if role == "baseline" else f)["eo"][a]

        # One finding per audited attribute.
        for a, label in ATTRIBUTE_LABELS.items():
            vb, vf, tb, tf = (eo("validation", "baseline", a), eo("validation", "final", a),
                              eo("test", "baseline", a), eo("test", "final", a))
            if None in (vb, vf, tb, tf):
                continue

            def change(x, y):
                return ("unchanged" if x == y else "nearly unchanged" if nearly_same(x, y)
                        else "reduced" if y < x else "increased")

            def arrow(x, y):
                return {"reduced": "↓", "increased": "↑"}.get(change(x, y), change(x, y))
            words = [change(vb, vf), change(tb, tf)]
            tone = ("mixed" if {"reduced", "increased"} <= set(words) else "positive" if "reduced" in words
                    else "negative" if "increased" in words else "mixed")
            verdict = (f"{words[0]} on validation and test" if words[0] == words[1]
                       else f"{words[0]} on validation, {words[1]} on test")
            items.append({
                "tone": tone, "attribute": a,
                "title": f"{label}: Equalized Odds gap {verdict}",
                "text": (f"Validation {vb:.3f} → {vf:.3f} ({arrow(vb, vf)}); "
                         f"Test {tb:.3f} → {tf:.3f} ({arrow(tb, tf)}). "
                         "Baseline → final model, stable groups."),
                "values": {"validation": [vb, vf], "test": [tb, tf]},
            })

        # Trade-off between performance and fairness (test, held out).
        b, f = pairs["test"]
        bm, fm = b["metrics"], f["metrics"]
        if None not in (bm["accuracy"], fm["accuracy"], bm["recall_TPR"], fm["recall_TPR"]):
            same = b["candidate"] == f["candidate"]
            items.append({
                "tone": "mixed", "attribute": None,
                "title": "Performance vs. fairness trade-off",
                "text": (("The final model is the baseline itself (no mitigation selected). " if same else "")
                         + f"On the test set accuracy moved {bm['accuracy']:.1%} → {fm['accuracy']:.1%}, "
                         f"recall {bm['recall_TPR']:.1%} → {fm['recall_TPR']:.1%}, "
                         f"precision {bm['precision']:.1%} → {fm['precision']:.1%}, "
                         f"balanced accuracy {bm['balanced_accuracy']:.3f} → "
                         f"{fm['balanced_accuracy']:.3f}."),
            })
        lv = self.how_age_gap_changed()
        if lv:
            items.append({"tone": "negative" if lv["levelled_down"] else "mixed", "attribute": "age_group",
                          "title": ("The age gap shrank mostly by detecting fewer young patients"
                                    if lv["levelled_down"] else "How the age gap changed"), "text": lv["text"]})
        crit = self.final_model()
        if crit and crit.get("test_meets_criteria") is False:
            items.append({"tone": "warning", "attribute": None,
                          "title": "Not every requirement is met on test",
                          "text": crit.get("test_note") or ""})
        cv = self.stability()
        if cv and cv.get("eo_mean") is not None:
            items.append({"tone": "warning", "attribute": None,
                          "title": "The fairness result is not stable",
                          "text": cv["text"]})

        # Small, unstable groups.
        unstable = [r for r in self.group_table("test") if not r["stable"]]
        small = [r for r in unstable if r["group"] != C.UNKNOWN_RACE]
        if small:
            names = ", ".join(f"{r['group']} ({r['attribute_label']}, n={int(r['n'])}, "
                              f"{int(r['positives'])} positives)" for r in small)
            items.append({
                "tone": "warning", "attribute": None,
                "title": "Small groups: gaps are unreliable",
                "text": (f"Test-set groups with fewer than {C.MIN_POSITIVES_FOR_STABLE} "
                         f"positives or {C.MIN_NEGATIVES_FOR_STABLE} negatives: {names}. "
                         "Their recall has wide confidence intervals, so they are excluded "
                         "from the 'stable groups' gaps used for model selection."),
            })
        if any(r["group"] == C.UNKNOWN_RACE for r in unstable):
            items.append({
                "tone": "neutral", "attribute": "race",
                "title": "Race 'Unknown' is missing data, not a group",
                "text": ("Encounters with race recorded as '?' are kept as 'Unknown' but are "
                         "not treated as a demographic group in the stable-group gaps."),
            })
        return items

    # ---------------------------------------------------------------- dataset
    def dataset(self) -> dict:
        dup = self.json("data_duplicates.json") or {}
        log = self.csv("cleaning_log.csv")
        split = self.csv("split_profile.csv")
        cb = self.csv("eda_class_balance.csv")

        cleaned = int(log["rows_after"].iloc[-1]) if log is not None and len(log) else None
        split_rows = []
        cleaned_patients = None
        if split is not None:
            split = split.rename(columns={split.columns[0]: "row"}).set_index("row")
            for s in [c for c in split.columns]:
                split_rows.append({"split": s.capitalize(),
                                   "encounters": _clean(split.at["encounters", s]),
                                   "share": _clean(split.at["share_of_data", s]),
                                   "patients": _clean(split.at["patients", s]),
                                   "positives": _clean(split.at["positives", s]),
                                   "base_rate": _clean(split.at["base_rate", s])})
            cleaned_patients = int(split.loc["patients"].sum())

        classes, imbalance = [], None
        if cb is not None:
            for r in _records(cb):
                key = str(r[cb.columns[0]])
                if key.startswith("imbalance"):
                    imbalance = r["n"]
                elif key in ("0", "0.0", "1", "1.0"):
                    pos = key.startswith("1")
                    classes.append({"label": ("Readmitted < 30 days" if pos else
                                              "Not readmitted < 30 days"),
                                    "positive": pos, "n": r["n"], "share": r["share"]})

        def rep(name, key):
            df = self.csv(name)
            if df is None:
                return []
            order = C.GROUP_ORDER.get(key)
            recs = _records(df)
            if order:
                recs.sort(key=lambda r: order.index(r[key]) if r[key] in order else 99)
            return [{"group": r[key], "n": r["n"], "share": r["share"], "rate": r["rate"],
                     "ci": [r["ci_low"], r["ci_high"]], "patients": r.get("patients"),
                     "positives": r.get("positives")} for r in recs]

        missing = []
        ms = self.csv("missing_summary.csv")
        if ms is not None:
            for r in _records(ms):
                missing.append({"column": r["column"], "pct_before": r["pct_before"],
                                "missing_before": r["missing_before"],
                                "handling": r["handling"], "status_after": r["status_after"],
                                "unhandled_after": r["unhandled_missing_after"]})
            missing.sort(key=lambda r: -(r["pct_before"] or 0))
        not_done = []
        mb = self.csv("missing_before_cleaning.csv")
        if mb is not None and "test_not_done" in mb.columns:
            total = dup.get("rows")
            for r in _records(mb[mb["test_not_done"] > 0]):
                not_done.append({"column": r["column"], "n": r["test_not_done"],
                                 "pct": (r["test_not_done"] / total * 100) if total else None})

        resampling = []
        rd = self.csv("mitigation_resampling_distribution.csv")
        if rd is not None:
            for approach in rd["approach"].unique():
                sub = rd[rd.approach == approach]
                entry = {"approach": approach, "name": APPROACH_LABELS.get(approach, approach),
                         "candidate": sub["candidate"].iloc[0], "groups": []}
                for (attr, grp), g in sub.groupby(["attribute", "group"], sort=False):
                    c = {int(k): v for k, v in zip(g["class"], zip(g["n_before"], g["n_after"]))}
                    entry["groups"].append({
                        "attribute": attr, "group": grp,
                        "neg_before": _clean(c.get(0, (None, None))[0]),
                        "neg_after": _clean(c.get(0, (None, None))[1]),
                        "pos_before": _clean(c.get(1, (None, None))[0]),
                        "pos_after": _clean(c.get(1, (None, None))[1])})
                resampling.append(entry)

        chi2 = _records(self.csv("eda_chi2_base_rate.csv"))
        excluded = _records(self.csv("excluded_expired_hospice.csv"))

        return {
            "name": C.DATASET_NAME, "source": "UCI Machine Learning Repository (dataset #296)",
            "url": C.UCI_PAGE, "citation": C.DATASET_CITATION,
            "original_records": dup.get("rows"), "original_patients": dup.get("patients"),
            "repeat_patients": dup.get("patients_with_>1_encounter"),
            "cleaned_records": cleaned, "cleaned_patients": cleaned_patients,
            "hospitals": C.DATASET_HOSPITALS,
            "protected": [ATTRIBUTE_LABELS.get(a, a) for a in C.PROTECTED],
            "target": C.TARGET, "positive_label": C.POSITIVE_LABEL,
            "classes": classes, "imbalance_ratio": imbalance,
            "age_decades": rep("eda_representation_age_decades.csv", "age"),
            "age_group": rep("eda_representation_age_group.csv", "age_group"),
            "gender": rep("eda_representation_gender.csv", "gender"),
            "race": rep("eda_representation_race.csv", "race"),
            "missing": missing, "not_done": not_done,
            "splits": split_rows, "resampling": resampling,
            "cleaning_log": _records(log), "chi2": chi2, "excluded": excluded,
            "engineered": _records(self.csv("eda_engineered_features.csv")),
        }

    # ---------------------------------------------------------------- CV
    def cv_summary(self) -> list[dict]:
        df = self.csv("mitigation_cv_summary.csv")
        chosen = {r["candidate"] for r in self.comparison("validation")}
        out = []
        for r in _records(df):
            if r["candidate"] not in chosen:
                continue
            out.append({"name": APPROACH_LABELS.get(r["approach"], r["approach"]),
                        "candidate": r["candidate"],
                        "accuracy_mean": r.get("accuracy_mean"), "accuracy_std": r.get("accuracy_std"),
                        "recall_mean": r.get("recall_TPR_mean"), "recall_std": r.get("recall_TPR_std"),
                        "fpr_mean": r.get("FPR_mean"),
                        "eo_mean": r.get("worst_EO_stable_mean"), "eo_std": r.get("worst_EO_stable_std"),
                        "folds": 5, "folds_with_solution": r.get("folds_with_solution"),
                        "folds_eo_ok": r.get("folds_EO_ok"), "folds_accuracy_ok": r.get("folds_accuracy_ok"),
                        "folds_balanced_ok": r.get("folds_balanced_ok"),
                        "folds_meeting_criteria": r.get("folds_meeting_criteria")})
        return out

    # ---------------------------------------------------------------- learning-rate experiments
    def learning_rates(self) -> dict | None:
        """Learning rates tried in the stage-B random search, one row per algorithm and value, read
        from the stored cross-validation results (tuning_cv_train.csv). The search measured ranking
        quality only; accuracy, recall and fairness exist on validation for the chosen setting."""
        cv = self.csv("../stage_F/tables/tuning_cv_train.csv")
        tuned = self.json("../stage_F/tables/tuned_params.json")
        val = self.csv("baseline_selection_validation.csv")
        lock = self.json("locked_selection.json")
        if cv is None or tuned is None or val is None or lock is None:
            return None
        val = {r["key"]: r for r in _records(val)}
        rows, n = [], 0
        for algo, name in LEARNING_RATE_MODELS.items():
            part = cv[cv["algo"] == algo].copy()
            params = part["params"].map(json.loads)
            # an empty parameter set = the project's default XGBoost settings (improvement.make_estimator)
            part["rate"] = [q.get("learning_rate", DEFAULT_LEARNING_RATE) for q in params]
            part["chosen"] = [q == tuned.get(algo) for q in params]
            n += len(part)
            for rate, g in part.groupby("rate"):
                best = g.loc[g["cv_pr_auc_mean"].idxmax()]
                chosen = bool(g["chosen"].any())
                v = val.get(f"{algo}_tuned_without_fe") if chosen else None
                rows.append({"model": name, "rate": float(rate), "n": len(g), "chosen": chosen,
                             "final": chosen and lock["key"] == f"{algo}_tuned_without_fe",
                             "pr_auc": float(best["cv_pr_auc_mean"]), "pr_auc_std": float(best["cv_pr_auc_std"]),
                             "pr_auc_low": float(g["cv_pr_auc_mean"].min()), "roc_auc": float(best["cv_roc_auc_mean"]),
                             "validation": v and {k: v[k] for k in ("accuracy", "recall_TPR", "balanced_accuracy",
                                                                    "worst_EO_stable")}})
        return {"rows": rows, "n": n}

    # ---------------------------------------------------------------- parameter experiments
    def parameter_experiments(self) -> dict | None:
        """Every configuration tested for each of the six methods, on VALIDATION, read from the
        result files. Only results of the locked CatBoost model are used: the stage-C candidates
        and, for the age thresholds, the exact threshold search of the same model."""
        tab, lock = self.csv("mitigation_validation_overall.csv"), self.json("locked_selection.json")
        chosen = self.json("selected_mitigation.json")
        if tab is None or lock is None or chosen is None or chosen.get("base_model") != lock.get("key"):
            return None
        fair = (self.json("threshold_optimizer_rules.json") or {})
        fair = fair.get("rules", {}) if fair.get("base_model") == lock["key"] else {}
        test = {r["approach"]: r["confusion"] for r in self.comparison("test")}

        def row(r, params, threshold=None):
            m = {k: r.get(k) for k in ("accuracy", "recall_TPR", "precision", "f1", "balanced_accuracy",
                                       "worst_EO_stable")}
            missed = [q["label"].split(" (")[0] for q in self.requirements(m) if not q["met"]]
            return {"candidate": r.get("candidate"), "params": params, "metrics": m, "missed": missed,
                    "threshold_text": threshold or _fmt_thresholds(r.get("threshold")),
                    "selected": bool(r.get("selected_in_approach")), "final": bool(r.get("final_model")),
                    "confusion": {k: r.get(k) for k in ("TP", "FP", "FN", "TN")}}

        recs = _records(tab)
        base = next((r for r in recs if r["approach"] == "baseline"), None)
        methods = []
        for approach, spec in EXPERIMENTS.items():
            rows = []
            for r in (x for x in recs if x["approach"] == approach):
                rows.append(row(r, spec["values"].get(r["candidate"], [r["candidate"]]),
                                _fmt_randomised(fair.get(r["candidate"]))))
            if approach == "group_threshold":
                rows += [row(r, p) for r, p in self._threshold_search(lock["key"], {r["threshold"] for r in recs})]
                rows.sort(key=lambda r: -r["metrics"]["accuracy"])
            if not rows:
                continue
            method = next(x["method"] for x in recs if x["approach"] == approach)
            methods.append({"approach": approach, "name": APPROACH_LABELS[approach], "method": method,
                            "category": METHOD_CATEGORY.get(method, method), "columns": spec["columns"],
                            "note": spec["note"], "rows": rows,
                            "confusion": {"validation": next((r["confusion"] for r in rows if r["selected"]), None),
                                          "test": test.get(approach)}})
        return {"methods": methods, "n": sum(len(m["rows"]) for m in methods),
                "baseline": row(base, []) if base else None}

    def _threshold_search(self, key: str, known: set) -> list:
        """The other limits tried for the age thresholds of the locked model (scripts 10 and 12)."""
        out = []
        df = self.csv("../max_accuracy/tables/exact_maximum.csv")
        if df is not None:
            df = df[(df["model"] == key) & (df["method"] == "group_threshold") & df["feasible"].astype(bool)]
            out += [(r, ["Highest accuracy", f"≥ {r['balanced_floor']:.3f}", f"≤ {r['EO_cap']:.2f}"]) for r in _records(df)]
        # the earlier proposal of scripts/10_accuracy_sweep.py: highest recall at a fixed accuracy target
        df = self.csv("../acc_sweep/tables/finalists.csv")
        if df is not None:
            out += [(r, ["Highest recall with accuracy ≥ 85.5%", f"≥ {C.MIN_BALANCED_ACCURACY:.3f}", f"≤ {r['EO_cap']:.2f}"])
                    for r in _records(df[df["option"] == key])]
        return [({**r, "worst_EO_stable": r["worst_EO"], "candidate": "threshold_search"}, p)
                for r, p in out if r["threshold"] not in known]

    def excluded_approaches(self) -> dict:
        s = self.json("selected_mitigation.json") or {}
        return {APPROACH_LABELS.get(k, k): v
                for k, v in (s.get("approaches_without_eligible_candidate") or {}).items()}

    def models_trained(self) -> list[dict]:
        """Stage-B candidates grouped by family (algorithm names only)."""
        df = self.csv("baseline_selection_validation.csv")
        if df is None or "family" not in df.columns:
            return []
        out = []
        for fam in ("classical baseline", "tuned", "feature selection", "ensemble", "reference"):
            sub = df[df["family"] == fam]
            if len(sub):
                names = list(dict.fromkeys(str(m).split(" (")[0].split(":")[0] for m in sub["model"]))
                out.append({"family": FAMILY_LABELS.get(fam, fam), "n": len(sub), "models": names})
        return out

    # ---------------------------------------------------------------- page bundles
    def dashboard(self) -> dict:
        ds = self.dataset()
        fm = self.final_model()
        n_mitigation = len([r for r in self.comparison("validation")
                            if r["approach"] != "baseline"]) or None
        bv, fv = self._pair("validation")
        bt, ft = self._pair("test")
        perf = []
        for k, label in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Acc."),
                         ("recall_TPR", "Recall"), ("precision", "Precision"), ("f1", "F1")]:
            perf.append({"key": k, "label": label,
                         "validation": [bv and bv["metrics"][k], fv and fv["metrics"][k]],
                         "test": [bt and bt["metrics"][k], ft and ft["metrics"][k]]})
        eo = {s: [{"attribute": a, "label": lab,
                   "baseline": p[0]["eo"][a] if p[0] else None,
                   "final": p[1]["eo"][a] if p[1] else None}
                  for a, lab in ATTRIBUTE_LABELS.items()]
              for s, p in (("validation", (bv, fv)), ("test", (bt, ft)))}
        return {"dataset": ds, "final": fm, "n_mitigation": n_mitigation,
                "base": self.json("selected_baseline.json"),
                "kpis": self.fairness_kpis(), "performance": perf, "eo": eo,
                "criteria": self.criteria(),
                "baseline_name": bv["name"] if bv else None,
                "final_name": fv["name"] if fv else None}

    # ---------------------------------------------------------- majority vs minority
    def group_roles(self) -> dict:
        """Majority / minority labels from the ACTUAL record counts of the cleaned
        dataset (eda_representation_<attr>.csv), not from population assumptions.

        * majority = the group with the most records;
        * age: the smallest group is the minority, the others are intermediate;
        * race: every other real group is an under-represented minority (they
          are also combined); 'Unknown' is missing data, never a group;
        * gender: larger / smaller group, flagged as relatively balanced when the
          shares differ by less than 10 percentage points.
        """
        out = {}
        for a in ATTRIBUTE_LABELS:
            rep = self.csv(f"eda_representation_{a}.csv")
            if rep is None:
                continue
            rep = rep.rename(columns={a: "group"})
            rep["group"] = rep["group"].astype(str)
            real = rep[rep["group"] != C.UNKNOWN_RACE].sort_values("n", ascending=False)
            maj = real.iloc[0]["group"]
            roles, balanced = {}, False
            if a == "gender":
                diff = float(real["share"].max() - real["share"].min())
                balanced = diff < 0.10
            for i, r in enumerate(real.itertuples()):
                if r.group == maj:
                    roles[r.group] = "majority"
                elif a == "age_group" and i < len(real) - 1:
                    roles[r.group] = "intermediate"
                else:
                    roles[r.group] = "minority"
            if C.UNKNOWN_RACE in set(rep["group"]):
                roles[C.UNKNOWN_RACE] = "missing"
            out[a] = {
                "majority": maj,
                "minorities": [g for g, ro in roles.items() if ro == "minority"],
                "roles": roles, "balanced": balanced,
                "representation": {r["group"]: {"n": _clean(r["n"]), "share": _clean(r["share"])}
                                   for r in _records(rep)},
            }
        return out

    @staticmethod
    def _rates(tp, fp, fn, tn) -> dict:
        """Metrics from summed confusion counts (used for the combined minority row)."""
        pos, neg, n = tp + fn, tn + fp, tp + fp + fn + tn

        def div(x, y):
            return x / y if y else None
        rec, tnr = div(tp, pos), div(tn, neg)
        return {"n": n, "positives": pos, "negatives": neg, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "accuracy": div(tp + tn, n),
                "balanced_accuracy": None if rec is None or tnr is None else (rec + tnr) / 2,
                "recall_TPR": rec, "precision": div(tp, tp + fp), "FPR": div(fp, neg),
                "FNR": div(fn, pos), "f1": div(2 * tp, 2 * tp + fp + fn)}

    def _group_rows(self, sel: pd.DataFrame, roles: dict) -> dict:
        """{attribute: [row per group]} from one model's per-group table, ordered
        majority, intermediate, minorities, missing; plus the combined minority row."""
        from .metrics import is_stable
        keys = ["n", "positives", "negatives", "TP", "FP", "FN", "TN", "accuracy",
                "balanced_accuracy", "recall_TPR", "precision", "FPR", "FNR", "f1"]
        per_attr = {}
        for a, info in roles.items():
            t = sel[sel["attribute"] == a]
            split_n = float(t["n"].sum()) or None
            rows = []
            order = ([info["majority"]]
                     + [g for g in C.GROUP_ORDER[a] if info["roles"].get(g) == "intermediate"]
                     + [g for g in C.GROUP_ORDER[a] if info["roles"].get(g) == "minority"]
                     + [g for g in C.GROUP_ORDER[a] if info["roles"].get(g) == "missing"])
            for g in order:
                row = t[t["group"].astype(str) == g]
                if not len(row):
                    continue
                rec = _records(row)[0]
                rows.append({"group": g, "role": info["roles"][g],
                             "stable": bool(rec.get("stable")),
                             "share_in_split": (rec["n"] / split_n) if split_n else None,
                             **{k: rec.get(k) for k in keys}})
            mins = [x for x in rows if x["role"] == "minority"]
            if a == "race" and len(mins) > 1:
                s = {k: sum(x[k] for x in mins) for k in ("TP", "FP", "FN", "TN")}
                comb = self._rates(s["TP"], s["FP"], s["FN"], s["TN"])
                rows.insert(1, {"group": "Under-represented groups (combined)",
                                "role": "minority_combined",
                                "stable": is_stable(comb["positives"], comb["negatives"]),
                                "share_in_split": comb["n"] / split_n if split_n else None,
                                **comb})
            per_attr[a] = rows
        return per_attr

    def group_comparison(self) -> dict:
        """Per-group metrics of the baseline (before) and every mitigation
        approach (after), per split, read from mitigation_<split>_by_group.csv.
        The combined under-represented race row is computed from the summed
        confusion counts of those groups (no re-prediction)."""
        roles = self.group_roles()
        data: dict = {}
        models_ = []
        for split in SPLITS:
            df = self.csv(f"mitigation_{split}_by_group.csv")
            comp = self.comparison(split)
            if df is None or not comp:
                continue
            data[split] = {}
            if not models_:
                models_ = [{"approach": r["approach"], "name": r["name"], "final": r["final_model"],
                            "category": r["category"]} for r in comp]
            for r in comp:
                sel = df[(df["approach"] == r["approach"]) & (df["candidate"] == r["candidate"])]
                data[split][r["approach"]] = self._group_rows(sel, roles)
        notes = {
            "age_group": "Majority = 60+ (most records), minority = <30 (fewest); 30–59 is shown "
                         "as the intermediate group.",
            "race": "Majority = Caucasian (most records). Every other recorded race is "
                    "under-represented; they are shown one by one and combined. 'Unknown' race "
                    "is missing data, not a group: shown for transparency, never compared.",
            "gender": "Female has more records than Male, but the split is relatively balanced "
                      "(less than 10 percentage points apart), so 'majority/minority' is weak here.",
        }
        return {"roles": roles, "models": models_, "data": data, "notes": notes,
                "metrics": [
                    {"key": "accuracy", "label": "Accuracy", "better": "higher"},
                    {"key": "balanced_accuracy", "label": "Balanced Accuracy", "better": "higher"},
                    {"key": "recall_TPR", "label": "Recall", "better": "higher"},
                    {"key": "precision", "label": "Precision", "better": "higher"},
                    {"key": "FPR", "label": "FPR", "better": "lower"},
                    {"key": "FNR", "label": "FNR", "better": "lower"},
                    {"key": "f1", "label": "F1-score", "better": "higher"}]}

    def fairness_page(self) -> dict:
        return {
            "group_comparison": self.group_comparison(),
            "kpis": self.fairness_kpis(),
            "metrics": FAIRNESS_METRICS,
            "attributes": ATTRIBUTE_LABELS,
            "summary": {s: self.fairness_summary(s) for s in SPLITS},
            "groups": {s: self.group_table(s) for s in SPLITS},
            "insights": self.insights(),
            "final": self.final_model(),
            "criteria": self.criteria(),
        }

    # ------------------------------------------------- model search (stage B)
    def model_search(self) -> dict | None:
        """Every base-model candidate of stage B on VALIDATION: with its single accuracy-first
        threshold and, for the selection pool, with the best age-group thresholds."""
        sel = self.json("selected_baseline.json")
        tab = self.csv("baseline_selection_validation.csv")
        if sel is None or tab is None or "age_accuracy" not in tab:
            return None
        rows = []
        for r in _records(tab):
            age = None if r["age_accuracy"] is None else {
                "accuracy": r["age_accuracy"], "balanced_accuracy": r["age_balanced_accuracy"],
                "recall": r["age_recall"], "worst_EO": r["age_worst_EO"]}
            rows.append({
                "key": r["key"], "model": r["model"], "family": r["family"], "protected": r["protected"],
                "in_pool": r["protected"] == "without" and r["family"] != "reference",
                "selected": r["key"] == sel.get("key"), "age": age,
                "rule": {"threshold": r["threshold"], "accuracy": r["accuracy"],
                         "balanced_accuracy": r["balanced_accuracy"], "recall": r["recall_TPR"],
                         "precision": r["precision"], "f1": r["f1"], "worst_EO": r["worst_EO_stable"]}})
        base_rates = {}
        sp = self.csv("split_profile.csv")
        if sp is not None:
            sp = sp.rename(columns={sp.columns[0]: "row"}).set_index("row")
            base_rates = {s: _clean(float(sp.at["base_rate", s])) for s in SPLITS if s in sp.columns}
        return {"selected": sel, "rows": rows,
                "n_candidates": sum(x["family"] != "reference" for x in rows),
                "n_pool": sum(x["in_pool"] for x in rows),
                "dummy": {s: {"accuracy": 1 - b, "recall": 0.0} for s, b in base_rates.items()}}

    def models_overview(self, ms: dict | None, final: dict | None) -> dict:
        """Summary of the Model Comparison page, read from the stage B / C output files as
        they are (nothing is re-trained or re-selected)."""
        out = {"algorithms": [], "stage_b": None, "dummy": {}}
        if ms:
            for label, prefix in ALGORITHMS:
                every = [r for r in ms["rows"] if r["key"].startswith(prefix)]
                cand = [r for r in every if r["in_pool"]]
                if not cand:
                    continue
                best = next((r for r in cand if r["selected"]), None) or \
                    max(cand, key=lambda r: ((r["age"] or {}).get("accuracy") or 0, r["rule"]["accuracy"]))
                out["algorithms"].append({"algorithm": label, "model": best["model"], "n_variants": len(every),
                                          "selected": best["selected"], "age": best["age"], **best["rule"]})
            sel = ms["selected"]
            out["stage_b"] = {"n_candidates": ms["n_candidates"], "n_pool": ms["n_pool"],
                              "selected": sel.get("with_age_thresholds"), "runner_up": sel.get("runner_up"),
                              "one_threshold": sel.get("most_accurate_with_one_threshold"),
                              "selected_one_threshold": sel.get("validation_accuracy")}
        # Dummy (majority class): validation from stage B; on test it is the
        # same constant prediction, so its metrics follow from the base rate.
        dv = (final or {}).get("dummy")
        if dv:
            out["dummy"]["validation"] = {**dv, "FNR": 1 - (dv.get("recall_TPR") or 0)}
        if ms and "test" in ms["dummy"]:
            out["dummy"]["test"] = {"accuracy": ms["dummy"]["test"]["accuracy"], "balanced_accuracy": 0.5,
                                    "recall_TPR": 0.0, "precision": None, "f1": 0.0, "FPR": 0.0, "FNR": 1.0}
        return out

    def models_page(self) -> dict:
        ms = self.model_search()
        final = self.final_model()
        return {
            "overview": self.models_overview(ms, final),
            "baseline": {s: next((r for r in self.comparison(s) if r["approach"] == "baseline"), None)
                         for s in SPLITS},
            "kpis": self.fairness_kpis(),
            "search": ms,
            "comparison": {s: self.comparison(s) for s in SPLITS},
            "metrics": [{"key": k, "label": l} for k, l in PERFORMANCE_METRICS],
            "experiments": self.parameter_experiments(), "learning_rates": self.learning_rates(),
            "final": final, "stability": self.stability(),
            "age_gap": self.how_age_gap_changed(), "single_threshold_feasible": self.single_threshold_feasible(),
            "criteria": self.criteria(),
        }
