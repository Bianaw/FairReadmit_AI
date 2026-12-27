"""Stage D: prediction service around the final model chosen in stage C.

This module holds all the logic of the application and does not depend on the
web framework, so it can be tested directly and reused by any interface.

It does NOT train, re-select or re-threshold anything. It loads
`outputs/models/final_model.joblib` and `outputs/tables/selected_final_model.json`
exactly as stage C saved them and applies the same decision rule:

    record   = form inputs + engineered features (data.engineered_from_inputs)
    score    = models.predict_proba(pipeline, record)          (model inputs only)
    decision = score >= threshold                              one global threshold, or
               score >= group_thresholds[age_group]            (mitigation.apply_group_thresholds)
                                                               for a group-threshold model

race and gender are not model inputs and are not asked for. age (10-year band)
is not a model input either; it is asked only when the final model uses
age-group thresholds.

Explanation: per-feature contributions (TreeSHAP) to the model's log-odds score,
from the library of the fitted model: CatBoost `ShapValues`, LightGBM
`pred_contrib`, XGBoost `pred_contribs` (summed back from one-hot columns to the
input fields). For a log-odds ensemble the members' contributions are combined
with the ensemble weights, which is exact because log-odds add up. They describe
how this model scored this record. They are not causal effects and not clinical
reasons.
"""
from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import pandas as pd

from . import config as C, models
from .data import engineered_from_inputs
from .mitigation import apply_group_thresholds

FINAL_MODEL = "final_model"
SELECTION_FILE = C.TABLE_DIR / "selected_final_model.json"
AGE_BANDS = list(C.AGE_GROUPS)

# Labels for the administrative codes, from IDs_mapping.csv shipped with the
# UCI dataset (only codes that can reach the model after cleaning).
CODE_LABELS = {
    "admission_type_id": {
        "1": "Emergency", "2": "Urgent", "3": "Elective", "4": "Newborn",
        "7": "Trauma Center", "Unknown": "Unknown / not available"},
    "discharge_disposition_id": {
        "1": "Discharged to home",
        "2": "Transferred to another short-term hospital",
        "3": "Transferred to SNF (skilled nursing facility)",
        "4": "Transferred to ICF (intermediate care facility)",
        "5": "Transferred to another type of inpatient care institution",
        "6": "Discharged to home with home health service",
        "7": "Left against medical advice",
        "8": "Discharged to home under care of home IV provider",
        "9": "Admitted as an inpatient to this hospital",
        "10": "Neonate discharged to another hospital",
        "12": "Still patient / expected to return for outpatient services",
        "15": "Transferred within this institution to a swing bed",
        "16": "Transferred to another institution for outpatient services",
        "17": "Transferred to this institution for outpatient services",
        "22": "Transferred to a rehab facility",
        "23": "Transferred to a long-term care hospital",
        "24": "Transferred to a Medicaid-only nursing facility",
        "27": "Transferred to a federal health care facility",
        "28": "Transferred to a psychiatric hospital / unit",
        "Unknown": "Unknown / not available"},
    "admission_source_id": {
        "1": "Physician referral", "2": "Clinic referral", "3": "HMO referral",
        "4": "Transfer from a hospital", "5": "Transfer from a SNF",
        "6": "Transfer from another health care facility", "7": "Emergency room",
        "8": "Court / law enforcement", "10": "Transfer from critical access hospital",
        "11": "Normal delivery", "13": "Sick baby", "14": "Extramural birth",
        "22": "Transfer from hospital inpatient (same facility)",
        "25": "Transfer from ambulatory surgery center",
        "Unknown": "Unknown / not available"},
}

# Allowed ranges for the numeric inputs (the ranges of the UCI dataset).
NUMERIC_RANGES = {
    "time_in_hospital": (1, 14), "num_lab_procedures": (1, 132), "num_procedures": (0, 6),
    "num_medications": (1, 81), "number_outpatient": (0, 42), "number_emergency": (0, 76),
    "number_inpatient": (0, 21), "number_diagnoses": (1, 16),
    "prior_encounters_in_data": (0, 40),
}
# Engineered inputs computed from the other inputs (never typed in by the user).
DERIVED = [f for f in C.ENGINEERED if f != "prior_encounters_in_data"]

# Starting values of the form. Numeric: training-set means stored in the fitted
# scaler (rounded). Categorical: a common, neutral value. Only a convenience.
CATEGORICAL_DEFAULTS = {
    "admission_type_id": "1", "discharge_disposition_id": "1", "admission_source_id": "7",
    "medical_specialty": "Missing", "diag_1_group": "Circulatory",
    "diag_2_group": "Circulatory", "diag_3_group": "Circulatory",
    "max_glu_serum": "None", "A1Cresult": "None", "change": "No", "diabetesMed": "Yes",
    "insulin": "Steady",
}


class InputError(ValueError):
    """The record is missing a field or holds a value the model was not built for.
    `errors` maps field name -> message."""

    def __init__(self, errors: dict):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


class Predictor:
    """Loads the stage-C final model once and serves predictions."""

    def __init__(self):
        saved = models.load(FINAL_MODEL)
        self.pipeline = saved["pipeline"]
        self.features = list(saved["features"])
        info = saved["thresholds"]
        self.group_attribute = info["group_attribute"]
        self.selection = json.loads(SELECTION_FILE.read_text())
        # Consistency guard: model file and selection file come from the same stage-C run.
        assert self.features == self.selection["input_features"]
        if isinstance(info["threshold"], dict):          # one threshold per age group
            self.thresholds = {str(g): float(t) for g, t in info["threshold"].items()}
            assert self.thresholds == {g: float(t) for g, t in
                                       self.selection["group_thresholds"].items()}
            assert self.group_attribute == "age_group"
            self.global_threshold = None
        else:                                            # one threshold for every patient
            self.global_threshold = float(info["threshold"])
            assert self.global_threshold == float(self.selection["threshold"])
            assert self.group_attribute is None
            self.thresholds = {g: self.global_threshold for g in C.GROUP_ORDER["age_group"]}
        assert not set(C.PROTECTED_FEATURES) & set(self.features)
        self.schema = saved.get("input_schema")

    # ------------------------------------------------------------- form schema
    @cached_property
    def categorical(self) -> list[str]:
        return [f for f in self.features if f in C.CATEGORICAL]

    @cached_property
    def numeric(self) -> list[str]:
        """Numeric inputs the user types in (derived engineered features excluded)."""
        return [f for f in self.features if f not in C.CATEGORICAL and f not in DERIVED]

    @cached_property
    def derived(self) -> list[str]:
        return [f for f in self.features if f in DERIVED]

    @cached_property
    def options(self) -> dict[str, list[str]]:
        """Allowed values of every categorical input = the categories seen in the
        training split (stored with the model by stage C)."""
        if self.schema:
            return {f: list(self.schema["categories"][f]) for f in self.categorical}
        enc = self.pipeline.named_steps["prep"].named_transformers_["cat"]   # version-1 files
        return {f: [str(v) for v in cats] for f, cats in zip(enc.feature_names_in_, enc.categories_)}

    @cached_property
    def defaults(self) -> dict:
        if self.schema:
            means = self.schema["numeric_means"]
        else:
            scaler = self.pipeline.named_steps["prep"].named_transformers_["num"]
            means = dict(zip(scaler.feature_names_in_, scaler.mean_))
        d = {f: int(round(means[f])) for f in self.numeric}
        for f in self.categorical:
            d[f] = CATEGORICAL_DEFAULTS.get(f, "No" if "No" in self.options[f]
                                            else self.options[f][0])
        d["age"] = "[60-70)"
        return d

    @property
    def uses_age(self) -> bool:
        """Age is asked only when the decision rule depends on the age group."""
        return self.global_threshold is None

    def label(self, field: str, value: str) -> str:
        return CODE_LABELS.get(field, {}).get(value, value)

    # ------------------------------------------------------------- validation
    def validate(self, record: dict) -> dict:
        """Return a clean record (str categories, int numbers, age) or raise InputError."""
        errors, out = {}, {}
        age = record.get("age")
        if age in C.AGE_GROUPS:
            out["age"] = age
        elif self.uses_age or age not in (None, ""):
            errors["age"] = f"must be one of {AGE_BANDS}"
        for f in self.numeric:
            v = record.get(f)
            try:
                num = float(v)
                if not num.is_integer():
                    raise ValueError
                num = int(num)
            except (TypeError, ValueError):
                errors[f] = "a whole number is required"
                continue
            lo, hi = NUMERIC_RANGES[f]
            if not lo <= num <= hi:
                errors[f] = f"must be between {lo} and {hi}"
            else:
                out[f] = num
        for f in self.categorical:
            v = record.get(f)
            v = None if v is None else str(v)
            if v not in self.options[f]:
                errors[f] = "value not in the list the model was trained on"
            else:
                out[f] = v
        if errors:
            raise InputError(errors)
        return out

    # ------------------------------------------------------------- prediction
    def _frame(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        for f in self.categorical:
            df[f] = df[f].astype(str)
        if self.derived:
            eng = engineered_from_inputs(df)
            for f in self.derived:
                df[f] = eng[f]
        return df

    def predict(self, record: dict, top_k: int = 6) -> dict:
        rec = self.validate(record)
        df = self._frame([rec])
        score = float(models.predict_proba(self.pipeline, df)[0])
        group = C.AGE_GROUPS[rec["age"]] if "age" in rec else None
        if self.uses_age:
            decision = int(apply_group_thresholds([score], [group], self.thresholds)[0])
            threshold = self.thresholds[group]
        else:
            decision, threshold = int(score >= self.global_threshold), self.global_threshold
        contrib, base = self.explain(df)
        values = {f: (df[f].iloc[0].item() if hasattr(df[f].iloc[0], "item") else df[f].iloc[0])
                  for f in self.features}
        factors = sorted(({"feature": f, "value": values[f],
                           "derived": f in self.derived,
                           "value_label": self.label(f, str(values[f])),
                           "contribution": float(c)} for f, c in contrib.items()),
                         key=lambda r: abs(r["contribution"]), reverse=True)
        return {
            "probability": score,
            "age_band": rec.get("age"),
            "age_group": group,
            "threshold": threshold,
            "threshold_rule": "age_group" if self.uses_age else "global",
            "flagged_high_risk": bool(decision),
            "explanation": {
                "method": self.explanation_method,
                "base_value_log_odds": base,
                "top_factors": factors[:top_k],
                "all_factors": factors,
            },
        }

    # ------------------------------------------------------------- explanation
    @property
    def explanation_method(self) -> str:
        kind = _kind(self.pipeline)
        names = {"xgboost": "XGBoost TreeSHAP (pred_contribs), summed per input field",
                 "catboost": "CatBoost TreeSHAP (ShapValues)",
                 "lightgbm": "LightGBM TreeSHAP (pred_contrib)",
                 "ensemble": "TreeSHAP of every ensemble member, combined with the ensemble weights"}
        return names.get(kind, kind) + " - contributions to the log-odds score"

    def explain(self, df: pd.DataFrame) -> tuple[dict, float]:
        """TreeSHAP contributions (log-odds) per input field for ONE row, plus the
        base value. Contributions + base = the model's log-odds for this row."""
        return _contributions(self.pipeline, df[self.features])

    # ------------------------------------------------------------- model card
    def model_card(self) -> dict:
        """What the user should know about the model, read from the stage-C files
        (nothing here is recomputed)."""
        s = self.selection
        keys = ["accuracy", "balanced_accuracy", "recall_TPR", "precision", "f1", "FPR", "roc_auc",
                "pr_auc", "worst_EO_stable", "TP", "FP", "FN", "TN", "EO_age_group", "EO_gender", "EO_race"]
        return {
            "approach": s["approach"],
            "model_type": s["model_type"],
            "protected_attributes_as_model_inputs": s["protected_attributes_as_model_inputs"],
            "decision_inputs_besides_features": s["decision_inputs_besides_features"],
            "group_thresholds": ({g: self.thresholds[g] for g in C.GROUP_ORDER["age_group"]}
                                 if self.uses_age else None),
            "threshold": self.global_threshold,
            "uses_age": self.uses_age,
            "selection_rule": s["selection_rule"],
            "data_used_for_selection": s["data_used_for_selection"],
            "validation": {k: s["validation"][k] for k in keys},
            "test": {k: s["test"][k] for k in keys},
            "test_meets_criteria": s["test_meets_criteria"],
            "test_note": s["test_note"],
            "criteria": s["criteria"],
            "criteria_note": (f"Requirements: accuracy >= {C.MIN_ACCURACY:.0%}, worst-case Equalized Odds gap <= "
                              f"{C.MAX_EO_GAP:.2f}, balanced accuracy >= {C.MIN_BALANCED_ACCURACY:.2f}. Recall, "
                              "precision and F1 are reported without a minimum. Experimental criteria "
                              "of this course project, not a medical standard."),
        }


# ----------------------------------------------------------------- TreeSHAP helpers
def _kind(model) -> str:
    if hasattr(model, "members"):
        return "ensemble"
    return {"XGBClassifier": "xgboost", "CatBoostClassifier": "catboost",
            "LGBMClassifier": "lightgbm"}.get(type(model.named_steps["clf"]).__name__,
                                               type(model.named_steps["clf"]).__name__)


def _onehot_owner(prep) -> np.ndarray:
    """For every column produced by a one-hot ColumnTransformer: its input field."""
    owner = []
    for name, trans, cols in prep.transformers_:
        if name == "cat":
            infreq = trans.infrequent_categories_
            for f, cats, inf in zip(cols, trans.categories_, infreq):
                n = len(cats) - (0 if inf is None else len(inf) - 1)
                owner += [f] * n
        elif name == "num":
            owner += list(cols)
    owner = np.array(owner)
    assert len(owner) == len(prep.get_feature_names_out())
    return owner


def _contributions(model, X: pd.DataFrame) -> tuple[dict, float]:
    """Per-feature TreeSHAP contributions (log-odds) and base value for one row."""
    kind = _kind(model)
    feats = list(X.columns)
    if kind == "ensemble":
        if model.mode != "logit":
            raise ValueError("exact contributions need a log-odds ensemble")
        total, base = dict.fromkeys(feats, 0.0), model.intercept
        for k, member in model.members.items():
            c, b = _contributions(member, X[member.features_])
            w = model.weights[k]
            base += w * b
            for f, v in c.items():
                total[f] += w * v
        return total, float(base)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = X if isinstance(prep, str) else prep.transform(X)      # CatBoost: "passthrough" (raw strings)
    if kind == "xgboost":
        import xgboost as xgb
        phi = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
        owner = _onehot_owner(prep)
        return {f: float(phi[:-1][owner == f].sum()) for f in feats}, float(phi[-1])
    if kind == "catboost":
        from catboost import Pool
        pool = Pool(Xt, cat_features=clf.get_cat_feature_indices())
        phi = clf.get_feature_importance(pool, type="ShapValues")[0]
    elif kind == "lightgbm":
        phi = np.asarray(clf.predict(Xt, pred_contrib=True))[0]
    else:
        raise ValueError(f"no TreeSHAP explanation for {kind}")
    names = list(getattr(Xt, "columns", feats))
    return {f: float(phi[names.index(f)]) for f in feats}, float(phi[-1])
