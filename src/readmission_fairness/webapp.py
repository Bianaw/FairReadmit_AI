"""Stage D/E: Flask web application around `service.Predictor`.

Pages (Jinja2, one shared layout in templates/base.html)
  GET  /                  Dashboard: research overview (outputs/tables)
  GET  /predict           Patient Prediction: multi-step form  (?sample=A|B|C pre-fills it)
  POST /predict           prediction -> results page (400 + form with errors if invalid)
  POST /predict/edit      back to the form with the submitted values
  POST /                  same as POST /predict (endpoint kept from stage D)
  GET  /fairness          Fairness Analysis
  GET  /models            Model Comparison
  GET  /dataset           Dataset Analysis
  GET  /about             About the Project

API (unchanged from stage D)
  POST /api/predict       JSON in -> JSON out
  GET  /api/model-info    model card + form schema as JSON
  GET  /health            liveness check

The prediction logic lives in `service.py` and the research numbers are read by
`results.py`; this file only translates HTTP <-> Python and holds display labels.
"""
from __future__ import annotations

import math
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

from . import config as C
from .results import APPROACH_LABELS, ResearchResults
from .samples import SAMPLE_PATIENTS
from .service import AGE_BANDS, NUMERIC_RANGES, InputError, Predictor

# ------------------------------------------------------------------ display labels
FIELD_LABELS = {
    "age": "Age Group",
    "time_in_hospital": "Hospital Stay Duration",
    "admission_type_id": "Admission Type",
    "admission_source_id": "Admission Source",
    "discharge_disposition_id": "Discharge Destination",
    "medical_specialty": "Medical Specialty",
    "number_inpatient": "Previous Inpatient Visits",
    "number_emergency": "Previous Emergency Visits",
    "number_outpatient": "Previous Outpatient Visits",
    "prior_encounters_in_data": "Earlier Stays in the Records",
    "total_prior_visits": "All Prior-Year Visits (computed)",
    "n_meds_active": "Diabetes Medications Prescribed (computed)",
    "n_meds_changed": "Medications with Dose Change (computed)",
    "labs_per_day": "Lab Procedures per Day (computed)",
    "meds_per_day": "Medications per Day (computed)",
    "num_lab_procedures": "Number of Laboratory Procedures",
    "num_procedures": "Number of Procedures",
    "num_medications": "Number of Medications",
    "number_diagnoses": "Number of Diagnoses",
    "diag_1_group": "Primary Diagnosis",
    "diag_2_group": "Secondary Diagnosis",
    "diag_3_group": "Additional Diagnosis",
    "max_glu_serum": "Glucose Serum Test",
    "A1Cresult": "HbA1c Result",
    "change": "Change in Diabetes Medication",
    "diabetesMed": "Diabetes Medication Prescribed",
}
FIELD_HELP = {
    "age": "10-year band. Not a model input: it only selects the age-group decision threshold.",
    "time_in_hospital": "Days between admission and discharge.",
    "admission_type_id": "Administrative admission type code.",
    "admission_source_id": "Where the patient was referred from.",
    "discharge_disposition_id": "Where the patient went after discharge.",
    "medical_specialty": "Specialty of the admitting physician.",
    "number_inpatient": "Inpatient admissions in the year before this encounter.",
    "number_emergency": "Emergency visits in the year before this encounter.",
    "number_outpatient": "Outpatient visits in the year before this encounter.",
    "prior_encounters_in_data": "All earlier stays of this patient in the same records, in any year, not counting this one (0 = first stay). Unlike Previous Inpatient Visits, it is not limited to the last year.",
    "num_lab_procedures": "Lab tests performed during this encounter.",
    "num_procedures": "Procedures other than lab tests during this encounter.",
    "num_medications": "Distinct generic medications administered during the encounter.",
    "number_diagnoses": "Diagnoses entered into the system.",
    "diag_1_group": "ICD-9 disease family of the primary diagnosis.",
    "diag_2_group": "ICD-9 disease family of the secondary diagnosis.",
    "diag_3_group": "ICD-9 disease family of an additional diagnosis.",
    "max_glu_serum": "Maximum glucose serum test result, if performed.",
    "A1Cresult": "HbA1c test result, if performed.",
    "change": "Was any diabetes medication changed (dose or drug) during the encounter?",
    "diabetesMed": "Was any diabetes medication prescribed?",
}
NUMERIC_UNITS = {"time_in_hospital": "days"}
VALUE_LABELS = {
    "change": {"Ch": "Changed", "No": "No change"},
    "diabetesMed": {"Yes": "Yes", "No": "No"},
    "max_glu_serum": {"None": "Not measured", "Norm": "Normal",
                      ">200": "> 200 mg/dL", ">300": "> 300 mg/dL"},
    "A1Cresult": {"None": "Not measured", "Norm": "Normal", ">7": "> 7%", ">8": "> 8%"},
    "medical_specialty": {"Missing": "Not recorded"},
    "diag_1_group": {"Missing": "Not recorded"},
    "diag_2_group": {"Missing": "Not recorded"},
    "diag_3_group": {"Missing": "Not recorded"},
}
MED_VALUE_LABELS = {"No": "Not prescribed", "Steady": "Steady dose",
                    "Up": "Dose increased", "Down": "Dose decreased"}
MED_VALUE_ORDER = ["No", "Steady", "Up", "Down"]

# Pharmacological classes, only to group the 21 medication inputs in the form.
MEDICATION_CLASSES = [
    ("Insulin", ["insulin"]),
    ("Biguanides", ["metformin"]),
    ("Sulfonylureas", ["glipizide", "glyburide", "glimepiride", "chlorpropamide",
                       "tolbutamide", "tolazamide", "acetohexamide"]),
    ("Thiazolidinediones", ["pioglitazone", "rosiglitazone", "troglitazone"]),
    ("Meglitinides", ["repaglinide", "nateglinide"]),
    ("Alpha-glucosidase inhibitors", ["acarbose", "miglitol"]),
    ("Combination therapies", ["glyburide-metformin", "glipizide-metformin",
                               "glimepiride-pioglitazone", "metformin-rosiglitazone",
                               "metformin-pioglitazone"]),
]
assert sorted(m for _, ms in MEDICATION_CLASSES for m in ms) == sorted(C.MEDICATIONS)

STEPS = [
    {"id": "patient", "title": "Patient & Admission", "icon": "user-round",
     "description": "Age group and how the patient was admitted and discharged.",
     "fields": ["age", "time_in_hospital", "admission_type_id", "admission_source_id",
                "discharge_disposition_id", "medical_specialty"]},
    {"id": "history", "title": "Medical History", "icon": "history",
     "description": "Prior healthcare use and the activity during this encounter.",
     "fields": ["number_inpatient", "number_emergency", "number_outpatient",
                "prior_encounters_in_data", "num_lab_procedures", "num_procedures", "num_medications",
                "number_diagnoses"]},
    {"id": "diagnoses", "title": "Diagnoses & Lab Results", "icon": "flask-conical",
     "description": "Diagnosis families (ICD-9 groups) and laboratory results.",
     "fields": ["diag_1_group", "diag_2_group", "diag_3_group", "max_glu_serum",
                "A1Cresult"]},
    {"id": "medication", "title": "Diabetes Medication", "icon": "pill",
     "description": "Diabetes treatment during the encounter and each medication's status.",
     "fields": ["diabetesMed", "change"] + C.MEDICATIONS},
]

NAV = [
    {"endpoint": "dashboard", "label": "Dashboard", "icon": "layout-dashboard"},
    {"endpoint": "predict_page", "label": "Patient Prediction", "icon": "stethoscope"},
    {"endpoint": "fairness", "label": "Fairness Analysis", "icon": "scale"},
    {"endpoint": "models", "label": "Model Comparison", "icon": "git-compare-arrows"},
    {"endpoint": "dataset", "label": "Dataset Analysis", "icon": "database"},
    {"endpoint": "about", "label": "About the Project", "icon": "book-open"},
]

DISCLAIMER = ("Educational research prototype. Not clinically validated: do not use it "
              "for medical decisions or patient care.")


def create_app(predictor: Predictor | None = None,
               research: ResearchResults | None = None) -> Flask:
    app = Flask(__name__)
    # A long-running server must never pair cached (old) templates with new JS:
    # re-read templates when they change on disk, and version every static URL
    # by its modification time so the browser never keeps an old script either.
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.auto_reload = True

    @app.url_defaults
    def _static_version(endpoint, values):
        if endpoint == "static" and "filename" in values and "v" not in values:
            try:
                values["v"] = int((Path(app.static_folder) / values["filename"]).stat().st_mtime)
            except OSError:
                pass

    app.json.ensure_ascii = False
    app.json.sort_keys = False
    # Jinja's |tojson sorts keys by default; keep the order the data was built in.
    app.jinja_env.policies["json.dumps_kwargs"] = {"sort_keys": False}

    model_error = None
    pred = predictor
    if pred is None:
        try:
            pred = Predictor()
        except Exception as e:  # missing / inconsistent model file: research pages still work
            pred, model_error = None, f"{type(e).__name__}: {e}"
    res = research or ResearchResults()

    def steps():
        """The form steps, keeping only the fields the loaded model needs."""
        if pred is None:
            return STEPS
        need = {*(["age"] if pred.uses_age else []), *pred.numeric, *pred.categorical}
        return [{**s, "fields": [f for f in s["fields"] if f in need]} for s in STEPS]

    # -------------------------------------------------------------- label helpers
    def field_label(f):
        if f in C.MEDICATIONS:
            return f.replace("-", " / ").title().replace(" / ", "-")
        return FIELD_LABELS.get(f, f)

    def value_label(f, v):
        if f in C.ENGINEERED and f != "prior_encounters_in_data":
            try:
                x = float(v)
                return f"{int(x)}" if x.is_integer() else f"{x:.1f}"
            except (TypeError, ValueError):
                return str(v)
        v = str(v)
        if f in C.MEDICATIONS:
            return MED_VALUE_LABELS.get(v, v)
        if f == "age":
            return f"{v.strip('[)').replace('-', '–')} years"
        mapped = VALUE_LABELS.get(f, {}).get(v)
        if mapped:
            return mapped
        if f == "medical_specialty":
            return _split_camel(v)
        code = pred.label(f, v) if pred else v
        return f"{code} (code {v})" if code != v and v != "Unknown" else code

    def choices(f):
        if f == "age":
            return AGE_BANDS
        opts = pred.options.get(f, []) if pred else []
        if f in C.MEDICATIONS:
            return [v for v in MED_VALUE_ORDER if v in opts]
        if f in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
            return sorted(opts, key=lambda v: (v == "Unknown", int(v) if v.isdigit() else 0))
        if f == "medical_specialty":
            return sorted(opts, key=lambda v: (v != "Missing", _split_camel(v).lower()))
        return opts

    def schema():
        """Everything the browser needs for labels and client-side checks. The
        server repeats every check (service.Predictor.validate)."""
        fields = {}
        for step in steps():
            for f in step["fields"]:
                if pred and f in pred.numeric:
                    lo, hi = NUMERIC_RANGES[f]
                    fields[f] = {"type": "number", "min": lo, "max": hi,
                                 "label": field_label(f), "step": step["id"]}
                else:
                    fields[f] = {"type": "choice", "label": field_label(f), "step": step["id"],
                                 "options": {v: value_label(f, v) for v in choices(f)}}
        return {"fields": fields, "steps": [s["id"] for s in steps()],
                "age_groups": {b: C.GROUP_DISPLAY.get(g, g) for b, g in C.AGE_GROUPS.items()},
                "samples": {k: {"title": s["title"], "summary": s["summary"],
                                "record": {f: str(v) for f, v in s["record"].items()}}
                            for k, s in SAMPLE_PATIENTS.items()}}

    @app.context_processor
    def layout_context():
        return {"nav": NAV, "model_ready": pred is not None, "model_error": model_error,
                "disclaimer": DISCLAIMER,
                "model_name": (pred.model_card()["approach"] if pred else None)}

    @app.template_filter("group")
    def group(g):
        return C.GROUP_DISPLAY.get(g, g)

    @app.template_filter("pct")
    def pct(v, digits=1):
        return "Not available" if v is None else f"{v * 100:.{digits}f}%"

    @app.template_filter("num")
    def num(v, digits=3):
        if v is None:
            return "Not available"
        if isinstance(v, (int, float)) and float(v).is_integer() and digits == 0:
            return f"{int(v):,}"
        return f"{v:,.{digits}f}"

    # -------------------------------------------------------------- prediction pages
    def render_form(values, errors=None, status=200, sample=None):
        if pred is None:
            return render_template("model_unavailable.html"), 503
        return render_template(
            "predict.html", steps=steps(), values=values, errors=errors or {},
            choices=choices, numeric=set(pred.numeric), field_label=field_label,
            value_label=value_label, field_help=FIELD_HELP, units=NUMERIC_UNITS,
            ranges=NUMERIC_RANGES, med_classes=MEDICATION_CLASSES, schema=schema(),
            sample=sample, age_map=C.AGE_GROUPS,
        ), status

    def render_result(values, result):
        card = pred.model_card()
        factors = [f for f in result["explanation"]["all_factors"]][:10]
        for f in factors:
            f["label"] = field_label(f["feature"])
            f["display"] = value_label(f["feature"], f["value"])
        thresholds = card["group_thresholds"]
        p = result["probability"]
        return render_template(
            "result.html", result=result, values=values, card=card, factors=factors,
            logit=math.log(p / (1 - p)) if 0 < p < 1 else None,
            thresholds=thresholds,
            age_label=value_label("age", result["age_band"]) if result["age_band"] else None,
            age_map=C.AGE_GROUPS, criteria=res.criteria(),
            summary=[(s, [(field_label(f), value_label(f, values.get(f, "")))
                          for f in s["fields"] if f in values]) for s in steps()],
            sample=request.form.get("_sample") or None,
        )

    def handle_prediction():
        if pred is None:
            return render_template("model_unavailable.html"), 503
        values = {k: v for k, v in request.form.to_dict().items() if not k.startswith("_")}
        try:
            result = pred.predict(values)
        except InputError as e:
            return render_form(values, errors=e.errors, status=400)
        return render_result(values, result)

    @app.get("/predict")
    def predict_page():
        key = request.args.get("sample")
        if key:
            if key not in SAMPLE_PATIENTS:
                abort(404)
            s = SAMPLE_PATIENTS[key]
            return render_form({f: str(v) for f, v in s["record"].items()}, sample=key)
        return render_form({})

    @app.post("/predict")
    def predict_submit():
        return handle_prediction()

    @app.post("/predict/edit")
    def predict_edit():
        values = {k: v for k, v in request.form.to_dict().items() if not k.startswith("_")}
        return render_form(values)

    @app.post("/")
    def predict_form():  # stage-D endpoint, kept
        return handle_prediction()

    # -------------------------------------------------------------- research pages
    @app.get("/")
    def dashboard():
        return render_template("dashboard.html", data=res.dashboard(),
                               card=pred.model_card() if pred else None)

    @app.get("/fairness")
    def fairness():
        return render_template("fairness.html", data=res.fairness_page())

    @app.get("/models")
    def models():
        return render_template("models.html", data=res.models_page())

    @app.get("/dataset")
    def dataset():
        return render_template("dataset.html", data=res.dataset())

    @app.get("/about")
    def about():
        return render_template(
            "about.html", final=res.final_model(), models_trained=res.models_trained(),
            base=res.json("selected_baseline.json"),
            comparison=res.comparison("validation"), dataset=res.dataset(), price=res.ethical_price(),
            metrics=res.fairness_page()["metrics"], criteria=res.criteria(),
            approach_labels=APPROACH_LABELS)

    # -------------------------------------------------------------- API (stage D)
    @app.post("/api/predict")
    def predict_api():
        if pred is None:
            return jsonify(error="model not loaded", detail=model_error), 503
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="send a JSON object with the input fields"), 400
        try:
            return jsonify(pred.predict(body))
        except InputError as e:
            return jsonify(error="invalid input", fields=e.errors), 400

    @app.get("/api/model-info")
    def model_info():
        if pred is None:
            return jsonify(error="model not loaded", detail=model_error), 503
        return jsonify(model=pred.model_card(),
                       inputs={**({"age": AGE_BANDS} if pred.uses_age else {}),
                               **{f: "integer" for f in pred.numeric},
                               **pred.options},
                       example=pred.defaults)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    return app


def _split_camel(v: str) -> str:
    """'InternalMedicine' -> 'Internal Medicine' (display only)."""
    out = []
    for i, ch in enumerate(v):
        if ch.isupper() and i and v[i - 1].islower():
            out.append(" ")
        out.append(ch)
    return "".join(out).replace("&", " & ").replace("  ", " ")
