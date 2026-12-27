"""Synthetic demonstration patients for the prediction form.

These are hand-written INPUT records, not real patients and not taken from the
dataset. They only fill in the form; the score, threshold and decision shown
for them are always computed by the final model at request time. Every field
the model needs is given explicitly, so nothing is filled in silently.
"""
from __future__ import annotations

from . import config as C

_NO_MEDS = {m: "No" for m in C.MEDICATIONS}

SAMPLE_PATIENTS = {
    "A": {
        "title": "Sample Patient A",
        "summary": "Older adult, long stay, several prior admissions, discharged to a "
                   "skilled nursing facility, insulin dose increased.",
        "record": {
            "age": "[70-80)", "time_in_hospital": 9,
            "admission_type_id": "1", "admission_source_id": "7",
            "discharge_disposition_id": "3", "medical_specialty": "InternalMedicine",
            "number_inpatient": 4, "number_emergency": 1, "number_outpatient": 1,
            "prior_encounters_in_data": 5,
            "num_lab_procedures": 62, "num_procedures": 1, "num_medications": 24,
            "number_diagnoses": 9,
            "diag_1_group": "Circulatory", "diag_2_group": "Diabetes",
            "diag_3_group": "Genitourinary",
            "max_glu_serum": "None", "A1Cresult": ">8",
            "change": "Ch", "diabetesMed": "Yes",
            **_NO_MEDS, "insulin": "Up", "metformin": "Steady",
        },
    },
    "B": {
        "title": "Sample Patient B",
        "summary": "Middle-aged adult, short elective stay, no prior visits, "
                   "discharged home on metformin.",
        "record": {
            "age": "[40-50)", "time_in_hospital": 2,
            "admission_type_id": "3", "admission_source_id": "1",
            "discharge_disposition_id": "1", "medical_specialty": "Surgery-General",
            "number_inpatient": 0, "number_emergency": 0, "number_outpatient": 0,
            "prior_encounters_in_data": 0,
            "num_lab_procedures": 30, "num_procedures": 2, "num_medications": 10,
            "number_diagnoses": 5,
            "diag_1_group": "Musculoskeletal", "diag_2_group": "Circulatory",
            "diag_3_group": "Diabetes",
            "max_glu_serum": "None", "A1Cresult": "Norm",
            "change": "No", "diabetesMed": "Yes",
            **_NO_MEDS, "metformin": "Steady",
        },
    },
    "C": {
        "title": "Sample Patient C",
        "summary": "Young adult admitted through the emergency room with one prior "
                   "admission and a high HbA1c; insulin unchanged.",
        "record": {
            "age": "[20-30)", "time_in_hospital": 3,
            "admission_type_id": "1", "admission_source_id": "7",
            "discharge_disposition_id": "1", "medical_specialty": "Missing",
            "number_inpatient": 1, "number_emergency": 0, "number_outpatient": 0,
            "prior_encounters_in_data": 1,
            "num_lab_procedures": 45, "num_procedures": 0, "num_medications": 12,
            "number_diagnoses": 6,
            "diag_1_group": "Diabetes", "diag_2_group": "Other",
            "diag_3_group": "Respiratory",
            "max_glu_serum": "None", "A1Cresult": ">8",
            "change": "No", "diabetesMed": "Yes",
            **_NO_MEDS, "insulin": "Steady",
        },
    },
}
