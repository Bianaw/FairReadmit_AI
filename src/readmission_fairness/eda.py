"""Tabular EDA helpers: class imbalance, group representation, statistics.

Note on independence: 23% of patients have more than one encounter, so
encounters are not independent observations. Chi-square p-values and Wilson
intervals computed on encounters are therefore somewhat optimistic. As a
sensitivity check, `chi2_independence(..., first_encounter_only=True)` repeats
the test on one encounter per patient (the lowest encounter_id).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import chi2_contingency

from . import config as C
from .metrics import wilson_ci

__all__ = ["wilson_ci", "class_balance", "representation", "chi2_independence",
           "first_encounters", "intersection"]


def first_encounters(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: their earliest encounter (by encounter_id)."""
    return df.sort_values(C.ENCOUNTER_ID).drop_duplicates(C.PATIENT_ID)


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    t = df[C.TARGET].value_counts().sort_index().rename("n").to_frame()
    t["share"] = t["n"] / t["n"].sum()
    t.loc["imbalance_ratio (neg:pos)"] = [t.loc[0, "n"] / t.loc[1, "n"], float("nan")]
    return t


def representation(df: pd.DataFrame, attr: str) -> pd.DataFrame:
    """Size, share, positives and base rate (with CI) for each group.

    'share' is the share *in this dataset*. A small share shows low
    representation in the data; it does not prove under-representation
    relative to the real diabetic population, which needs external data.
    """
    g = df.groupby(attr, observed=True)
    t = pd.DataFrame({"n": g.size(), "patients": g[C.PATIENT_ID].nunique(),
                      "positives": g[C.TARGET].sum()})
    t["share"] = t["n"] / t["n"].sum()
    t["rate"] = t["positives"] / t["n"]
    t["ci_low"], t["ci_high"] = wilson_ci(t["positives"], t["n"])
    t["size_vs_largest"] = t["n"] / t["n"].max()
    t["rate_vs_overall"] = t["rate"] / df[C.TARGET].mean()
    t.index = t.index.astype(str)
    order = [x for x in C.GROUP_ORDER.get(attr, []) if x in t.index]
    return t.loc[order + [x for x in t.index if x not in order]]


def chi2_independence(df: pd.DataFrame, attr: str, first_encounter_only=False) -> dict:
    """Chi-square test: is the 30-day readmission rate associated with attr?"""
    d = first_encounters(df) if first_encounter_only else df
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(d[attr], d[C.TARGET]))
    return {"attribute": attr,
            "sample": "first encounter per patient" if first_encounter_only else "all encounters",
            "n": len(d), "chi2": chi2, "dof": dof, "p_value": p}


def intersection(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    t = df.groupby([a, b], observed=True)[C.TARGET].agg(["size", "sum", "mean"])
    t.columns = ["n", "positives", "rate"]
    t["share"] = t["n"] / len(df)
    return t
