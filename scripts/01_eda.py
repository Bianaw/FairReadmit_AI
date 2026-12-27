"""Stage A - data audit, cleaning report and exploratory data analysis.

Run from the repository root:
    python scripts/01_eda.py
Writes figures to outputs/figures/ and tables to outputs/tables/.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from readmission_fairness import config as C, data, eda, plots  # noqa: E402

pd.set_option("display.width", 200)


def main():
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    T = C.TABLE_DIR

    # ---------------------------------------------------------------- audit
    raw = data.load_raw()
    print(f"Raw file: {raw.shape[0]:,} encounters x {raw.shape[1]} columns")
    dup = data.duplicate_report(raw)
    (T / "data_duplicates.json").write_text(json.dumps(dup, indent=2))
    print("Duplicates:", dup)

    miss_before = data.missing_report(raw)
    miss_before.to_csv(T / "missing_before_cleaning.csv")

    # Who is excluded as expired / hospice, and what was their label?
    excl = raw[raw["discharge_disposition_id"].isin(C.EXCLUDED_DISCHARGE)]
    excl_tab = (excl.assign(reason=excl["discharge_disposition_id"].map(C.EXCLUDED_DISCHARGE))
                .groupby("reason")["readmitted"].value_counts().unstack(fill_value=0))
    excl_tab.to_csv(T / "excluded_expired_hospice.csv")
    print("\nExpired / hospice encounters by label:\n", excl_tab)

    # ---------------------------------------------------------------- clean
    df, log = data.clean(raw, return_log=True)
    log.to_csv(T / "cleaning_log.csv", index=False)
    print("\nCleaning log:\n", log[["step", "rows_before", "rows_after", "rows_removed"]])
    miss_after = data.missing_report(df)
    miss_after.to_csv(T / "missing_after_cleaning.csv")
    cols = miss_before.index[miss_before["total_missing"] > 0]
    side = pd.DataFrame({
        "missing_before": miss_before.loc[cols, "total_missing"],
        "pct_before": miss_before.loc[cols, "pct_missing"].round(2),
        "handling": [{
            "race": "'?' -> 'Unknown' category (kept, flagged as missing)",
            "gender": "Unknown/Invalid rows removed (3)",
            "weight": "column dropped (97% missing)",
            "payer_code": "column dropped (40% missing, administrative)",
            "medical_specialty": "'?' -> 'Missing' category",
            "diag_1": "'?' -> 'Missing' disease family",
            "diag_2": "'?' -> 'Missing' disease family",
            "diag_3": "'?' -> 'Missing' disease family",
        }.get(c, "missing code -> 'Unknown' category" if c in C.MISSING_CODES else "")
            for c in cols],
    })
    after_col = {c: c if c in df else f"{c}_group" for c in cols}
    # After cleaning, report separately:
    #  * unhandled_missing_after: raw missing markers still present ('?', NaN, ...)
    #  * recoded_as_category_after: missing values recoded as 'Unknown'/'Missing'.
    #    These are still MISSING information, not imputed values.
    #  * imputed_after: values filled in with an estimate (none in this project).
    gone = [after_col[c] not in df for c in cols]
    side["status_after"] = ["column dropped" if g else "column kept" for g in gone]
    side["unhandled_missing_after"] = [
        0 if g else int(miss_after.loc[after_col[c], "total_missing"]) for c, g in zip(cols, gone)]
    side["recoded_as_category_after"] = [
        0 if g else int(miss_after.loc[after_col[c], "recoded_as_category"])
        for c, g in zip(cols, gone)]
    side["pct_recoded_after"] = (100 * side["recoded_as_category_after"] / len(df)).round(2)
    side["imputed_after"] = 0
    side.to_csv(T / "missing_summary.csv")
    print("\nMissing values (before -> after):\n", side.drop(columns="handling").to_string())
    print("\n'None' (= test not performed) kept as a category:",
          miss_before.loc[C.TEST_NOT_DONE_COLUMNS, "test_not_done"].to_dict())

    # ---------------------------------------------------------------- imbalance
    cb = eda.class_balance(df)
    cb.to_csv(T / "eda_class_balance.csv")
    print("\nClass balance:\n", cb.round(4))

    # ---------------------------------------------------------------- representation
    rep = {a: eda.representation(df, a) for a in C.PROTECTED}
    for a, t in rep.items():
        t.to_csv(T / f"eda_representation_{a}.csv")
        print(f"\n{a}:\n", t[["n", "patients", "share", "positives", "rate",
                              "ci_low", "ci_high"]].round(4))
    decades = eda.representation(df, "age")
    decades.to_csv(T / "eda_representation_age_decades.csv")

    chi = pd.DataFrame([eda.chi2_independence(df, a, first)
                        for a in C.PROTECTED for first in (False, True)])
    chi.to_csv(T / "eda_chi2_base_rate.csv", index=False)
    print("\nChi-square (base rate vs attribute):\n", chi)

    # ---------------------------------------------------------------- engineered features
    # Built by data.add_engineered_features (row-wise, known at discharge). TRAIN-free
    # description of the whole cleaned dataset, like the other EDA tables.
    eng = data.add_engineered_features(df)
    desc = {"total_prior_visits": "outpatient + emergency + inpatient visits in the prior year",
            "n_meds_active": "diabetes medications prescribed (value not 'No')",
            "n_meds_changed": "diabetes medications whose dose changed (Up / Down)",
            "labs_per_day": "num_lab_procedures / time_in_hospital",
            "meds_per_day": "num_medications / time_in_hospital",
            "prior_encounters_in_data": "earlier encounters of the same patient in the file"}
    rows = []
    for f in C.ENGINEERED:
        g = eng.groupby(C.TARGET)[f]
        rows.append({"feature": f, "definition": desc[f], "mean": eng[f].mean(),
                     "median": eng[f].median(), "max": eng[f].max(),
                     "mean_not_readmitted": g.mean().get(0), "mean_readmitted": g.mean().get(1),
                     "spearman_with_target": eng[f].corr(eng[C.TARGET], method="spearman")})
    eng_tab = pd.DataFrame(rows)
    eng_tab.to_csv(T / "eda_engineered_features.csv", index=False)
    print("\nEngineered features:\n", eng_tab.drop(columns="definition").round(3).to_string(index=False))

    # ---------------------------------------------------------------- intersections
    for a, b in (("race", "age_group"), ("race", "gender"), ("age_group", "gender")):
        eda.intersection(df, a, b).to_csv(T / f"eda_intersection_{a}_{b}.csv")

    # ---------------------------------------------------------------- splits
    train, val, test = data.split(df)
    prof = data.split_profile({"train": train, "validation": val, "test": test})
    prof.to_csv(T / "split_profile.csv")
    print("\nSplit profile:\n", prof.round(4))

    # ---------------------------------------------------------------- figures
    paths = [
        plots.missing_values(side, len(df)),
        plots.class_balance(df),
        plots.representation(rep),
        plots.age_decades(decades),
        plots.base_rates(rep, df[C.TARGET].mean()),
        plots.intersection_heatmap(df, "race", "age_group"),
        plots.intersection_heatmap(df, "race", "gender"),
    ]
    print("\nFigures:", *[p.name for p in paths], sep="\n  ")


if __name__ == "__main__":
    main()
