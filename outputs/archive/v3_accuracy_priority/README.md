# Archive: version 3 (accuracy priority: target 90%, recall >= 30%, balanced accuracy >= 0.55)

Snapshot of `outputs/tables`, `outputs/models` and `outputs/figures` taken on
2026-12-25, before the requirements were changed to accuracy >= 85%, worst-case
Equalized Odds gap <= 0.10 and balanced accuracy >= 0.55 (no minimum for recall).

* Base model of version 3: tuned LightGBM without engineered features, no
  protected inputs, global threshold 0.600.
* Final model of version 3: the same base + one threshold per age group
  (<30: 0.600, 30-60: 0.600, 60+: 0.590). Validation accuracy 80.5%, recall 31.8%;
  test accuracy 80.6%, recall 33.9%, worst-case Equalized Odds gap 0.261.
* All mitigation results here belong to LightGBM. They are not comparable row by
  row with the current tables, where every method is applied to CatBoost.
* Kept for documentation. The app reads nothing from this folder; only
  `scripts/14_ethical_price.py` reads it, to compare missed readmissions.
  Code and documents of version 3: `backup/before_catboost_final_2026-12-25/`
  and `docs/archive/v3_accuracy_priority/`.
