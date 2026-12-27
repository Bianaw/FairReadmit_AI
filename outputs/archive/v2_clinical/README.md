# Archive: version 2 (clinical criterion: recall >= 70%, FPR <= 50%)

Snapshot of `outputs/tables`, `outputs/models` and `outputs/figures` taken on
2026-12-14, before the selection criteria were changed to accuracy priority
(lecturer feedback: accuracy is the main metric, the mandatory recall >= 70%
requirement is removed).

* Base model of version 2: tuned XGBoost + engineered features, no protected
  inputs, global threshold 0.100 (validation recall 70.2%, accuracy 57.1%).
* Final model of version 2: the same base + one threshold per age group
  (<30: 0.065, 30-60: 0.080, 60+: 0.100). Validation accuracy 53.0%,
  recall 73.9%; test accuracy 52.6%, recall 72.2%.
* Kept for documentation only. The app does not read anything from this folder.
  The code that produced it is in `backup/before_accuracy_priority_2026-12-14/`.
