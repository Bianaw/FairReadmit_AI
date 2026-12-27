# Archive: version 1 (stage-B XGBoost as base model)

Snapshot of `outputs/tables`, `outputs/models` and `outputs/figures` taken on
2026-12-13, before the base model was re-selected among the model-search
candidates (tuned models + ensembles) and stages B and C were re-run.

* Final model of version 1: XGBoost without protected attributes + one decision
  threshold per age group (<30: 0.070, 30-60: 0.085, 60+: 0.100).
* Kept for documentation and comparison only. The app does not load anything
  from this folder except, read-only, the comparison row "Version 1 model" on
  the Model Comparison screen.
