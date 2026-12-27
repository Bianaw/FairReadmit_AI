# נספח: כל יעדי ה-Accuracy (Validation בלבד)

> נוצר על ידי `scripts/11_accuracy_sweep_report.py`. לכל שיטה מוצגת התצורה הטובה ביותר לפי הכלל. כשאף תצורה לא עומדת בכלל, מוצגת זו עם ה-Recall הגבוה ביותר, והדרישה שנכשלה מסומנת ב-✘. כל התצורות: `tables/all_candidates.csv`.

## יעד 85.0%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `logreg_stageB_without` | ללא טיפול (סף אחד) | `one threshold` | 0.205 | 85.06% | 18.1% | 26.8% | 0.216 | 0.559 | 0.086 | 0.042 | 0.006 | 327 | 13,192 | 892 | 1,483 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio1.0` | 0.93 | 85.21% | 18.3% | 27.5% | 0.220 | 0.561 | 0.167 | 0.045 | 0.014 | 331 | 13,213 | 871 | 1,479 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.885 | 85.33% | 18.8% | 28.3% | 0.226 | 0.563 | 0.204 | 0.067 | 0.025 | 340 | 13,222 | 862 | 1,470 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.65 | 85.03% | 20.2% | 28.1% | 0.235 | 0.568 | 0.143 | 0.087 | 0.028 | 366 | 13,149 | 935 | 1,444 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_balanced` | 0.93 | 85.01% | 20.4% | 28.2% | 0.237 | 0.569 | 0.112 | 0.049 | 0.009 | 370 | 13,141 | 943 | 1,440 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.75, 30-60: 0.665, 60+: 0.645 | 85.01% | 20.3% | 28.1% | 0.236 | 0.568 | 0.039 | 0.026 | 0.010 | 368 | 13,143 | 941 | 1,442 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.47, 30-60: 0.43, 60+: 0.415 | 85.01% | 21.7% | 28.9% | 0.248 | 0.574 | 0.094 | 0.048 | 0.023 | 392 | 13,120 | 964 | 1,418 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.73, 30-60: 0.635, 60+: 0.655 | 85.09% | 21.5% | 29.1% | 0.247 | 0.574 | 0.098 | 0.041 | 0.029 | 389 | 13,135 | 949 | 1,421 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `ens_stack_all4` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.27, 30-60: 0.215, 60+: 0.215 | 85.06% | 21.5% | 29.0% | 0.247 | 0.574 | 0.100 | 0.049 | 0.020 | 389 | 13,131 | 953 | 1,421 | ✔ | ✔ | ✔ | ✔ | ✘ |

## יעד 85.5%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe` | ללא טיפול (סף אחד) | `one threshold` | 0.43 | 85.54% | 19.7% | 29.7% | 0.237 | 0.569 | 0.150 | 0.029 | 0.021 | 357 | 13,238 | 846 | 1,453 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio0.5` | 0.88 | 85.92% | 16.3% | 29.0% | 0.209 | 0.556 | 0.166 | 0.022 | 0.012 | 295 | 13,361 | 723 | 1,515 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.89 | 85.84% | 17.3% | 29.4% | 0.218 | 0.560 | 0.176 | 0.049 | 0.021 | 314 | 13,330 | 754 | 1,496 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.66 | 85.50% | 18.0% | 28.4% | 0.220 | 0.561 | 0.156 | 0.043 | 0.028 | 325 | 13,265 | 819 | 1,485 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_kamiran` | 0.665 | 85.67% | 18.4% | 29.4% | 0.226 | 0.564 | 0.137 | 0.037 | 0.005 | 333 | 13,284 | 800 | 1,477 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.785, 30-60: 0.665, 60+: 0.66 | 85.51% | 18.5% | 28.8% | 0.225 | 0.563 | 0.047 | 0.034 | 0.008 | 335 | 13,256 | 828 | 1,475 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ens_stack_all4` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.3, 30-60: 0.245, 60+: 0.215 | 85.52% | 19.9% | 29.7% | 0.238 | 0.569 | 0.087 | 0.046 | 0.019 | 360 | 13,233 | 851 | 1,450 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.515, 30-60: 0.455, 60+: 0.42 | 85.52% | 19.9% | 29.7% | 0.238 | 0.569 | 0.093 | 0.039 | 0.021 | 360 | 13,232 | 852 | 1,450 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `ens_stack_cat_lgbm_xgb` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.3, 30-60: 0.225, 60+: 0.22 | 85.54% | 19.8% | 29.7% | 0.238 | 0.569 | 0.087 | 0.045 | 0.027 | 359 | 13,236 | 848 | 1,451 | ✔ | ✔ | ✔ | ✔ | ✘ |

## יעד 86.0%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ens_stack_cat_lgbm_xgb` | ללא טיפול (סף אחד) | `one threshold` | 0.23 | 86.02% | 18.5% | 31.0% | 0.232 | 0.566 | 0.164 | 0.046 | 0.034 | 335 | 13,337 | 747 | 1,475 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio1.0` | 0.935 | 86.15% | 15.4% | 29.4% | 0.202 | 0.553 | 0.162 | 0.045 | 0.014 | 279 | 13,414 | 670 | 1,531 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.895 | 86.42% | 16.4% | 31.5% | 0.216 | 0.559 | 0.182 | 0.025 | 0.028 | 297 | 13,439 | 645 | 1,513 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.675 | 86.22% | 16.0% | 30.2% | 0.209 | 0.556 | 0.174 | 0.031 | 0.014 | 290 | 13,414 | 670 | 1,520 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_kamiran` | 0.675 | 86.09% | 17.0% | 30.2% | 0.217 | 0.560 | 0.150 | 0.031 | 0.009 | 307 | 13,376 | 708 | 1,503 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.785, 30-60: 0.665, 60+: 0.675 | 86.02% | 16.8% | 29.8% | 0.215 | 0.559 | 0.071 | 0.014 | 0.006 | 304 | 13,368 | 716 | 1,506 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe_onehot` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.565, 30-60: 0.415, 60+: 0.445 | 86.05% | 18.3% | 30.9% | 0.230 | 0.565 | 0.094 | 0.041 | 0.003 | 331 | 13,345 | 739 | 1,479 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.53, 30-60: 0.44, 60+: 0.44 | 86.05% | 18.2% | 30.9% | 0.229 | 0.565 | 0.091 | 0.041 | 0.020 | 330 | 13,346 | 738 | 1,480 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `ens_stack_cat_lgbm_xgb` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.32, 30-60: 0.23, 60+: 0.23 | 86.05% | 18.2% | 30.9% | 0.229 | 0.565 | 0.092 | 0.044 | 0.031 | 330 | 13,346 | 738 | 1,480 | ✔ | ✔ | ✔ | ✔ | ✘ |

## יעד 86.5%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe` | ללא טיפול (סף אחד) | `one threshold` | 0.455 | 86.54% | 16.4% | 32.2% | 0.217 | 0.560 | 0.169 | 0.020 | 0.014 | 297 | 13,458 | 626 | 1,513 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio0.5` | 0.89 | 86.71% | 13.6% | 30.9% | 0.189 | 0.548 | 0.180 | 0.060 | 0.013 | 246 | 13,535 | 549 | 1,564 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.9 | 86.74% | 14.5% | 31.9% | 0.199 | 0.553 | 0.187 | 0.032 | 0.016 | 262 | 13,525 | 559 | 1,548 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.685 | 86.59% | 14.4% | 30.9% | 0.197 | 0.551 | 0.175 | 0.040 | 0.009 | 261 | 13,501 | 583 | 1,549 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_kamiran` | 0.685 | 86.53% | 15.6% | 31.5% | 0.209 | 0.556 | 0.162 | 0.046 | 0.009 | 283 | 13,470 | 614 | 1,527 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.785, 30-60: 0.675, 60+: 0.685 | 86.52% | 15.7% | 31.6% | 0.210 | 0.557 | 0.061 | 0.028 | 0.006 | 284 | 13,468 | 616 | 1,526 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.54, 30-60: 0.45, 60+: 0.455 | 86.50% | 16.7% | 32.2% | 0.220 | 0.561 | 0.094 | 0.031 | 0.011 | 302 | 13,447 | 637 | 1,508 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.53, 30-60: 0.48, 60+: 0.445 | 86.58% | 16.7% | 32.6% | 0.221 | 0.561 | 0.098 | 0.042 | 0.015 | 302 | 13,459 | 625 | 1,508 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe_onehot` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.565, 30-60: 0.46, 60+: 0.445 | 86.52% | 16.5% | 32.2% | 0.218 | 0.560 | 0.087 | 0.039 | 0.008 | 299 | 13,453 | 631 | 1,511 | ✔ | ✔ | ✔ | ✔ | ✘ |

## יעד 87.0%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe` | ללא טיפול (סף אחד) | `one threshold` | 0.47 | 87.01% | 15.0% | 34.0% | 0.208 | 0.556 | 0.183 | 0.041 | 0.017 | 271 | 13,559 | 525 | 1,539 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio0.5` | 0.895 | 87.11% | 12.1% | 32.4% | 0.176 | 0.544 | 0.183 | 0.069 | 0.012 | 219 | 13,627 | 457 | 1,591 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.905 | 87.10% | 13.1% | 33.2% | 0.188 | 0.549 | 0.200 | 0.017 | 0.019 | 237 | 13,607 | 477 | 1,573 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_balanced` | 0.945 | 87.18% | 12.8% | 33.5% | 0.185 | 0.548 | 0.175 | 0.021 | 0.012 | 232 | 13,624 | 460 | 1,578 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_kamiran` | 0.7 | 87.05% | 13.6% | 33.2% | 0.193 | 0.551 | 0.167 | 0.037 | 0.010 | 247 | 13,588 | 496 | 1,563 | ✔ | ✔ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.77, 30-60: 0.68, 60+: 0.705 | 87.01% | 13.8% | 33.1% | 0.194 | 0.551 | 0.099 | 0.010 | 0.007 | 249 | 13,580 | 504 | 1,561 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ens_stack_all4` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.35, 30-60: 0.265, 60+: 0.245 | 87.03% | 14.9% | 34.1% | 0.208 | 0.556 | 0.088 | 0.030 | 0.018 | 270 | 13,562 | 522 | 1,540 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.55, 30-60: 0.48, 60+: 0.465 | 87.03% | 14.9% | 34.1% | 0.208 | 0.556 | 0.093 | 0.036 | 0.011 | 270 | 13,562 | 522 | 1,540 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `ens_vote_prob_cat_lgbm_xgb` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.575, 30-60: 0.48, 60+: 0.455 | 87.01% | 14.7% | 33.8% | 0.205 | 0.555 | 0.074 | 0.041 | 0.011 | 266 | 13,564 | 520 | 1,544 | ✔ | ✔ | ✔ | ✔ | ✘ |

## יעד 87.5%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ens_vote_prob_cat_lgbm_xgb` | ללא טיפול (סף אחד) | `one threshold` | 0.48 | 87.50% | 12.8% | 36.2% | 0.189 | 0.550 | 0.176 | 0.051 | 0.016 | 232 | 13,676 | 408 | 1,578 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio0.5` | 0.91 | 87.72% | 8.7% | 34.6% | 0.139 | 0.533 | 0.199 | 0.045 | 0.003 | 158 | 13,785 | 299 | 1,652 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.915 | 87.64% | 10.4% | 35.5% | 0.161 | 0.540 | 0.185 | 0.018 | 0.006 | 189 | 13,741 | 343 | 1,621 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.725 | 87.57% | 9.9% | 34.2% | 0.154 | 0.537 | 0.176 | 0.083 | 0.010 | 180 | 13,738 | 346 | 1,630 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_age_group_kamiran` | 0.72 | 87.54% | 11.7% | 35.6% | 0.176 | 0.545 | 0.154 | 0.045 | 0.007 | 212 | 13,701 | 383 | 1,598 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | 0.725 | 87.52% | 10.6% | 34.4% | 0.162 | 0.540 | 0.136 | 0.063 | 0.007 | 192 | 13,718 | 366 | 1,618 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ens_stack_cat_lgbm_xgb` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.355, 30-60: 0.265, 60+: 0.265 | 87.50% | 13.2% | 36.5% | 0.194 | 0.551 | 0.097 | 0.045 | 0.008 | 239 | 13,669 | 415 | 1,571 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_fe` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.565, 30-60: 0.48, 60+: 0.495 | 87.56% | 13.0% | 36.8% | 0.192 | 0.551 | 0.090 | 0.042 | 0.004 | 235 | 13,681 | 403 | 1,575 | ✔ | ✔ | ✔ | ✔ | ✘ |
| `catboost_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | <30: 0.26, 30-60: 0.47, 60+: 0.52 | 87.52% | 13.3% | 36.7% | 0.195 | 0.552 | 0.544 | 0.046 | 0.011 | 240 | 13,670 | 414 | 1,570 | ✔ | ✔ | ✘ | ✘ | ✘ |

## יעד 88.0%

### ניסויים שכבר נבדקו

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe_onehot` | ללא טיפול (סף אחד) | `one threshold` | 0.52 | 88.00% | 10.2% | 39.6% | 0.162 | 0.541 | 0.203 | 0.066 | 0.001 | 185 | 13,802 | 282 | 1,625 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Oversampling | `pre_random_oversampling_ratio0.5` | 0.92 | 88.08% | 7.2% | 37.9% | 0.122 | 0.529 | 0.184 | 0.054 | 0.003 | 131 | 13,869 | 215 | 1,679 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Random Undersampling | `pre_random_undersampling_ratio0.5` | 0.925 | 88.05% | 7.2% | 37.2% | 0.120 | 0.528 | 0.176 | 0.017 | 0.014 | 130 | 13,865 | 219 | 1,680 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Hybrid Resampling | `pre_resample_age_group_kamiran` | 0.75 | 88.06% | 8.1% | 38.4% | 0.133 | 0.532 | 0.164 | 0.045 | 0.012 | 146 | 13,850 | 234 | 1,664 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Weighted Loss | `in_weights_racexage_groupxgender_kamiran` | 0.755 | 88.02% | 7.6% | 37.3% | 0.127 | 0.530 | 0.184 | 0.030 | 0.001 | 138 | 13,852 | 232 | 1,672 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | 0.76 | 88.04% | 7.6% | 37.5% | 0.126 | 0.530 | 0.152 | 0.051 | 0.001 | 137 | 13,856 | 228 | 1,673 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `lightgbm_tuned_without_base` | Fairlearn ThresholdOptimizer | `post_threshold_optimizer_age_group_accuracy` | randomised | 88.61% | 1.8% | 50.0% | 0.035 | 0.508 | 0.020 | 0.020 | 0.004 | 33 | 14,051 | 33 | 1,777 | ✔ | ✘ | ✔ | ✘ | ✘ |

### הרחבה: ספי גיל על מודלים שמורים אחרים (3 המובילים)

| מודל | שיטה | תצורה | ספים | Accuracy | Recall | Precision | F1 | Bal. Acc. | EO גיל | EO מוצא | EO מגדר | TP | TN | FP | FN | Acc | Bal | EO | עומד בכלל | Recall ≥ 30% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `catboost_tuned_without_fe_onehot` | Group Threshold (גיל) | `one threshold per age group` | 0.52 | 88.00% | 10.2% | 39.6% | 0.162 | 0.541 | 0.203 | 0.066 | 0.001 | 185 | 13,802 | 282 | 1,625 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `xgboost_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | 0.285 | 88.01% | 9.9% | 39.5% | 0.159 | 0.540 | 0.166 | 0.029 | 0.007 | 180 | 13,808 | 276 | 1,630 | ✔ | ✘ | ✘ | ✘ | ✘ |
| `catboost_tuned_without_base` | Group Threshold (גיל) | `one threshold per age group` | 0.53 | 88.02% | 9.8% | 39.6% | 0.158 | 0.540 | 0.192 | 0.048 | 0.001 | 178 | 13,812 | 272 | 1,632 | ✔ | ✘ | ✘ | ✘ | ✘ |
