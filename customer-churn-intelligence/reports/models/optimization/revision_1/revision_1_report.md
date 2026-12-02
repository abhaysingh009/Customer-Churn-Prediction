# Phase 5 Audit & Correction Report (`revision_1`)

## 1. Audit of Phase 4 Random Forest Discrepancy
- **Authoritative Phase 4 RF Baseline (`reports/models/baseline/baseline_metrics.json`):** Accuracy = `0.7757`, Precision = `0.5973`, Recall = `0.4759`, F1 = `0.5298`, ROC-AUC = `0.8221`, PR-AUC = `0.6098`, CM = `[[915, 120], [196, 178]]`.
- **Root Cause of Phase 5 Discrepancy (`0.7736`, `[[910, 125], [194, 180]]`):** In `scikit-learn`, `RandomForestClassifier.predict()` assigns class `1` when `p > 0.50` (exact `p == 0.50` ties from 100 trees go to class `0`), whereas Phase 5's `evaluate_pipeline_at_threshold(..., 0.50)` used `p >= 0.50` (7 tie rows shifted to class `1`).
- **Resolution:** Preserved all Phase 4 files untouched and used the authoritative Phase 4 saved metrics directly in `revision_1` comparisons.

## 2. Corrected Threshold-Selection Methodology
- Carved a dedicated stratified 80/20 split from the original training set (`n = 5,634`, `random_state = 42`):
  - **Model-Development Subset (`X_dev`):** 4,507 rows (No=0: 3,311, Yes=1: 1,196, Churn Rate: 26.54%)
  - **Threshold-Validation Subset (`X_val`):** 1,127 rows (No=0: 828, Yes=1: 299, Churn Rate: 26.53%)
- **Original Held-Out Test Set (`n = 1,409`):** Completely excluded from tuning and threshold selection.
- **Runtime:** 52.13 seconds.

## 3. Hyperparameter Tuning (5-Fold CV on `X_dev` Only)
| Model | Best Params | CV F1 (± std) | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | `{"n_estimators": 100, "min_samples_leaf": 5, "max_depth": 10, "class_weight": "balanced"}` | 0.6318 (±0.0132) | 0.7718 | 0.5352 | 0.8436 | 0.6581 |
| Logistic Regression | `{"C": 0.1, "class_weight": "balanced"}` | 0.6311 (±0.0100) | 0.8010 | 0.5207 | 0.8439 | 0.6592 |
| Decision Tree | `{"class_weight": "balanced", "max_depth": 3, "min_samples_leaf": 1, "min_samples_split": 2}` | 0.6147 (±0.0262) | 0.7701 | 0.5116 | 0.8131 | 0.5490 |

- **Selected Tuned Model:** `Random Forest` with `{"n_estimators": 100, "min_samples_leaf": 5, "max_depth": 10, "class_weight": "balanced"}`

## 4. Dedicated Validation Set Threshold Analysis (`X_val`, n = 1,127)
- **Reference Threshold `0.50`:** Accuracy = 0.7684, Precision = 0.5446, Recall = 0.7759, F1 = 0.6400, FP = 194, FN = 67
- **Selected Threshold `0.60` (Max Validation F1):** Accuracy = 0.7995, Precision = 0.6103, Recall = 0.6756, F1 = 0.6413, FP = 129, FN = 97
- **Validation >= 60% Recall:** threshold `0.65` (Recall=0.6154, Precision=0.6643, F1=0.6389)
- **Validation >= 70% Recall:** threshold `0.55` (Recall=0.7224, Precision=0.5760, F1=0.6409)
- **Validation >= 80% Recall:** threshold `0.45` (Recall=0.8161, Precision=0.5214, F1=0.6362)

## 5. Final Refitted Model Evaluation on Held-Out Test Set (`n = 1,409`)
The selected pipeline was refitted on the **full training set (`n = 5,634`)** and evaluated once on `X_test`.

| Model Configuration | Threshold | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4 LR Baseline (Authoritative) | 0.50 | 0.7984 | 0.6510 | 0.5187 | 0.5774 | 0.8422 | 0.6362 |
| Phase 4 RF Baseline (Authoritative) | 0.50 | 0.7757 | 0.5973 | 0.4759 | 0.5298 | 0.8221 | 0.6098 |
| Refitted Tuned Best @ 0.50 | 0.50 | 0.7566 | 0.5280 | 0.7807 | 0.6300 | 0.8411 | 0.6466 |
| Refitted Tuned Best @ Selected Threshold | 0.60 | 0.7786 | 0.5718 | 0.6604 | 0.6129 | 0.8411 | 0.6466 |

**Confusion Matrices (Held-Out Test Set):**
- **Refitted Tuned Best @ 0.50 (`t=0.50`):** TN=774, FP=261, FN=82, TP=292
- **Refitted Tuned Best @ Selected Threshold (`t=0.60`):** TN=850, FP=185, FN=127, TP=247

## 6. Limitations & Probability Transfer Note
- The threshold was selected on a model trained on `X_dev` (`4,507` rows) and then applied to a model refitted on full `X_train` (`5,634` rows). Because training size and fitted coefficients/probabilities shift slightly on refit, the validation threshold is not guaranteed to generalize identically.
