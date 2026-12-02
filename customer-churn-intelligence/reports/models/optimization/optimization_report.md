# Phase 5: Model Improvement, Tuning & Threshold Analysis Report

## 1. Experiment Design & Leakage Prevention
- **Training Set Only:** All class-weight comparisons, 5-fold `StratifiedKFold(shuffle=True, random_state=42)` GridSearchCV tuning, and out-of-fold (OOF) threshold analysis were executed strictly on the 80% training split (`n = 5,634`).
- **Held-Out Test Set (`n = 1,409`):** Evaluated **once** at the end after model and threshold selection.
- **Pipeline Isolation:** Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fitted inside each CV fold.
- **Total Experiment Runtime:** 71.99 seconds.

## 2. Experiment A — Class Imbalance Handling (`class_weight='balanced'`)
| Model Family | Class Weight | CV Precision | CV Recall | CV F1 (± std) | CV ROC-AUC | CV PR-AUC | OOF FP | OOF FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Standard (None) | 0.6662 | 0.5344 | 0.5924 (±0.0232) | 0.8465 | 0.6651 | 401 | 696 |
| Logistic Regression | Balanced | 0.5179 | 0.7967 | 0.6275 (±0.0203) | 0.8463 | 0.6642 | 1109 | 304 |
| Decision Tree | Standard (None) | 0.5001 | 0.5003 | 0.4997 (±0.0190) | 0.6600 | 0.3834 | 749 | 747 |
| Decision Tree | Balanced | 0.5169 | 0.5084 | 0.5125 (±0.0262) | 0.6686 | 0.3946 | 710 | 735 |
| Random Forest | Standard (None) | 0.6309 | 0.4729 | 0.5404 (±0.0241) | 0.8206 | 0.6109 | 415 | 788 |
| Random Forest | Balanced | 0.5681 | 0.6361 | 0.6000 (±0.0209) | 0.8252 | 0.6104 | 723 | 544 |

## 3. Experiment B — Hyperparameter Tuning (5-Fold Training CV, Primary Metric: F1)
| Model | Best Params | CV F1 (± std) | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | Candidates | Fit Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `{"C": 0.01, "class_weight": "balanced"}` | 0.6296 (±0.0205) | 0.7880 | 0.5244 | 0.8456 | 0.6626 | 10 | 5.96 |
| Random Forest | `{"n_estimators": 100, "min_samples_leaf": 5, "max_depth": 10, "class_weight": "balanced"}` | 0.6289 (±0.0187) | 0.7686 | 0.5324 | 0.8455 | 0.6585 | 16 | 26.97 |
| Decision Tree | `{"class_weight": "balanced", "max_depth": 3, "min_samples_leaf": 1, "min_samples_split": 2}` | 0.6194 (±0.0182) | 0.7759 | 0.5162 | 0.8151 | 0.5580 | 90 | 24.05 |

- **Selected Best Tuned Model (Highest Mean CV F1):** `Logistic Regression`

## 4. Experiment C — Decision Threshold Analysis (Training OOF Predictions)
- **Method:** 5-fold StratifiedKFold out-of-fold (OOF) probability predictions on X_train only.
- **Limitation:** Using OOF predictions from the same 5-fold CV framework used for tuning can slightly optimistically align threshold selection with the training folds; generalization is checked on the held-out test set.
- **Best OOF F1 Threshold:** `0.55` (F1 = 0.6379, Recall = 0.7505, Precision = 0.5546)
- **Reference Threshold `0.50`:** F1 = 0.6296, Recall = 0.7880, Precision = 0.5243
- **Threshold for >= 60% Recall:** `0.65` (Recall = 0.6261, Precision = 0.6146, F1 = 0.6203)
- **Threshold for >= 70% Recall:** `0.55` (Recall = 0.7505, Precision = 0.5546, F1 = 0.6379)
- **Threshold for >= 80% Recall:** `0.45` (Recall = 0.8214, Precision = 0.5006, F1 = 0.6221)

## 5. Final Held-Out Test Set Evaluation (n = 1,409)
Threshold-dependent metrics (`Accuracy`, `Precision`, `Recall`, `F1`) change with the decision cutoff, whereas ranking metrics (`ROC-AUC`, `PR-AUC`) are invariant to the decision threshold.

| Model Configuration | Threshold | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4 LR Baseline @ 0.50 | 0.50 | 0.7984 | 0.6510 | 0.5187 | 0.5774 | 0.8422 | 0.6362 |
| Phase 4 RF Baseline @ 0.50 | 0.50 | 0.7736 | 0.5902 | 0.4813 | 0.5302 | 0.8221 | 0.6098 |
| Tuned Best @ 0.50 | 0.50 | 0.7410 | 0.5078 | 0.7834 | 0.6162 | 0.8401 | 0.6302 |
| Tuned Best @ Selected Threshold | 0.55 | 0.7587 | 0.5328 | 0.7380 | 0.6188 | 0.8401 | 0.6302 |

## 6. Held-Out Confusion Matrices
- **Phase 4 LR Baseline @ 0.50 (`t=0.50`):** TN=931, FP=104, FN=180, TP=194
- **Phase 4 RF Baseline @ 0.50 (`t=0.50`):** TN=910, FP=125, FN=194, TP=180
- **Tuned Best @ 0.50 (`t=0.50`):** TN=751, FP=284, FN=81, TP=293
- **Tuned Best @ Selected Threshold (`t=0.55`):** TN=793, FP=242, FN=98, TP=276

## 7. Limitations & Next Steps
- No statistical significance test was run between Phase 4 and Phase 5 configurations.
- Next phase: Model explainability (SHAP global/local feature attributions) and customer risk stratification.
