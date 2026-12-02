# Phase 4: Baseline Machine Learning Evaluation Report

## 1. Project & Dataset Overview
- **Dataset:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Positive Class:** `Churn = Yes` (`1`)
- **Split:** 80% Train / 20% Test, stratified on `Churn`, `random_state=42`
- **Train Set:** 5,634 rows (No=0: 4,139, Yes=1: 1,495, Churn Rate: 26.54%)
- **Test Set:** 1,409 rows (No=0: 1,035, Yes=1: 374, Churn Rate: 26.54%)

## 2. Baseline Models
- **Dummy Classifier (`most_frequent`):** Reference baseline; always predicts `No (0)`.
- **Logistic Regression (`max_iter=1000`):** Linear baseline with standard class weighting.
- **Decision Tree:** Default single-tree baseline (`random_state=42`).
- **Random Forest (`n_estimators=100`):** Bagged ensemble baseline (`random_state=42`).

## 3. Model Comparison Table (Held-Out Test Set)
| Model | Reference | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | No | 0.7984 | 0.6510 | 0.5187 | 0.5774 | 0.8422 | 0.6362 |
| Random Forest | No | 0.7757 | 0.5973 | 0.4759 | 0.5298 | 0.8221 | 0.6098 |
| Decision Tree | No | 0.7260 | 0.4842 | 0.4920 | 0.4881 | 0.6511 | 0.3731 |
| Dummy Classifier | Yes | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |

## 4. Confusion Matrices (Test Set, n = 1,409)
- **Dummy Classifier:** TN=1035, FP=0, FN=374, TP=0 (Detected 0/374 churners)
- **Logistic Regression:** TN=931, FP=104, FN=180, TP=194 (Detected 194/374 churners)
- **Decision Tree:** TN=839, FP=196, FN=190, TP=184 (Detected 184/374 churners)
- **Random Forest:** TN=915, FP=120, FN=196, TP=178 (Detected 178/374 churners)

## 5. Key Findings
- **Highest Churn Recall & Most Churners Detected:** `Logistic Regression` (Recall = 0.5187, F1 = 0.5774).
- **Best F1-Score:** `Logistic Regression` (F1 = 0.5774).
- **Best ROC-AUC:** `Logistic Regression` (ROC-AUC = 0.8422).
- **Why Accuracy Is Misleading:** The Dummy Classifier achieves **0.7346** accuracy simply by predicting `No` for every customer, resulting in **0.0000 recall** and **0.0000 F1** for the churn class (`Yes`).
- **Precision–Recall Trade-off:** Models with higher recall catch more actual churners (fewer false negatives) at the cost of some false positives, whereas conservative thresholds/models yield higher precision but miss more churning customers.

## 6. Limitations & Next Steps
- These are untuned baseline models with default class weights and standard `0.50` decision thresholds.
- Next phase: Class-imbalance handling experiments, hyperparameter tuning via cross-validation, threshold analysis, and SHAP explainability.
