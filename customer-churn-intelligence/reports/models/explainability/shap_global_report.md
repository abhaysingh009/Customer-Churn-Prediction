# SHAP Global Explainability Report — Phase 6

**Model:** `models\optimized\revision_1\best_tuned_model_refit.joblib`  
**SHAP version:** `0.54.1`  
**Sample size (background):** 500  
**Random state:** 42  
**Positive class explained:** Churn = Yes (class index 1)  
**Output scale:** Predicted churn probability (`TreeExplainer` raw probability output)  
**Base value (expected probability for Churn=Yes):** 0.5003  
**Generated:** 2026-11-27 09:57 UTC

---

## Top 10 Features by Mean |SHAP Value|

| Rank | Feature | Mean \|SHAP\| | Direction |
|------|---------|--------------|-----------|
| 1 | Contract Type: Month-to-month | 0.0672 | Higher value increases churn risk |
| 2 | Internet Service: Fiber optic | 0.0453 | Higher value increases churn risk |
| 3 | Tenure (months) | 0.0427 | Higher value decreases churn risk |
| 4 | Contract Type: Two year | 0.0334 | Higher value decreases churn risk |
| 5 | Online Security: No | 0.0326 | Higher value increases churn risk |
| 6 | Tech Support: No | 0.0296 | Higher value increases churn risk |
| 7 | Payment Method: Electronic check | 0.0274 | Higher value increases churn risk |
| 8 | Total Charges ($) | 0.0242 | Higher value decreases churn risk |
| 9 | Tenure Group: 0-12m | 0.0210 | Higher value increases churn risk |
| 10 | Monthly Charges ($) | 0.0209 | Higher value increases churn risk |

---

## Interpretation Summary

SHAP (SHapley Additive exPlanations) values quantify each feature's marginal contribution to shifting the model output from the base value toward the final predicted churn probability for a given customer.

Key findings:
- **Contract Type: Month-to-month** (mean|SHAP|=0.0672): Higher value increases churn risk.
- **Internet Service: Fiber optic** (mean|SHAP|=0.0453): Higher value increases churn risk.
- **Tenure (months)** (mean|SHAP|=0.0427): Higher value decreases churn risk.

> **Disclaimer:** SHAP values explain model outputs, not causal behavior. Correlations observed here reflect patterns in historical data and do not imply that changing a feature value will deterministically change churn.
