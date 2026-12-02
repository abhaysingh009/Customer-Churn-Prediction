# Customer Risk Stratification Report — Phase 7

**Model:** `models\optimized\revision_1\best_tuned_model_refit.joblib` (Phase 5 `revision_1` Random Forest)  
**Evaluation Sample:** Held-out stratified test set (`n = 1,409`, `random_state = 42`)  
**Generated:** 2026-11-27 10:04 UTC

---

## 1. Risk Segmentation Rules

| Risk Segment | Probability Range | Rule Basis |
|---|---|---|
| Low Risk | `0.00` – `0.2999` (`< 0.30`) | Initial business rule |
| Medium Risk | `0.30` – `0.5999` (`[0.30, 0.60)`) | Intermediate watch band |
| High Risk | `0.60` – `1.0000` (`>= 0.60`) | Aligned with Phase 5 selected threshold (`0.60`) |

> **Methodological Note:** Risk boundaries were not optimized on the test set. Predicted risk reflects model-estimated churn probability, not certainty that a customer will churn.

---

## 2. Held-Out Test Set Risk Distribution

| Risk Level | Customers | Share (%) | Avg Pred Prob (%) | Actual Churn Rate (%) | Avg Monthly Charges ($) | Avg Tenure (Months) |
|---|---:|---:|---:|---:|---:|---:|
| Low Risk | 629 | 44.64% | 11.75% | 5.56% | $52.83 | 46.6 |
| Medium Risk | 348 | 24.70% | 44.67% | 26.44% | $69.50 | 28.7 |
| High Risk | 432 | 30.66% | 76.98% | 57.18% | $76.13 | 13.1 |

---

## 3. Key Observations

- **Risk ranking & separation:** Retrospective observed churn rates in the held-out test set rise monotonically from **5.56%** (Low Risk) to **26.44%** (Medium Risk) to **57.18%** (High Risk).
- **Tenure & billing contrast:** High-risk customers average **13.1 months** tenure and **\$76.13** monthly charges, compared with **46.6 months** and **\$52.83** for Low Risk.

---

## 4. Probability Calibration Limitation

- **Observed overestimation:** On the held-out test set, the overall average predicted churn probability is **39.88%** compared with the actual churn rate of **26.54%**. In the High Risk segment, the average predicted probability is **76.98%** versus a retrospective observed churn rate of **57.18%**.
- **Cause:** The Phase 5 `revision_1` Random Forest uses `class_weight='balanced'`, which reweights minority-class errors during training and shifts raw predicted probabilities upward toward `0.50`.
- **Risk ranking vs. probability calibration:** These scores provide reliable **relative risk ranking and segment separation**, not calibrated absolute probabilities. Predicted scores should not be interpreted as guaranteed churn likelihoods.
- **Retrospective evaluation:** Observed segment churn rates reported above are retrospective outcomes from the held-out test set (`n = 1,409`), not prospective guarantees.
