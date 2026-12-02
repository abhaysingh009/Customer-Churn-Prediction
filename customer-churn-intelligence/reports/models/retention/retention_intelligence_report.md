# Retention Intelligence & Customer Targeting Report — Phase 8

**Model:** `models\optimized\revision_1\best_tuned_model_refit.joblib` (Phase 5 `revision_1`)  
**Evaluation Sample:** Held-out test set (`n = 1,409`, `random_state = 42`)  
**Generated:** 2026-11-27 10:13 UTC

---

## 1. Priority Tier Summary

| Priority Tier | Customers | Share (%) | Total Monthly Charges ($) | Avg Monthly Charges ($) | Avg Pred Prob (%) |
|---|---:|---:|---:|---:|---:|
| Priority 1 - Immediate Outreach | 432 | 30.66% | $32,886.85 | $76.13 | 76.98% |
| Priority 2 - Proactive Nurture | 348 | 24.70% | $24,186.65 | $69.50 | 44.67% |
| Priority 3 - Standard Loyalty | 629 | 44.64% | $33,227.70 | $52.83 | 11.75% |

---

## 2. Recommended Retention Plays (High + Medium Risk Customers)

| Recommended Play | Eligible | Targeted | Suppressed | Share of At-Risk (%) |
|---|---:|---:|---:|---:|
| Contract Upgrade Incentive (1-Yr / 2-Yr Lock-In) | 675 | 675 | 0 | 86.54% |
| Bundle Online Security & Tech Support Add-On | 474 | 474 | 0 | 60.77% |
| Incentivize Autopay / Bank Transfer Switch | 399 | 399 | 0 | 51.15% |
| Early-Tenure Onboarding & 90-Day Check-In | 379 | 379 | 0 | 48.59% |
| Personalized Plan & Bill-Shock Review | 321 | 321 | 0 | 41.15% |
| Add Tech Support Add-On | 109 | 109 | 0 | 13.97% |
| Add Online Security Protection | 101 | 101 | 0 | 12.95% |
| Proactive Account Satisfaction Check-In | 10 | 10 | 0 | 1.28% |

---

## 3. Methodological Note

- Recommendations are deterministic business plays mapped to each customer's Phase 7 risk tier and SHAP-identified drivers (`Contract`, `tenure`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `MonthlyCharges`).
- Low-risk customers receive standard loyalty recognition without unnecessary discount offers.
- Predicted probabilities come from a `class_weight='balanced'` Random Forest (uncalibrated), so targeting priority reflects relative risk ranking rather than guaranteed churn.
