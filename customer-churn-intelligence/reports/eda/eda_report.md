# Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Total Customers:** 7,043
- **Total Columns:** 21
- **Continuous Numerical Columns (3):** tenure, MonthlyCharges, TotalCharges
- **Categorical / Binary Indicator Columns (16):** gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod
- **Churned Customers (`Yes`):** 1,869 (26.54%)
- **Retained Customers (`No`):** 5,174 (73.46%)
- **Class Imbalance Ratio (No : Yes):** 2.77 : 1

## 2. Data Quality Considerations
- Raw CSV (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) was **not modified**.
- `TotalCharges` was originally stored as `object`/string and contained **11** whitespace-only/empty entries.
- For EDA calculations, whitespace was stripped and blank entries were converted to `NaN` in an analysis-only copy without silent imputation.
- Those 11 rows correspond to customers with `tenure == 0`; they are excluded only from `TotalCharges` numeric summaries/plots.
- `SeniorCitizen` is integer-coded (`0`/`1`) and treated as a binary categorical indicator rather than a continuous variable.
- `customerID` is a unique identifier and excluded from numerical correlation and predictive feature discussions.

## 3. Numerical Feature Analysis
| Feature | Segment | Count | Mean | Std | Min | 25% | Median | 75% | Max | IQR Outliers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tenure` | Overall | 7,043 | 32.37 | 24.56 | 0.0 | 9.0 | 29.0 | 55.0 | 72.0 | 0 |
| `tenure` | Churn=Yes | 1,869 | 17.98 | 19.53 | 1.0 | 2.0 | 10.0 | 29.0 | 72.0 | 23 |
| `tenure` | Churn=No | 5,174 | 37.57 | 24.11 | 0.0 | 15.0 | 38.0 | 61.0 | 72.0 | 0 |
| `MonthlyCharges` | Overall | 7,043 | 64.76 | 30.09 | 18.25 | 35.5 | 70.35 | 89.85 | 118.75 | 0 |
| `MonthlyCharges` | Churn=Yes | 1,869 | 74.44 | 24.67 | 18.85 | 56.15 | 79.65 | 94.2 | 118.35 | 0 |
| `MonthlyCharges` | Churn=No | 5,174 | 61.27 | 31.09 | 18.25 | 25.1 | 64.43 | 88.4 | 118.75 | 0 |
| `TotalCharges` | Overall | 7,032 | 2283.3 | 2266.77 | 18.8 | 401.45 | 1397.47 | 3794.74 | 8684.8 | 0 |
| `TotalCharges` | Churn=Yes | 1,869 | 1531.8 | 1890.82 | 18.85 | 134.5 | 703.55 | 2331.3 | 8684.8 | 109 |
| `TotalCharges` | Churn=No | 5,163 | 2555.34 | 2329.46 | 18.8 | 577.83 | 1683.6 | 4264.12 | 8672.45 | 0 |

> **Outlier Note:** Any values flagged by the 1.5×IQR rule represent valid high-tenure/high-spend customer accounts in telecom billing and should be **retained** (or investigated) rather than deleted.

## 4. Tenure Group Analysis
Bins: `0-12 months` (early tenure), `13-24 months`, `25-48 months`, `49-72+ months`.

| Tenure Group | Customers | Churned | Churn Rate (%) | Retention Rate (%) | Share of Base (%) |
|---|---:|---:|---:|---:|---:|
| 0-12 months | 2,186 | 1,037 | 47.44% | 52.56% | 31.04% |
| 13-24 months | 1,024 | 294 | 28.71% | 71.29% | 14.54% |
| 25-48 months | 1,594 | 325 | 20.39% | 79.61% | 22.63% |
| 49-72+ months | 2,239 | 213 | 9.51% | 90.49% | 31.79% |

## 5. Categorical Feature Churn Rates (Billing, Services & Demographics)
### `Contract`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Month-to-month | 3,875 | 1,655 | 42.71% | 57.29% |
| One year | 1,473 | 166 | 11.27% | 88.73% |
| Two year | 1,695 | 48 | 2.83% | 97.17% |

### `PaperlessBilling`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Yes | 4,171 | 1,400 | 33.57% | 66.43% |
| No | 2,872 | 469 | 16.33% | 83.67% |

### `PaymentMethod`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Electronic check | 2,365 | 1,071 | 45.29% | 54.71% |
| Mailed check | 1,612 | 308 | 19.11% | 80.89% |
| Bank transfer (automatic) | 1,544 | 258 | 16.71% | 83.29% |
| Credit card (automatic) | 1,522 | 232 | 15.24% | 84.76% |

### `PhoneService`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Yes | 6,361 | 1,699 | 26.71% | 73.29% |
| No | 682 | 170 | 24.93% | 75.07% |

### `MultipleLines`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Yes | 2,971 | 850 | 28.61% | 71.39% |
| No | 3,390 | 849 | 25.04% | 74.96% |
| No phone service | 682 | 170 | 24.93% | 75.07% |

### `InternetService`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Fiber optic | 3,096 | 1,297 | 41.89% | 58.11% |
| DSL | 2,421 | 459 | 18.96% | 81.04% |
| No | 1,526 | 113 | 7.40% | 92.60% |

### `OnlineSecurity`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 3,498 | 1,461 | 41.77% | 58.23% |
| Yes | 2,019 | 295 | 14.61% | 85.39% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `OnlineBackup`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 3,088 | 1,233 | 39.93% | 60.07% |
| Yes | 2,429 | 523 | 21.53% | 78.47% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `DeviceProtection`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 3,095 | 1,211 | 39.13% | 60.87% |
| Yes | 2,422 | 545 | 22.50% | 77.50% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `TechSupport`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 3,473 | 1,446 | 41.64% | 58.36% |
| Yes | 2,044 | 310 | 15.17% | 84.83% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `StreamingTV`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 2,810 | 942 | 33.52% | 66.48% |
| Yes | 2,707 | 814 | 30.07% | 69.93% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `StreamingMovies`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 2,785 | 938 | 33.68% | 66.32% |
| Yes | 2,732 | 818 | 29.94% | 70.06% |
| No internet service | 1,526 | 113 | 7.40% | 92.60% |

### `gender`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Female | 3,488 | 939 | 26.92% | 73.08% |
| Male | 3,555 | 930 | 26.16% | 73.84% |

### `SeniorCitizen`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| Yes (1) | 1,142 | 476 | 41.68% | 58.32% |
| No (0) | 5,901 | 1,393 | 23.61% | 76.39% |

### `Partner`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 3,641 | 1,200 | 32.96% | 67.04% |
| Yes | 3,402 | 669 | 19.66% | 80.34% |

### `Dependents`
| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |
|---|---:|---:|---:|---:|
| No | 4,933 | 1,543 | 31.28% | 68.72% |
| Yes | 2,110 | 326 | 15.45% | 84.55% |

## 6. Numerical Correlation Matrix
Computed using Pearson correlation on continuous numerical columns (`tenure`, `MonthlyCharges`, `TotalCharges`) only.

| Feature | tenure | MonthlyCharges | TotalCharges |
|---|---:|---:|---:|
| `tenure` | 1.0000 | 0.2479 | 0.8259 |
| `MonthlyCharges` | 0.2479 | 1.0000 | 0.6511 |
| `TotalCharges` | 0.8259 | 0.6511 | 1.0000 |

> **Limitation:** Pearson correlation captures only linear associations between continuous variables and does not imply causation or measure categorical feature associations.

## 7. Multi-Attribute Segment Insights (Minimum Segment Size n >= 20)
### `contract_by_tenure_group` (Top Segments by Churn Rate)
| Contract | tenure_group | Customers | Churned | Churn Rate (%) |
|---|---|---:|---:|---:|
| Month-to-month | 0-12 months | 1,994 | 1,024 | 51.35% |
| Month-to-month | 13-24 months | 737 | 278 | 37.72% |
| Month-to-month | 25-48 months | 802 | 264 | 32.92% |
| Month-to-month | 49-72+ months | 342 | 89 | 26.02% |
| One year | 49-72+ months | 634 | 82 | 12.93% |
| One year | 25-48 months | 518 | 55 | 10.62% |
| One year | 0-12 months | 124 | 13 | 10.48% |
| One year | 13-24 months | 197 | 16 | 8.12% |

### `contract_by_payment_method` (Top Segments by Churn Rate)
| Contract | PaymentMethod | Customers | Churned | Churn Rate (%) |
|---|---|---:|---:|---:|
| Month-to-month | Electronic check | 1,850 | 994 | 53.73% |
| Month-to-month | Bank transfer (automatic) | 589 | 201 | 34.13% |
| Month-to-month | Credit card (automatic) | 543 | 178 | 32.78% |
| Month-to-month | Mailed check | 893 | 282 | 31.58% |
| One year | Electronic check | 347 | 64 | 18.44% |
| One year | Credit card (automatic) | 398 | 41 | 10.30% |
| One year | Bank transfer (automatic) | 391 | 38 | 9.72% |
| Two year | Electronic check | 168 | 13 | 7.74% |

### `internet_service_by_tech_support` (Top Segments by Churn Rate)
| InternetService | TechSupport | Customers | Churned | Churn Rate (%) |
|---|---|---:|---:|---:|
| Fiber optic | No | 2,230 | 1,101 | 49.37% |
| DSL | No | 1,243 | 345 | 27.76% |
| Fiber optic | Yes | 866 | 196 | 22.63% |
| DSL | Yes | 1,178 | 114 | 9.68% |
| No | No internet service | 1,526 | 113 | 7.40% |
