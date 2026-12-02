# Data Audit Report: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## 1. Dataset Summary
- **Dataset File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Rows:** 7,043
- **Columns:** 21
- **Memory Usage:** 1.864 MB (1,954,553 bytes)

## 2. Dataset Dimensions
- Shape: `(7043, 21)`

## 3. Column Inventory & 4. Data Types
| # | Column | Dtype | Unique Values | Missing | Missing % |
|---:|---|---|---:|---:|---:|
| 1 | `customerID` | `str` | 7,043 | 0 | 0.00% |
| 2 | `gender` | `str` | 2 | 0 | 0.00% |
| 3 | `SeniorCitizen` | `int64` | 2 | 0 | 0.00% |
| 4 | `Partner` | `str` | 2 | 0 | 0.00% |
| 5 | `Dependents` | `str` | 2 | 0 | 0.00% |
| 6 | `tenure` | `int64` | 73 | 0 | 0.00% |
| 7 | `PhoneService` | `str` | 2 | 0 | 0.00% |
| 8 | `MultipleLines` | `str` | 3 | 0 | 0.00% |
| 9 | `InternetService` | `str` | 3 | 0 | 0.00% |
| 10 | `OnlineSecurity` | `str` | 3 | 0 | 0.00% |
| 11 | `OnlineBackup` | `str` | 3 | 0 | 0.00% |
| 12 | `DeviceProtection` | `str` | 3 | 0 | 0.00% |
| 13 | `TechSupport` | `str` | 3 | 0 | 0.00% |
| 14 | `StreamingTV` | `str` | 3 | 0 | 0.00% |
| 15 | `StreamingMovies` | `str` | 3 | 0 | 0.00% |
| 16 | `Contract` | `str` | 3 | 0 | 0.00% |
| 17 | `PaperlessBilling` | `str` | 2 | 0 | 0.00% |
| 18 | `PaymentMethod` | `str` | 4 | 0 | 0.00% |
| 19 | `MonthlyCharges` | `float64` | 1,585 | 0 | 0.00% |
| 20 | `TotalCharges` | `str` | 6,531 | 0 | 0.00% |
| 21 | `Churn` | `str` | 2 | 0 | 0.00% |

## 5. Missing-Value Analysis
- No explicit `NaN` / null values detected in any column.

**Whitespace-Only Values (Hidden Missingness):**
- `TotalCharges`: 11 whitespace-only value(s)

## 6. Duplicate Analysis
- **Exact Duplicate Rows:** 0 (0.00%)
- **Duplicate `customerID` Values:** 0

## 7. Numerical Statistics
| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SeniorCitizen` | 7,043 | 0.1621 | 0.3686 | 0 | 0.0 | 0.0 | 0.0 | 1 |
| `tenure` | 7,043 | 32.3711 | 24.5595 | 0 | 9.0 | 29.0 | 55.0 | 72 |
| `MonthlyCharges` | 7,043 | 64.7617 | 30.09 | 18.25 | 35.5 | 70.35 | 89.85 | 118.75 |

## 8. Categorical Statistics
### `customerID` (Unique: 7,043)
- High-cardinality column; showing top 25 entries.
| Category | Count | Percentage |
|---|---:|---:|
| `7590-VHVEG` | 1 | 0.01% |
| `5575-GNVDE` | 1 | 0.01% |
| `3668-QPYBK` | 1 | 0.01% |
| `7795-CFOCW` | 1 | 0.01% |
| `9237-HQITU` | 1 | 0.01% |
| `9305-CDSKC` | 1 | 0.01% |
| `1452-KIOVK` | 1 | 0.01% |
| `6713-OKOMC` | 1 | 0.01% |
| `7892-POOKP` | 1 | 0.01% |
| `6388-TABGU` | 1 | 0.01% |
| `9763-GRSKD` | 1 | 0.01% |
| `7469-LKBCI` | 1 | 0.01% |
| `8091-TTVAX` | 1 | 0.01% |
| `0280-XJGEX` | 1 | 0.01% |
| `5129-JLPIS` | 1 | 0.01% |
| `3655-SNQYZ` | 1 | 0.01% |
| `8191-XWSZG` | 1 | 0.01% |
| `9959-WOFKT` | 1 | 0.01% |
| `4190-MFLUW` | 1 | 0.01% |
| `4183-MYFRB` | 1 | 0.01% |
| `8779-QRDMV` | 1 | 0.01% |
| `1680-VDCWW` | 1 | 0.01% |
| `1066-JKSGK` | 1 | 0.01% |
| `3638-WEABW` | 1 | 0.01% |
| `6322-HRPFA` | 1 | 0.01% |

### `gender` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `Male` | 3,555 | 50.48% |
| `Female` | 3,488 | 49.52% |

### `Partner` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,641 | 51.70% |
| `Yes` | 3,402 | 48.30% |

### `Dependents` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 4,933 | 70.04% |
| `Yes` | 2,110 | 29.96% |

### `PhoneService` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `Yes` | 6,361 | 90.32% |
| `No` | 682 | 9.68% |

### `MultipleLines` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,390 | 48.13% |
| `Yes` | 2,971 | 42.18% |
| `No phone service` | 682 | 9.68% |

### `InternetService` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `Fiber optic` | 3,096 | 43.96% |
| `DSL` | 2,421 | 34.37% |
| `No` | 1,526 | 21.67% |

### `OnlineSecurity` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,498 | 49.67% |
| `Yes` | 2,019 | 28.67% |
| `No internet service` | 1,526 | 21.67% |

### `OnlineBackup` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,088 | 43.84% |
| `Yes` | 2,429 | 34.49% |
| `No internet service` | 1,526 | 21.67% |

### `DeviceProtection` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,095 | 43.94% |
| `Yes` | 2,422 | 34.39% |
| `No internet service` | 1,526 | 21.67% |

### `TechSupport` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 3,473 | 49.31% |
| `Yes` | 2,044 | 29.02% |
| `No internet service` | 1,526 | 21.67% |

### `StreamingTV` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 2,810 | 39.90% |
| `Yes` | 2,707 | 38.44% |
| `No internet service` | 1,526 | 21.67% |

### `StreamingMovies` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 2,785 | 39.54% |
| `Yes` | 2,732 | 38.79% |
| `No internet service` | 1,526 | 21.67% |

### `Contract` (Unique: 3)
| Category | Count | Percentage |
|---|---:|---:|
| `Month-to-month` | 3,875 | 55.02% |
| `Two year` | 1,695 | 24.07% |
| `One year` | 1,473 | 20.91% |

### `PaperlessBilling` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `Yes` | 4,171 | 59.22% |
| `No` | 2,872 | 40.78% |

### `PaymentMethod` (Unique: 4)
| Category | Count | Percentage |
|---|---:|---:|
| `Electronic check` | 2,365 | 33.58% |
| `Mailed check` | 1,612 | 22.89% |
| `Bank transfer (automatic)` | 1,544 | 21.92% |
| `Credit card (automatic)` | 1,522 | 21.61% |

### `TotalCharges` (Unique: 6,531)
- High-cardinality column; showing top 25 entries.
| Category | Count | Percentage |
|---|---:|---:|
| `20.2` | 11 | 0.16% |
| ` ` | 11 | 0.16% |
| `19.75` | 9 | 0.13% |
| `19.9` | 8 | 0.11% |
| `20.05` | 8 | 0.11% |
| `19.65` | 8 | 0.11% |
| `45.3` | 7 | 0.10% |
| `19.55` | 7 | 0.10% |
| `20.15` | 6 | 0.09% |
| `19.45` | 6 | 0.09% |
| `20.25` | 6 | 0.09% |
| `20.45` | 5 | 0.07% |
| `20.3` | 5 | 0.07% |
| `74.7` | 4 | 0.06% |
| `70.6` | 4 | 0.06% |
| `44` | 4 | 0.06% |
| `75.3` | 4 | 0.06% |
| `20.4` | 4 | 0.06% |
| `19.85` | 4 | 0.06% |
| `49.9` | 4 | 0.06% |
| `44.4` | 4 | 0.06% |
| `69.9` | 4 | 0.06% |
| `20.35` | 4 | 0.06% |
| `50.15` | 4 | 0.06% |
| `69.6` | 4 | 0.06% |

### `Churn` (Unique: 2)
| Category | Count | Percentage |
|---|---:|---:|
| `No` | 5,174 | 73.46% |
| `Yes` | 1,869 | 26.54% |

## 9. Target Variable Analysis (`Churn`)
- **Target Column Exists:** True
- **Both Expected Classes (`Yes`, `No`) Present:** True
- **All Values Valid:** True
- **Class Imbalance Detected (<40% minority threshold):** True
- **Majority-to-Minority Ratio:** 2.7683

| Class | Count | Percentage |
|---|---:|---:|
| `No` | 5,174 | 73.46% |
| `Yes` | 1,869 | 26.54% |

## 10. Data Quality Findings & Integrity Checks
- **`customerID` Exists:** True
- **`customerID` Unique:** True
- **Likely ID Columns:** `customerID`
- **Constant Columns:** None
- **Unexpected Columns:** None
- **Missing Expected Columns:** None

**Suspicious Values / Type Notes:**
- `TotalCharges`: 11 whitespace-only value(s); Stored as string/object despite all non-empty values being numeric

## 11. Potential Risks or Concerns
- `TotalCharges` is stored as an `object`/string column and contains whitespace-only values, which will cause numeric conversion errors if not handled during preprocessing.
- Target variable `Churn` is moderately imbalanced; accuracy alone will be misleading, so stratified splitting and metrics such as ROC-AUC, PR-AUC, F1, and recall should be used.
- Identifier column(s) such as `customerID` must be excluded from model training features to prevent memorization/leakage.
- `SeniorCitizen` is encoded as integer `0`/`1`; treat it as a binary categorical indicator during EDA and preprocessing.

## 12. Recommendations for the Next Phase
1. **Exploratory Data Analysis (Phase 2):** Analyze churn rates across contract types, tenure, monthly/total charges, and service subscriptions.
2. **Preprocessing (Future Phase):** Coerce `TotalCharges` to numeric, investigate and handle missing values cleanly, exclude `customerID` from modeling features, and apply stratified train/test splitting.
3. **Evaluation Strategy:** Use stratified cross-validation and track recall, precision, F1-score, and ROC-AUC due to class imbalance.
