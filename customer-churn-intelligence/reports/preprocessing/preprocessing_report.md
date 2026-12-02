# Phase 3: Data Preprocessing & Feature Engineering Report

## 1. Cleaning Summary
- **Rows Before Cleaning:** 7,043
- **Rows After Cleaning:** 7,043 (Dropped: 0)
- **Drop Reason:** None (all records retained; TotalCharges NaNs handled by pipeline imputer).
- **Columns Before / After Cleaning:** 21 / 21
- **Missing Values Before Cleaning:** None (explicit NaN)
- **Missing Values After Cleaning:** {'TotalCharges': 11}
- **Invalid / Special Values Detected:** `{'TotalCharges_blank_strings': 11, 'TotalCharges_blank_with_tenure_zero': 11}`

**Transformations Applied:**
- Stripped leading/trailing whitespace from string columns.
- Converted TotalCharges from string to float64 (11 blank entries coerced to NaN; 11 have tenure == 0).

## 2. Target Mapping & Metadata Separation
- **Target Mapping:** `{'No': 0, 'Yes': 1}`
- **`customerID` Handling:** Extracted separately for train/test record alignment; excluded from `X` and all preprocessing transformers.

## 3. Feature Lists
- **Continuous Numerical Features (4):** `tenure`, `MonthlyCharges`, `TotalCharges`, `service_count`
- **Binary Indicator Features (1):** `SeniorCitizen` (retained as 0/1 without scaling)
- **Categorical Features (16):** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `tenure_group`

## 4. Train / Test Split Information
- **Test Size:** 20%
- **Random Seed:** `42`
- **Stratified on Target (`Churn`):** Yes
- **Train Set:** 5,634 rows (No=0: 4,139, Yes=1: 1,495, Churn Rate: 26.54%)
- **Test Set:** 1,409 rows (No=0: 1,035, Yes=1: 374, Churn Rate: 26.54%)

## 5. Preprocessing Pipeline Steps
- **Leakage Prevention:** Train/test split performed **before** fitting any imputer, encoder, or scaler. Pipeline fitted on `X_train` only.
- **Numerical Pipeline:** `SimpleImputer(strategy='median')` → `StandardScaler()`
- **Binary Pipeline (`SeniorCitizen`):** `SimpleImputer(strategy='most_frequent')` (unscaled 0/1)
- **Categorical Pipeline:** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
- **Transformed Train Shape:** `[5634, 50]`
- **Transformed Test Shape:** `[1409, 50]`
- **Missing Values in Transformed Train / Test:** 0 / 0
- **Output Feature Count:** 50

## 6. Feature Engineering Decisions
| Feature | Status | Definition | Rationale | Limitations |
|---|---|---|---|---|
| `service_count` | Implemented | Integer count (0-9) of active services: sum of 'Yes' across PhoneService, MultipleLines, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, plus 1 if InternetService != 'No'. | Summarizes overall service bundle depth and product stickiness in a single interpretable numerical feature without causing zero-division issues. | Treats all services with equal weight and assumes standard Telco service column names; missing optional service columns are safely skipped. |
| `tenure_group` | Implemented | Categorical tenure band: '0-12m' (0<=tenure<=12), '13-24m' (13-24), '25-48m' (25-48), '49-72+m' (>48). | Phase 2 EDA showed non-linear churn decay across tenure (47.44% in 0-12m vs 9.51% in 49-72+m). Binning helps linear models capture this step-down. | Discretizes continuous tenure; boundary choices are domain-driven and may be redundant for tree-based models. |
| `avg_charges_per_tenure` | Deferred (Candidate) | TotalCharges / tenure (fallback to MonthlyCharges when tenure == 0). | Could approximate historical average monthly spend vs current MonthlyCharges. | Strongly collinear with MonthlyCharges (TotalCharges ≈ tenure * MonthlyCharges) and requires special-case handling for tenure == 0. Deferred to Phase 4/5 ablation. |
| `is_new_customer` | Deferred (Candidate) | Binary indicator for tenure <= 12 months. | Flags high-risk early-tenure customers. | Redundant with the '0-12m' category in tenure_group. |

## 7. Limitations & Warnings
- All 11 `TotalCharges` whitespace-only records correspond to `tenure == 0` accounts (`Churn == No`); median imputation inside `X_train` avoids pre-split leakage while handling any future unseen missingness.
- `StandardScaler` is applied to numerical features by default so the shared pipeline supports linear, margin-based, and neural models; tree-based models are invariant to monotonic feature scaling.
- No ML models were trained and no fitted pipeline artifact was saved in Phase 3.
