# Customer Churn Prediction & Retention Intelligence System

**An end-to-end machine learning platform that predicts telecom customer churn, explains *why* with SHAP, segments customers into risk tiers, and recommends targeted retention actions.**

**Built with:** Python · scikit-learn · SHAP · FastAPI · React · TypeScript · Tailwind CSS



---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Team](#team)
3. [Key Results](#key-results)
4. [Features](#features)
5. [System Architecture](#system-architecture)
6. [Tech Stack](#tech-stack)
7. [Dataset](#dataset)
8. [Machine Learning Pipeline](#machine-learning-pipeline)
9. [Explainability (SHAP)](#explainability-shap)
10. [Risk Stratification & Retention Intelligence](#risk-stratification--retention-intelligence)
11. [API Reference](#api-reference)
12. [Project Structure](#project-structure)
13. [Getting Started](#getting-started)
14. [Testing](#testing)
15. [Limitations](#limitations)
16. [Acknowledgements](#acknowledgements)

---

## Project Overview

Customer churn directly erodes recurring subscription revenue. This project helps a telecom business answer four questions:

- **Who** is likely to leave? (churn prediction)
- **Why** is the model flagging them? (SHAP explainability)
- **How urgent** is each case? (Low / Medium / High risk tiers)
- **What** should we do about it? (rule-based retention plays with priority tiers)

The project began as a structured Python ML pipeline with a 9-page Streamlit dashboard and was then migrated into a decoupled, decoupled web architecture: a **FastAPI** REST backend that reuses the same trained model artifacts, paired with a **React + TypeScript** single-page application. The original Streamlit app (`app.py`) is preserved alongside the new stack.

## Team

| # | Member |
|---|--------|
| 1 | **Abhay Pratap Singh** |
| 2 | **Mohit Raj Kashyap** |
| 3 | **Divyanshu Agrawal** |

## Key Results

Evaluated once on a held-out, stratified 20% test set (n = 1,409, `random_state=42`).

| Metric | Value |
|---|---|
| Final model | Random Forest (`n_estimators=100`, `max_depth=10`, `min_samples_leaf=5`, `class_weight='balanced'`) |
| Decision threshold | **0.60** (selected on a separate validation split, not the test set) |
| ROC-AUC | **0.8411** |
| PR-AUC | 0.6466 |
| F1 score | **0.6129** |
| Precision / Recall | 0.5718 / 0.6604 |
| Accuracy | 0.7786 |

**Risk tiers separate customers cleanly** on the held-out test set. Actual churn rises steadily with predicted tier:

| Risk Tier | Rule (model score) | Customers | Actual Churn Rate |
|---|---|---|---|
| Low | < 0.30 | 629 | 5.56% |
| Medium | 0.30 to < 0.60 | 348 | 26.44% |
| High | ≥ 0.60 | 432 | 57.18% |

## Features

The web app has nine pages, each backed by its own API router:

| Page | Route | What it does |
|---|---|---|
| **Dashboard** | `/` | Executive KPIs, churn and risk distributions, top SHAP drivers |
| **Data Overview** | `/data-overview` | Dataset shape, schema, data-quality alerts, sample rows |
| **EDA** | `/eda` | Interactive churn breakdowns by category or numeric feature, segments, correlations |
| **Model Comparison** | `/models` | Baseline vs. tuned vs. final model metrics, threshold trade-off curve, confusion matrices |
| **Customer Predictions** | `/predictions` | Enter a 19-field customer profile and get a live score, risk tier, SHAP explanation, and retention plan |
| **Churn Insights** | `/insights` | Synthesized view of EDA, SHAP, and risk-tier patterns |
| **Explainability** | `/explainability` | Global SHAP importance and per-customer SHAP for any test customer (index 0–1408) |
| **Risk Stratification** | `/risk` | Server-side filtered, sorted, paginated risk table with full-scope CSV export |
| **Retention Intelligence** | `/retention` | Priority tiers, recommended plays, billing exposure, filterable targeting list with CSV export |

## System Architecture

Three layers keep ML logic, API contracts, and UI rendering independent:

```
┌──────────────────────────────────────────────────────────────┐
│  React + TypeScript Frontend  (frontend/)                    │
│  Vite · Tailwind CSS · React Router · Recharts               │
└──────────────────────────┬───────────────────────────────────┘
                           │  HTTP + JSON / CSV streaming
┌──────────────────────────▼───────────────────────────────────┐
│  FastAPI Backend  (backend/)                                 │
│  9 routers · Pydantic schemas · cached model loader          │
└──────────────────────────┬───────────────────────────────────┘
                           │  imports
┌──────────────────────────▼───────────────────────────────────┐
│  Core ML & Domain Layer  (src/, scripts/, models/, reports/) │
│  Cleaning · Feature engineering · Training · SHAP · Risk ·   │
│  Retention rules                                             │
└──────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Layer | Technologies |
|---|---|
| **ML / Data** | Python, pandas, NumPy, scikit-learn, SHAP |
| **Backend** | FastAPI, Uvicorn, Pydantic |
| **Frontend** | React 18, TypeScript, Vite 6, Tailwind CSS 3, React Router 7, Recharts, Lucide React |
| **Legacy UI** | Streamlit, Plotly, Matplotlib, Seaborn |
| **Testing** | Python `unittest`, FastAPI `TestClient`, `tsc --noEmit` |

## Dataset

- **Source:** IBM Telco Customer Churn dataset (see [`data/DATASET_SOURCE.md`](data/DATASET_SOURCE.md) for provenance and license notes)
- **Size:** 7,043 customers × 21 columns (ID + 19 features + `Churn` target)
- **Class balance:** 1,869 churned (26.54%) vs. 5,174 retained (73.46%)
- **Data quality:** 11 whitespace-only values in `TotalCharges` are coerced to `NaN` and imputed inside the preprocessing pipeline. The raw CSV is never modified. There are no duplicate rows.

## Machine Learning Pipeline

1. **Audit:** schema, duplicate, and whitespace checks (`src/data/audit.py`)
2. **EDA:** churn patterns by contract, tenure, internet service, payment method, and more (`src/visualization/eda.py`)
3. **Preprocessing:** leakage-free stratified 80/20 split with scikit-learn pipelines
4. **Feature engineering** (`src/features/engineering.py`):
   - `service_count`: number of active subscribed services (0–9), a proxy for bundle depth and stickiness
   - `tenure_group`: `0-12m`, `13-24m`, `25-48m`, `49-72+m` (churn is 47.4% in the first year vs. 9.5% for 49+ months)
5. **Baselines:** Dummy, Logistic Regression, Decision Tree, Random Forest
6. **Optimization:** class-weight comparison and 5-fold stratified CV hyperparameter tuning
7. **Threshold selection (`revision_1`):** the decision threshold is chosen on a dedicated validation subset carved from the training data, so the test set is used only once for final evaluation
8. **Explainability, risk stratification, and retention rules** (see below)

**Model comparison (held-out test set):**

| Model | Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.50 | 0.6510 | 0.5187 | 0.5774 | 0.8422 |
| Random Forest (baseline) | 0.50 | 0.5973 | 0.4759 | 0.5298 | 0.8221 |
| Decision Tree (baseline) | 0.50 | 0.4842 | 0.4920 | 0.4881 | 0.6511 |
| Tuned Random Forest | 0.50 | 0.5280 | 0.7807 | 0.6300 | 0.8411 |
| **Tuned Random Forest (final)** | **0.60** | **0.5718** | **0.6604** | **0.6129** | **0.8411** |

The tuned Random Forest trades a little accuracy for much higher recall, which is the right trade-off when missing a churner costs more than a false alarm.

## Explainability (SHAP)

Explanations use SHAP `TreeExplainer` on the probability scale. Global importance is computed on a 500-row sample; individual explanations break one customer's score into factors pushing it up or down.

| Rank | Feature | Mean \|SHAP\| | Effect |
|---|---|---|---|
| 1 | Contract: Month-to-month | 0.0672 | Raises churn risk |
| 2 | Internet Service: Fiber optic | 0.0453 | Raises churn risk |
| 3 | Tenure (months) | 0.0427 | Longer tenure lowers risk |
| 4 | Contract: Two year | 0.0334 | Lowers churn risk |
| 5 | Online Security: No | 0.0326 | Raises churn risk |

## Risk Stratification & Retention Intelligence

Every customer is assigned a **risk tier** and a **priority tier**, then mapped to retention plays based on their attributes and SHAP-identified drivers.

| Priority | Risk Tier | Customers | Monthly Billing Exposure |
|---|---|---|---|
| Priority 1: Immediate Outreach | High | 432 | $32,886.85 |
| Priority 2: Proactive Nurture | Medium | 348 | $24,186.65 |
| Priority 3: Standard Loyalty | Low | 629 | $33,227.70 |

**Example retention plays** (across 780 at-risk test customers): contract upgrade incentives (86.5%), online security and tech support bundles (60.8%), autopay switch incentives (51.2%), early-tenure onboarding and 90-day check-ins (48.6%), and personalized plan or bill-shock reviews (41.2%).

## API Reference

Interactive docs are available at `http://127.0.0.1:8000/docs` once the backend is running.

| Method | Endpoint | Purpose |
|---|---|---|
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend health check |
| GET | `/api/dashboard/overview` | Executive KPIs and top drivers |
| GET | `/api/data/overview` | Dataset schema and quality summary |
| GET | `/api/eda/overview` | EDA overview and supported columns |
| GET | `/api/eda/category` | Churn breakdown for a categorical feature |
| GET | `/api/eda/numeric` | Summary statistics and numeric distributions |
| GET | `/api/eda/segments` | Contract and internet-service segments |
| GET | `/api/models/comparison` | Model metrics and threshold comparisons |
| GET | `/api/insights` | Combined churn insights |
| POST | `/api/predict/single` | Score one customer |
| POST | `/api/predict/explain` | Score one customer with top-10 SHAP contributions |
| POST | `/api/predict/full` | Score, risk tier, SHAP, and retention plays |
| GET | `/api/explainability/global` | Global SHAP importance |
| GET | `/api/explainability/test-customer/{customer_index}` | Individual SHAP for a held-out test customer (0–1408) |
| GET | `/api/risk/overview` | Risk summary and tier statistics |
| GET | `/api/risk/customers` | Filtered, paginated risk table |
| GET | `/api/risk/export` | Risk CSV export |
| GET | `/api/retention/overview` | Retention summary and priority/action statistics |
| GET | `/api/retention/customers` | Filtered, paginated retention targeting list |
| GET | `/api/retention/export` | Retention CSV export |

The backend registers **20 API paths: 17 GET and 3 POST**, including the health endpoint.

## Project Structure

```text
customer-churn-intelligence/
├── app.py                  # Original 9-page Streamlit application (preserved)
├── requirements.txt        # Python dependencies
├── backend/                # FastAPI app
│   ├── main.py             # App entry point, CORS, health route
│   ├── config.py           # Paths and settings
│   ├── model_loader.py     # Cached model + threshold loading
│   ├── routers/            # dashboard, data_overview, eda, models, insights,
│   │                       # prediction, explainability, risk, retention
│   ├── schemas/            # Pydantic request/response models
│   └── services/           # Risk and retention business logic
├── frontend/               # React + TypeScript + Vite + Tailwind app
│   └── src/                # app, components, hooks, pages, services, types, utils
├── src/                    # Core ML: data, features, preprocessing, models,
│                           # evaluation, visualization
├── scripts/                # Offline pipeline scripts (run_*.py)
├── models/                 # Saved .joblib pipelines and threshold metadata
├── data/                   # Raw Telco CSV and audit outputs
├── reports/                # EDA, model, SHAP, and retention reports and charts
└── tests/                  # Unit and API integration tests
```

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 20+

### 1. Clone and set up Python

```bash
git clone <your-repo-url>
cd customer-churn-intelligence

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Start the FastAPI backend (port 8000)

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Start the React frontend (port 5173)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Optionally copy `frontend/.env.example` to `frontend/.env` to change the API address (default `VITE_API_BASE_URL=http://127.0.0.1:8000`).

**Model artifact compatibility:** The included trained `.joblib` artifacts were serialized with scikit-learn 1.9.1. Install that version when using the supplied artifacts; loading them with a different scikit-learn version can produce compatibility warnings or unpredictable behavior.

Open **http://localhost:5173** in your browser.

### Optional: run the original Streamlit app

```bash
streamlit run app.py
```

### Optional: regenerate the ML artifacts

Pre-trained models and reports are included. To rebuild them from scratch, run the scripts in order:

```bash
python scripts/inspect_dataset.py
python scripts/run_eda.py
python scripts/run_preprocessing.py
python scripts/run_baseline.py
python scripts/run_optimization.py
python scripts/run_optimization_revision.py
python scripts/run_shap.py
python scripts/run_risk_stratification.py
python scripts/run_retention.py
```

## Testing

```bash
# Backend, ML, and API tests
python -m unittest discover -s tests -v

# Frontend type-check and production build
cd frontend
npm run typecheck
npm run build
```

The Python test suite contains 128 unit and API integration tests. It covers the ML pipeline, prediction parity, explainability, risk and retention APIs, filtering, CSV exports, CORS, and error handling. Run the frontend type-check and production build commands above after installing the frontend dependencies.

## Limitations

- **Uncalibrated probabilities:** because the model uses `class_weight='balanced'`, scores are for relative risk ranking and tiering, not exact churn probabilities.
- **Billing exposure is not revenue loss:** the dollar figures show current monthly charges of flagged customers, not guaranteed losses or projected savings.
- **Retention plays are heuristic:** they are rule-based mappings, not proven causal interventions.
- **SHAP shows association, not causation:** it explains what the model learned, not why customers actually leave.
- **Generalization:** performance on future or different customer populations may differ from the held-out results.
- **Deployment readiness:** this is an academic/demo project; security hardening, authentication, monitoring, load testing, and deployment configuration would be needed before production use.

## Acknowledgements

- Dataset: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache 2.0 repository; see `data/DATASET_SOURCE.md` for usage notes).
- Built with scikit-learn, SHAP, FastAPI, React, and Recharts.

---


**Developed by Abhay Pratap Singh · Mohit Raj Kashyap · Divyanshu Agrawal**