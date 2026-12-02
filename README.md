# Customer Churn Prediction & Retention Intelligence System

**Applied Predictive Analysis Project**

An end-to-end machine learning project that analyzes telecom customer data, predicts churn, explains predictions using SHAP, and identifies customers for targeted retention actions.

**Primary focus:** Dataset analysis · Exploratory Data Analysis · Feature Engineering · Classification Algorithms · Model Evaluation · Explainable AI

**Technologies:** Python, pandas, NumPy, scikit-learn, SHAP, FastAPI, React, TypeScript

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Data Exploration and Preprocessing](#data-exploration-and-preprocessing)
4. [Feature Engineering](#feature-engineering)
5. [Machine Learning Algorithms](#machine-learning-algorithms)
6. [Model Evaluation](#model-evaluation)
7. [Explainable AI with SHAP](#explainable-ai-with-shap)
8. [Risk Stratification and Retention](#risk-stratification-and-retention)
9. [Application](#application)
10. [Team Members](#team-members)
11. [Getting Started](#getting-started)
12. [Limitations](#limitations)

---

## Project Overview

Customer churn occurs when customers stop using a company's products or services. The objective of this Applied Predictive Analysis project is to use historical telecom customer data to identify patterns associated with churn and build a model that predicts which customers are more likely to leave.

The project follows a complete predictive analytics workflow:
- Understand and explore the dataset.
- Clean and preprocess the data.
- Engineer useful predictive features.
- Train and compare classification algorithms.
- Tune and evaluate a final model on unseen data.
- Interpret predictions using SHAP.
- Group customers by churn risk and suggest rule-based retention actions.

## Dataset

**Dataset:** IBM Telco Customer Churn  
**Source:** [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

The dataset contains telecom customer demographics, subscribed services, account information, and the target variable indicating whether a customer churned.

| Property | Value |
|---|---:|
| Customer records | 7,043 |
| Raw columns | 21 |
| Customer ID | 1 |
| Input features | 19 |
| Target variable | `Churn` |
| Churned (`Yes`) | 1,869 (26.54%) |
| Retained (`No`) | 5,174 (73.46%) |
| Duplicate rows | 0 |
| Whitespace-only `TotalCharges` values | 11 |

### Target variable and class distribution

`Churn` is the binary target: `Yes` represents a customer who left, while `No` represents a retained customer. The target is imbalanced, with 26.54% churned customers and 73.46% retained customers. This imbalance is considered during model training and evaluation.

### Data quality

The 11 whitespace-only values in `TotalCharges` are converted to missing values and handled inside the preprocessing pipeline. The raw CSV is not modified.

## Data Exploration and Preprocessing

Exploratory Data Analysis (EDA) is used to investigate churn patterns across customer attributes, including:
- Contract type and payment method.
- Tenure and tenure groups.
- Internet service and subscribed add-ons.
- Numerical feature distributions.
- Customer segments and feature correlations.

The data preparation workflow uses a stratified 80/20 train-test split with `random_state=42`, resulting in 5,634 training records and 1,409 held-out test records. Preprocessing is performed through scikit-learn pipelines. The test set is kept separate from model tuning and threshold selection.

## Feature Engineering

Two additional features are created:

| Feature | Description |
|---|---|
| `service_count` | Counts active subscribed services (0–9), representing the depth of a customer's service bundle. |
| `tenure_group` | Groups tenure into `0-12m`, `13-24m`, `25-48m`, and `49-72+m`. |

The dataset shows a tenure-related churn pattern: churn is approximately 47.4% among customers in their first year, compared with approximately 9.5% among customers with 49 or more months of tenure.

## Machine Learning Algorithms

The project compares multiple classification algorithms:

| Algorithm | Role |
|---|---|
| Dummy Classifier | Simple baseline for comparison |
| Logistic Regression | Linear classification baseline |
| Decision Tree | Tree-based classification model |
| Random Forest | Ensemble of decision trees |
| Tuned Random Forest | Optimized model selected for final evaluation |

### Model optimization workflow

1. Train and compare baseline classifiers.
2. Compare class-weight configurations to account for class imbalance.
3. Perform hyperparameter tuning using 5-fold stratified cross-validation.
4. Select the decision threshold using a separate validation subset from the training data.
5. Evaluate the selected model on the held-out test set.

### Final model configuration

The selected model is a tuned Random Forest classifier.

| Parameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 10 |
| `min_samples_leaf` | 5 |
| `class_weight` | `balanced` |
| Decision threshold | **0.60** |

The threshold was selected using validation data, not the held-out test set.

## Model Evaluation

All models below are evaluated on the same held-out test set of 1,409 customers.

| Model | Threshold | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 0.6510 | 0.5187 | 0.5774 | 0.8422 |
| Random Forest (baseline) | 0.50 | 0.5973 | 0.4759 | 0.5298 | 0.8221 |
| Decision Tree | 0.50 | 0.4842 | 0.4920 | 0.4881 | 0.6511 |
| Tuned Random Forest | 0.50 | 0.5280 | 0.7807 | 0.6300 | 0.8411 |
| **Tuned Random Forest (final)** | **0.60** | **0.5718** | **0.6604** | **0.6129** | **0.8411** |

### Final model metrics

| Metric | Score |
|---|---:|
| Accuracy | **0.7786** |
| Precision | **0.5718** |
| Recall | **0.6604** |
| F1-score | **0.6129** |
| ROC-AUC | **0.8411** |
| PR-AUC | **0.6466** |

**Metric interpretation:**
- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** How many customers predicted to churn actually churned.
- **Recall:** How many actual churners were identified by the model.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ability to rank churners above non-churners across thresholds.
- **PR-AUC:** Summary of the precision-recall trade-off, particularly useful with imbalanced classes.

## Explainable AI with SHAP

The project uses **SHAP (SHapley Additive exPlanations)** with `TreeExplainer` to interpret the Random Forest model.

Global feature importance is calculated on a 500-row sample. Individual explanations show which features push a customer's model score toward or away from churn.

| Rank | Feature | Mean absolute SHAP | Observed effect |
|---:|---|---:|---|
| 1 | Month-to-month contract | 0.0672 | Raises churn risk |
| 2 | Fiber optic internet | 0.0453 | Raises churn risk |
| 3 | Tenure | 0.0427 | Longer tenure lowers risk |
| 4 | Two-year contract | 0.0334 | Lowers churn risk |
| 5 | No online security | 0.0326 | Raises churn risk |

SHAP explains associations learned by the model; it does not establish causation.

## Risk Stratification and Retention

Customers are grouped into risk tiers using their model scores.

| Risk tier | Score range | Test customers | Actual churn rate |
|---|---:|---:|---:|
| Low | Below 0.30 | 629 | 5.56% |
| Medium | 0.30 to below 0.60 | 348 | 26.44% |
| High | 0.60 or above | 432 | 57.18% |

Rule-based retention recommendations include contract upgrade incentives, security and technical support add-ons, autopay incentives, early-tenure follow-ups, and personalized billing reviews. These recommendations are heuristic and are not proven causal interventions.

## Application

The ML workflow is supported by a web application:

```text
React + TypeScript Frontend
          |
          v
      FastAPI Backend
          |
          v
  Machine Learning Pipeline
   |        |          |
 Data    Trained     SHAP,
 Prep    Models    Risk & Retention
```

The application includes nine pages: Dashboard, Data Overview, EDA, Model Comparison, Customer Predictions, Churn Insights, Explainability, Risk Stratification, and Retention Intelligence.

Use the **Customer Predictions** page to enter a new customer's profile and receive a churn score, risk tier, SHAP explanation, and retention recommendations. The original Streamlit application is preserved in `app.py`.

Interactive API documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

## Team Members

| Name | GitHub |
|---|---|
| Abhay Pratap Singh | [@abhaysingh009](https://github.com/abhaysingh009) |
| Mohit Raj Kashyap | [@MohitRajKashyap](https://github.com/MohitRajKashyap) |
| Divyanshu Agrawal | [@divyanshuagrawal1](https://github.com/divyanshuagrawal1) |

## Getting Started

### Prerequisites
- Python 3.11+
- Node.js 20+

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd customer-churn-intelligence
```

### 2. Set up Python

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the backend

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 4. Run the frontend in a second terminal

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

To run the original Streamlit application instead:

```bash
streamlit run app.py
```

## Limitations

- **Uncalibrated scores:** Because the model uses `class_weight='balanced'`, scores are intended for relative risk ranking and tiering, not as guaranteed real-world churn probabilities.
- **Dataset scope:** The model is trained and evaluated on the IBM Telco Customer Churn dataset. Results may differ on other customer populations.
- **SHAP interpretation:** SHAP explains model behavior but does not prove causation.
- **Retention recommendations:** These are rule-based suggestions, not experimentally validated interventions.
- **Billing exposure:** Current monthly charges associated with at-risk customers are not guaranteed revenue losses or projected savings.

## Acknowledgements

- Dataset: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
- Libraries: pandas, NumPy, scikit-learn, SHAP, FastAPI, React, and Recharts.

---

**Developed as an Applied Predictive Analysis project by Abhay Pratap Singh, Mohit Raj Kashyap, and Divyanshu Agrawal.**
