"""Pydantic request and response schemas for single-customer churn prediction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerPredictionRequest(BaseModel):
    """Exact customer feature schema matching the Streamlit Customer Predictions form."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: float = Field(..., ge=0.0, le=100.0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["Fiber optic", "DSL", "No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=250.0)
    TotalCharges: float = Field(..., ge=0.0, le=15000.0)


class CustomerPredictionResponse(BaseModel):
    """Structured prediction response without SHAP, retention, or internal model objects."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_probability_pct: float = Field(..., ge=0.0, le=100.0)
    predicted_churn: bool
    decision: Literal["Churn", "No Churn"]
    risk_tier: Literal["Low Risk", "Medium Risk", "High Risk"]
    threshold_used: float
    interpretation: str


class CustomerFullPredictionResponse(BaseModel):
    """Combined prediction, SHAP waterfall, and retention plays for Customer Predictions page."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_probability_pct: float = Field(..., ge=0.0, le=100.0)
    predicted_churn: bool
    decision: Literal["Churn", "No Churn"]
    risk_tier: Literal["Low Risk", "Medium Risk", "High Risk"]
    threshold_used: float
    interpretation: str
    priority_tier: str
    primary_action: str
    recommended_actions: list[str]
    monthly_revenue_at_risk: float
    base_value: float = Field(..., ge=0.0, le=1.0)
    output_scale: Literal["probability"] = "probability"
    feature_value_type: Literal["transformed_model_input"] = "transformed_model_input"
    features: list[dict]
    explanation_summary: str
