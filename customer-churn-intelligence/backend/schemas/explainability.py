"""Pydantic response schemas for Phase 5 single-customer SHAP explainability."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ShapFeatureContribution(BaseModel):
    """Single feature contribution in a customer's SHAP explanation."""

    feature_name: str
    raw_feature: str
    feature_value: float
    shap_value: float
    abs_shap: float = Field(..., ge=0.0)
    impact: Literal["increases_churn", "decreases_churn", "neutral"]


class CustomerExplainResponse(BaseModel):
    """Structured prediction summary + top-10 SHAP explanation for one customer."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_probability_pct: float = Field(..., ge=0.0, le=100.0)
    predicted_churn: bool
    decision: Literal["Churn", "No Churn"]
    risk_tier: Literal["Low Risk", "Medium Risk", "High Risk"]
    threshold_used: float
    base_value: float = Field(..., ge=0.0, le=1.0)
    output_scale: Literal["probability"] = "probability"
    feature_value_type: Literal["transformed_model_input"] = "transformed_model_input"
    features: list[ShapFeatureContribution]
    explanation_summary: str
