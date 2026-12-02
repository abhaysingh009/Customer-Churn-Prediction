"""Single-customer churn prediction router (Phase 4)."""

from __future__ import annotations

import math

import pandas as pd
from fastapi import APIRouter, HTTPException

from backend.model_loader import get_authoritative_model_and_thresholds
from backend.schemas.explainability import (
    CustomerExplainResponse,
    ShapFeatureContribution,
)
from backend.schemas.prediction import (
    CustomerFullPredictionResponse,
    CustomerPredictionRequest,
    CustomerPredictionResponse,
)
from src.features.engineering import add_engineered_features
from src.models.explainability import explain_individual_customer
from src.models.retention import generate_retention_recommendations
from src.models.risk_stratification import score_customer_risk

router = APIRouter(prefix="/api/predict", tags=["Prediction"])


@router.post("/single", response_model=CustomerPredictionResponse)
def predict_single_customer(payload: CustomerPredictionRequest) -> CustomerPredictionResponse:
    """Score a single customer using the authoritative Phase 5 revision_1 pipeline."""
    pipeline, thresholds = get_authoritative_model_and_thresholds()

    row_dict = payload.model_dump()
    row_dict["customerID"] = "CUSTOM-INPUT"
    input_df = pd.DataFrame([row_dict])

    try:
        scored = score_customer_risk(pipeline, input_df, thresholds=thresholds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal scoring error.",
        ) from exc

    prob = float(scored.loc[0, "churn_probability"])
    prob_pct = float(scored.loc[0, "churn_probability_pct"])
    risk_tier = str(scored.loc[0, "risk_level"])
    predicted_churn = bool(prob >= thresholds.high_min)
    decision = "Churn" if predicted_churn else "No Churn"

    interpretation = (
        f"Model score is {prob_pct:.1f}% ({risk_tier}) evaluated against threshold "
        f"{thresholds.high_min:.2f}. Note: probabilities from the class_weight='balanced' "
        "Random Forest are uncalibrated and represent relative risk ranking, not a "
        "guaranteed real-world churn likelihood."
    )

    return CustomerPredictionResponse(
        churn_probability=prob,
        churn_probability_pct=prob_pct,
        predicted_churn=predicted_churn,
        decision=decision,  # type: ignore[arg-type]
        risk_tier=risk_tier,  # type: ignore[arg-type]
        threshold_used=thresholds.high_min,
        interpretation=interpretation,
    )


def _classify_shap_impact(shap_val: float) -> str:
    if shap_val > 0.0:
        return "increases_churn"
    if shap_val < 0.0:
        return "decreases_churn"
    return "neutral"


def _build_explanation_summary(
    prob_pct: float,
    features: list[ShapFeatureContribution],
) -> str:
    """Create a factual, non-causal summary strictly from the returned SHAP features."""
    inc = [f.feature_name for f in features if f.impact == "increases_churn"][:3]
    dec = [f.feature_name for f in features if f.impact == "decreases_churn"][:3]

    parts = [f"The model assigned a churn score of {prob_pct:.1f}%."]
    if inc:
        parts.append(f"Top features pushing the model score higher: {', '.join(inc)}.")
    if dec:
        parts.append(f"Top features pushing the model score lower: {', '.join(dec)}.")
    parts.append(
        "Disclaimer: SHAP values explain how features contribute to this model's output "
        "and do not represent causal proof of customer behavior."
    )
    return " ".join(parts)


@router.post("/explain", response_model=CustomerExplainResponse)
def explain_single_customer(payload: CustomerPredictionRequest) -> CustomerExplainResponse:
    """Score a single customer and return top-10 SHAP contributions (probability scale)."""
    pipeline, thresholds = get_authoritative_model_and_thresholds()

    row_dict = payload.model_dump()
    row_dict["customerID"] = "CUSTOM-INPUT"
    input_df = pd.DataFrame([row_dict])

    try:
        scored = score_customer_risk(pipeline, input_df, thresholds=thresholds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal scoring error.",
        ) from exc

    prob = float(scored.loc[0, "churn_probability"])
    prob_pct = float(scored.loc[0, "churn_probability_pct"])
    risk_tier = str(scored.loc[0, "risk_level"])
    predicted_churn = bool(prob >= thresholds.high_min)
    decision = "Churn" if predicted_churn else "No Churn"

    try:
        eng_input = add_engineered_features(input_df).drop(columns=["customerID"])
        indiv = explain_individual_customer(
            pipeline,
            eng_input,
            customer_id="CUSTOM-INPUT",
            threshold=thresholds.high_min,
            top_k=10,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="SHAP explanation generation failed due to an internal error.",
        ) from exc

    base_value = float(indiv["base_value"])
    contrib_df = indiv.get("all_contributions")
    if contrib_df is None or contrib_df.empty or math.isnan(base_value) or math.isinf(base_value):
        raise HTTPException(
            status_code=500,
            detail="SHAP explanation produced empty or non-finite values.",
        )

    top_df = contrib_df.head(10)
    features: list[ShapFeatureContribution] = []
    for _, row in top_df.iterrows():
        f_val = float(row["transformed_value"])
        s_val = float(row["shap_value"])
        a_val = float(row["abs_shap"])
        if any(math.isnan(v) or math.isinf(v) for v in (f_val, s_val, a_val)):
            raise HTTPException(
                status_code=500,
                detail="SHAP explanation produced non-finite feature contributions.",
            )
        features.append(
            ShapFeatureContribution(
                feature_name=str(row["feature_label"]),
                raw_feature=str(row["raw_feature"]),
                feature_value=round(f_val, 4),
                shap_value=round(s_val, 6),
                abs_shap=round(a_val, 6),
                impact=_classify_shap_impact(s_val),  # type: ignore[arg-type]
            )
        )

    summary = _build_explanation_summary(prob_pct, features)

    return CustomerExplainResponse(
        churn_probability=prob,
        churn_probability_pct=prob_pct,
        predicted_churn=predicted_churn,
        decision=decision,  # type: ignore[arg-type]
        risk_tier=risk_tier,  # type: ignore[arg-type]
        threshold_used=thresholds.high_min,
        base_value=round(base_value, 4),
        features=features,
        explanation_summary=summary,
    )


@router.post("/full", response_model=CustomerFullPredictionResponse)
def predict_full_customer(payload: CustomerPredictionRequest) -> CustomerFullPredictionResponse:
    """Return prediction, risk tier, retention plays, and SHAP waterfall for Customer Predictions."""
    pipeline, thresholds = get_authoritative_model_and_thresholds()
    row_dict = payload.model_dump()
    row_dict["customerID"] = "CUSTOM-INPUT"
    input_df = pd.DataFrame([row_dict])

    scored = score_customer_risk(pipeline, input_df, thresholds=thresholds)
    rec_df = generate_retention_recommendations(scored, max_actions=None)

    explain_resp = explain_single_customer(payload)
    actions_str = str(rec_df.loc[0, "recommended_actions"])
    actions_list = [a.strip() for a in actions_str.split(" | ") if a.strip()]

    interpretation = (
        f"Model score is {explain_resp.churn_probability_pct:.1f}% ({explain_resp.risk_tier}) "
        f"evaluated against threshold {thresholds.high_min:.2f}. Probabilities from the "
        "class_weight='balanced' Random Forest are uncalibrated and represent relative risk ranking."
    )

    return CustomerFullPredictionResponse(
        churn_probability=explain_resp.churn_probability,
        churn_probability_pct=explain_resp.churn_probability_pct,
        predicted_churn=explain_resp.predicted_churn,
        decision=explain_resp.decision,
        risk_tier=explain_resp.risk_tier,
        threshold_used=explain_resp.threshold_used,
        interpretation=interpretation,
        priority_tier=str(rec_df.loc[0, "priority_tier"]),
        primary_action=str(rec_df.loc[0, "primary_action"]),
        recommended_actions=actions_list,
        monthly_revenue_at_risk=float(rec_df.loc[0, "monthly_revenue_at_risk"]),
        base_value=explain_resp.base_value,
        features=[f.model_dump() for f in explain_resp.features],
        explanation_summary=explain_resp.explanation_summary,
    )
