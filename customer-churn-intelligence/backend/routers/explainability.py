"""Explainability router for Phase 6 SHAP page parity (Phase 8)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Path as FastAPIPath

from backend.config import REPORTS_DIR
from backend.model_loader import get_authoritative_model_and_thresholds
from backend.routers.prediction import _build_explanation_summary, _classify_shap_impact
from backend.schemas.explainability import ShapFeatureContribution
from backend.utils import (
    df_to_records,
    get_raw_dataframe,
    load_csv_artifact,
    load_json_artifact,
    sanitize_for_json,
)
from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.explainability import explain_individual_customer
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test

router = APIRouter(prefix="/api/explainability", tags=["Explainability"])


@lru_cache(maxsize=1)
def _get_held_out_test_features() -> tuple[pd.DataFrame, pd.Series]:
    """Return engineered X_test and ids_test (n=1,409, random_state=42) once per process."""
    raw_df = get_raw_dataframe()
    cleaned_df, _ = clean_telco_data(raw_df)
    eng_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(eng_df)
    split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
    return split["X_test"], split["ids_test"]


@router.get("/global")
def get_global_explainability() -> dict[str, Any]:
    """Return global SHAP feature importance (top 15) and metadata for the Explainability page."""
    _, thresholds = get_authoritative_model_and_thresholds()
    shap_imp = load_csv_artifact(
        REPORTS_DIR / "models" / "explainability" / "shap_importance.csv",
        "SHAP feature importance",
    )
    meta = load_json_artifact(
        REPORTS_DIR / "models" / "explainability" / "shap_computation_metadata.json",
        "SHAP computation metadata",
    )
    X_test, _ = _get_held_out_test_features()

    return sanitize_for_json(
        {
            "model_name": "Phase 5 revision_1 Random Forest",
            "threshold_used": thresholds.high_min,
            "base_value": round(float(meta.get("base_value_churn_yes", 0.5003)), 4),
            "sample_size": int(meta.get("sample_size", 500)),
            "random_state": int(meta.get("random_state", 42)),
            "output_scale": "probability",
            "test_set_size": int(len(X_test)),
            "top_features": df_to_records(
                shap_imp.head(15)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]]
            ),
            "disclaimer": "SHAP values explain model outputs (statistical associations), not causal behavior.",
        }
    )


@router.get("/test-customer/{customer_index}")
def get_test_customer_explanation(
    customer_index: int = FastAPIPath(..., description="0-based index in held-out test set"),
) -> dict[str, Any]:
    """Return individual SHAP explanation for a held-out test customer by index."""
    pipeline, thresholds = get_authoritative_model_and_thresholds()
    X_test, ids_test = _get_held_out_test_features()
    n_test = len(X_test)

    if customer_index < 0 or customer_index >= n_test:
        raise HTTPException(
            status_code=400,
            detail=f"customer_index must be between 0 and {n_test - 1}.",
        )

    example_row = X_test.iloc[[customer_index]]
    iloc_index = X_test.index[customer_index]
    customer_id = str(ids_test.loc[iloc_index]) if iloc_index in ids_test.index else str(iloc_index)

    try:
        indiv = explain_individual_customer(
            pipeline,
            example_row,
            customer_id=customer_id,
            threshold=thresholds.high_min,
            top_k=5,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="SHAP explanation generation failed due to an internal error.",
        ) from exc

    prob = float(indiv["predicted_probability"])
    prob_pct = round(prob * 100.0, 2)
    predicted_churn = bool(prob >= thresholds.high_min)
    decision = "Churn" if predicted_churn else "No Churn"

    contrib_df = indiv["all_contributions"].head(12)
    features = [
        ShapFeatureContribution(
            feature_name=str(row["feature_label"]),
            raw_feature=str(row["raw_feature"]),
            feature_value=round(float(row["transformed_value"]), 4),
            shap_value=round(float(row["shap_value"]), 6),
            abs_shap=round(float(row["abs_shap"]), 6),
            impact=_classify_shap_impact(float(row["shap_value"])),  # type: ignore[arg-type]
        )
        for _, row in contrib_df.iterrows()
    ]

    return sanitize_for_json(
        {
            "customer_index": customer_index,
            "customer_id": customer_id,
            "churn_probability": prob,
            "churn_probability_pct": prob_pct,
            "predicted_churn": predicted_churn,
            "decision": decision,
            "threshold_used": thresholds.high_min,
            "base_value": float(indiv["base_value"]),
            "output_scale": "probability",
            "feature_value_type": "transformed_model_input",
            "features": [f.model_dump() for f in features],
            "top_increasing_factors": indiv["top_increasing_factors"],
            "top_decreasing_factors": indiv["top_decreasing_factors"],
            "explanation_summary": _build_explanation_summary(prob_pct, features),
        }
    )
