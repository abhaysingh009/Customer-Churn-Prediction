"""Churn Insights router (Phase 3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.config import REPORTS_DIR
from backend.utils import (
    df_to_records,
    get_raw_dataframe,
    load_csv_artifact,
    sanitize_for_json,
)
from src.visualization.eda import compute_segment_analysis, prepare_eda_dataframe

router = APIRouter(prefix="/api/insights", tags=["Churn Insights"])


@router.get("")
def get_churn_insights() -> dict[str, Any]:
    """Return high-risk EDA segments, top 10 SHAP drivers, and risk segment profiles."""
    raw_df = get_raw_dataframe()
    eda_df, _ = prepare_eda_dataframe(raw_df)
    seg_eda = compute_segment_analysis(eda_df, ["Contract", "InternetService"], min_count=20)

    shap_imp = load_csv_artifact(
        REPORTS_DIR / "models" / "explainability" / "shap_importance.csv",
        "SHAP feature importance",
    )
    risk_sum = load_csv_artifact(
        REPORTS_DIR / "models" / "risk_stratification" / "risk_segment_summary.csv",
        "Risk segment summary",
    )
    contract_risk = load_csv_artifact(
        REPORTS_DIR / "models" / "risk_stratification" / "contract_by_risk_summary.csv",
        "Contract by risk summary",
    )

    return sanitize_for_json(
        {
            "eda_segments": df_to_records(seg_eda),
            "top_shap_drivers": df_to_records(
                shap_imp.head(10)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]]
            ),
            "risk_segment_characteristics": df_to_records(
                risk_sum[
                    [
                        "risk_level",
                        "customer_count",
                        "avg_tenure",
                        "avg_monthly_charges",
                        "actual_churn_rate_pct",
                    ]
                ]
            ),
            "contract_by_risk": df_to_records(contract_risk),
            "disclaimer": (
                "Insights reflect historical associations and model feature influences; "
                "they do not establish causal proof."
            ),
        }
    )
