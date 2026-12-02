"""Dashboard executive overview router (Phase 3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.config import REPORTS_DIR
from backend.utils import (
    df_to_records,
    get_raw_dataframe,
    load_csv_artifact,
    load_json_artifact,
    sanitize_for_json,
)
from src.visualization.eda import compute_dataset_overview, prepare_eda_dataframe

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/overview")
def get_dashboard_overview() -> dict[str, Any]:
    """Return executive dashboard KPIs, charts, and summary tables from real data/artifacts."""
    raw_df = get_raw_dataframe()
    eda_df, _ = prepare_eda_dataframe(raw_df)
    ov = compute_dataset_overview(eda_df)

    rev1_comp = load_csv_artifact(
        REPORTS_DIR / "models" / "optimization" / "revision_1" / "revision_1_test_comparison.csv",
        "Revision 1 test comparison",
    )
    shap_imp = load_csv_artifact(
        REPORTS_DIR / "models" / "explainability" / "shap_importance.csv",
        "SHAP feature importance",
    )
    risk_sum = load_csv_artifact(
        REPORTS_DIR / "models" / "risk_stratification" / "risk_segment_summary.csv",
        "Risk segment summary",
    )
    ret_meta = load_json_artifact(
        REPORTS_DIR / "models" / "retention" / "retention_metadata.json",
        "Retention metadata",
    )

    final_row = rev1_comp.iloc[-1]
    churn_chart = [
        {
            "label": "Retained (No)",
            "count": int(ov["retained_customers"]),
            "percentage": ov["retention_rate_pct"],
        },
        {
            "label": "Churned (Yes)",
            "count": int(ov["churned_customers"]),
            "percentage": ov["churn_rate_pct"],
        },
    ]

    risk_chart = df_to_records(
        risk_sum[["risk_level", "customer_count", "customer_pct"]]
    )
    risk_table = df_to_records(
        risk_sum[
            [
                "risk_level",
                "customer_count",
                "customer_pct",
                "avg_churn_probability_pct",
                "actual_churn_rate_pct",
            ]
        ]
    )
    top_shap = df_to_records(
        shap_imp.head(5)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]]
    )

    return sanitize_for_json(
        {
            "kpis": {
                "total_customers": ov["total_customers"],
                "total_columns": ov["total_columns"],
                "churned_customers": ov["churned_customers"],
                "historical_churn_rate_pct": ov["churn_rate_pct"],
                "retained_customers": ov["retained_customers"],
                "historical_retention_rate_pct": ov["retention_rate_pct"],
                "final_model_roc_auc": round(float(final_row["roc_auc"]), 4),
                "final_model_f1": round(float(final_row["f1_score"]), 4),
                "decision_threshold": round(float(final_row["threshold"]), 2),
                "high_risk_customer_count": int(ret_meta["high_risk_count"]),
                "high_risk_billing_exposure_monthly": round(
                    float(ret_meta["high_risk_monthly_revenue"]), 2
                ),
            },
            "charts": {
                "historical_churn_distribution": churn_chart,
                "held_out_risk_distribution": risk_chart,
            },
            "tables": {
                "top_shap_drivers": top_shap,
                "risk_segment_summary": risk_table,
            },
        }
    )
