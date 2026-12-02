"""Risk Stratification router (Phase 6)."""

from __future__ import annotations

import math
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.schemas.risk import RiskCustomersResponse, RiskOverviewResponse
from backend.services.risk_service import _compute_box_quantiles, get_risk_data
from backend.utils import df_to_records, sanitize_for_json
from src.models.risk_stratification import RISK_LEVEL_ORDER

router = APIRouter(prefix="/api/risk", tags=["Risk Stratification"])

SUPPORTED_SORT_COLUMNS: tuple[str, ...] = (
    "churn_probability",
    "tenure",
    "MonthlyCharges",
    "customerID",
)


def _validate_scope(scope: str) -> Literal["test", "full"]:
    if scope not in ("test", "full"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported scope. Allowed values: 'test', 'full'.",
        )
    return scope  # type: ignore[return-value]


@router.get("/overview", response_model=RiskOverviewResponse)
def get_risk_overview(
    scope: str = Query("test", description="Evaluation scope: 'test' or 'full'"),
) -> dict[str, Any]:
    """Return risk segment KPIs, thresholds, distributions, and boxplot quantiles."""
    valid_scope = _validate_scope(scope)
    scored_df, analysis, thresholds = get_risk_data(valid_scope)

    scope_warning = (
        "Exploratory view: includes in-sample training customers. "
        "Use scope='test' for independent held-out evaluation."
        if valid_scope == "full"
        else None
    )

    rules = [
        {
            "risk_level": "Low Risk",
            "range_label": f"0.00 to < {thresholds.low_max:.2f}",
            "basis": "Initial business rule",
        },
        {
            "risk_level": "Medium Risk",
            "range_label": f"{thresholds.low_max:.2f} to < {thresholds.high_min:.2f}",
            "basis": "Intermediate watch band",
        },
        {
            "risk_level": "High Risk",
            "range_label": f">= {thresholds.high_min:.2f}",
            "basis": "Aligned with Phase 5 revision_1 selected threshold",
        },
    ]

    calibration_caution = (
        "Predicted probabilities come from a class_weight='balanced' Random Forest and are "
        "not calibrated (they overestimate raw churn rates). Use these scores for relative "
        "risk ranking and segment separation, not as guaranteed churn likelihoods."
    )

    return sanitize_for_json(
        {
            "scope": valid_scope,
            "scope_warning": scope_warning,
            "thresholds": {
                "low_max": thresholds.low_max,
                "high_min": thresholds.high_min,
                "rules": rules,
            },
            "calibration_caution": calibration_caution,
            "kpis": {
                "total_customers": analysis["total_customers"],
                "counts_by_risk": analysis["counts_by_risk"],
                "pcts_by_risk": analysis["pcts_by_risk"],
                "overall_avg_churn_probability": analysis["overall_avg_churn_probability"],
                "overall_avg_churn_probability_pct": analysis["overall_avg_churn_probability_pct"],
                "has_actual_churn": analysis["has_actual_churn"],
            },
            "segment_summary": df_to_records(analysis["segment_summary_df"]),
            "contract_distribution": df_to_records(analysis["contract_distribution_df"]),
            "tenure_quantiles": _compute_box_quantiles(scored_df, "tenure"),
            "monthly_charges_quantiles": _compute_box_quantiles(scored_df, "MonthlyCharges"),
        }
    )


@router.get("/customers", response_model=RiskCustomersResponse)
def get_risk_customers(
    scope: str = Query("test", description="Evaluation scope: 'test' or 'full'"),
    risk_levels: list[str] | None = Query(
        None,
        description="Filter by risk level (Low Risk, Medium Risk, High Risk)",
    ),
    sort_by: str = Query(
        "churn_probability",
        description="Sort column: churn_probability, tenure, MonthlyCharges, customerID",
    ),
    ascending: bool = Query(False, description="Sort ascending if true"),
    page: int = Query(1, ge=1, description="1-based page number"),
    page_size: int = Query(50, ge=1, le=200, description="Rows per page (1-200)"),
) -> dict[str, Any]:
    """Return filtered, sorted, paginated customer risk records."""
    valid_scope = _validate_scope(scope)

    if sort_by not in SUPPORTED_SORT_COLUMNS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported sort_by '{sort_by}'. Allowed: {list(SUPPORTED_SORT_COLUMNS)}",
        )

    if risk_levels is not None:
        invalid_levels = [lvl for lvl in risk_levels if lvl not in RISK_LEVEL_ORDER]
        if invalid_levels:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid risk_levels {invalid_levels}. Allowed: {RISK_LEVEL_ORDER}",
            )

    scored_df, _, _ = get_risk_data(valid_scope)

    filtered = scored_df
    if risk_levels is not None:
        filtered = filtered[filtered["risk_level"].isin(risk_levels)]

    if sort_by in filtered.columns and not filtered.empty:
        filtered = filtered.sort_values(by=sort_by, ascending=ascending, kind="mergesort")

    total_filtered = int(len(filtered))
    total_pages = max(1, math.ceil(total_filtered / page_size)) if total_filtered > 0 else 1
    start = (page - 1) * page_size
    end = start + page_size

    cols = [
        c
        for c in (
            "customerID",
            "churn_probability",
            "churn_probability_pct",
            "risk_level",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "InternetService",
            "TechSupport",
        )
        if c in filtered.columns
    ]
    page_df = filtered.iloc[start:end][cols]

    return sanitize_for_json(
        {
            "scope": valid_scope,
            "total_filtered": total_filtered,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "customers": df_to_records(page_df),
        }
    )


@router.get("/export")
def export_risk_customers_csv(
    scope: str = Query("test", description="Evaluation scope: 'test' or 'full'"),
) -> StreamingResponse:
    """Export scored customer risk data as CSV (mirrors Streamlit download button)."""
    valid_scope = _validate_scope(scope)
    scored_df, _, _ = get_risk_data(valid_scope)
    csv_text = scored_df.to_csv(index=False)
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="customer_risk_stratification.csv"'},
    )
