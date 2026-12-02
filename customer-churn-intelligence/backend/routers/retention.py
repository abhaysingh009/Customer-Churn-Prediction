"""Retention Intelligence router (Phase 7)."""

from __future__ import annotations

import math
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.schemas.retention import RetentionCustomersResponse, RetentionOverviewResponse
from backend.services.retention_service import get_retention_data
from backend.utils import df_to_records, sanitize_for_json
from src.models.retention import PRIORITY_ORDER
from src.models.risk_stratification import RISK_LEVEL_ORDER

router = APIRouter(prefix="/api/retention", tags=["Retention Intelligence"])

SUPPORTED_SORT_COLUMNS: tuple[str, ...] = (
    "churn_probability",
    "MonthlyCharges",
    "tenure",
    "priority_tier",
    "customerID",
)


def _validate_scope(scope: str) -> Literal["test", "full"]:
    if scope not in ("test", "full"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported scope. Allowed values: 'test', 'full'.",
        )
    return scope  # type: ignore[return-value]


def _filter_retention_df(
    retention_df: pd.DataFrame,
    priority_tiers: list[str] | None,
    risk_levels: list[str] | None,
    primary_actions: list[str] | None,
) -> pd.DataFrame:
    if priority_tiers is not None:
        invalid_tiers = [t for t in priority_tiers if t not in PRIORITY_ORDER]
        if invalid_tiers:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid priority_tiers {invalid_tiers}. Allowed: {PRIORITY_ORDER}",
            )

    if risk_levels is not None:
        invalid_levels = [lvl for lvl in risk_levels if lvl not in RISK_LEVEL_ORDER]
        if invalid_levels:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid risk_levels {invalid_levels}. Allowed: {RISK_LEVEL_ORDER}",
            )

    if primary_actions is not None:
        valid_actions = set(retention_df["primary_action"].unique().tolist())
        invalid_actions = [a for a in primary_actions if a not in valid_actions]
        if invalid_actions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid primary_actions {invalid_actions}.",
            )

    filtered = retention_df
    if priority_tiers is not None:
        filtered = filtered[filtered["priority_tier"].isin(priority_tiers)]
    if risk_levels is not None:
        filtered = filtered[filtered["risk_level"].isin(risk_levels)]
    if primary_actions is not None:
        filtered = filtered[filtered["primary_action"].isin(primary_actions)]
    return filtered


@router.get("/overview", response_model=RetentionOverviewResponse)
def get_retention_overview(
    scope: str = Query("test", description="Targeting scope: 'test' or 'full'"),
) -> dict[str, Any]:
    """Return retention KPIs, priority summaries, action distributions, and disclaimers."""
    valid_scope = _validate_scope(scope)
    retention_df, summary = get_retention_data(valid_scope)

    scope_warning = (
        "Exploratory view: includes in-sample training customers. "
        "Use scope='test' for independent held-out evaluation."
        if valid_scope == "full"
        else None
    )

    billing_disclaimer = (
        "Billing Exposure Disclaimer: Monthly revenue figures represent current billing "
        "exposure associated with customers in each risk tier — they are not guaranteed "
        "churn losses and not projected revenue saved by interventions. Risk probabilities "
        "from the class_weight='balanced' model are uncalibrated, and observed outcomes "
        "reflect retrospective held-out test-set results."
    )
    methodology_note = (
        "Recommendations map Phase 7 risk tiers and SHAP-identified drivers (Contract, tenure, "
        "OnlineSecurity, TechSupport, PaymentMethod, MonthlyCharges) to targeted plays. "
        "Low-risk customers receive standard loyalty recognition without unnecessary discounting."
    )

    return sanitize_for_json(
        {
            "scope": valid_scope,
            "scope_warning": scope_warning,
            "kpis": {
                "total_customers": summary["total_customers"],
                "at_risk_count": summary["at_risk_count"],
                "high_risk_count": summary["high_risk_count"],
                "high_risk_monthly_revenue": summary["high_risk_monthly_revenue"],
                "total_at_risk_monthly_revenue": summary["total_at_risk_monthly_revenue"],
            },
            "priority_summary": df_to_records(summary["priority_summary_df"]),
            "action_summary": df_to_records(summary["action_summary_df"]),
            "available_priority_tiers": PRIORITY_ORDER,
            "available_primary_actions": sorted(retention_df["primary_action"].unique().tolist()),
            "billing_exposure_disclaimer": billing_disclaimer,
            "methodology_note": methodology_note,
        }
    )


@router.get("/customers", response_model=RetentionCustomersResponse)
def get_retention_customers(
    scope: str = Query("test", description="Targeting scope: 'test' or 'full'"),
    priority_tiers: list[str] | None = Query(None, description="Filter by priority tier"),
    risk_levels: list[str] | None = Query(None, description="Filter by risk level"),
    primary_actions: list[str] | None = Query(None, description="Filter by primary retention play"),
    sort_by: str = Query(
        "churn_probability",
        description="Sort column: churn_probability, MonthlyCharges, tenure, priority_tier, customerID",
    ),
    ascending: bool = Query(False, description="Sort ascending if true"),
    page: int = Query(1, ge=1, description="1-based page number"),
    page_size: int = Query(50, ge=1, le=200, description="Rows per page (1-200)"),
) -> dict[str, Any]:
    """Return filtered, sorted, paginated customer retention targeting records."""
    valid_scope = _validate_scope(scope)
    if sort_by not in SUPPORTED_SORT_COLUMNS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported sort_by '{sort_by}'. Allowed: {list(SUPPORTED_SORT_COLUMNS)}",
        )

    retention_df, _ = get_retention_data(valid_scope)
    filtered = _filter_retention_df(retention_df, priority_tiers, risk_levels, primary_actions)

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
            "priority_tier",
            "risk_level",
            "churn_probability",
            "churn_probability_pct",
            "MonthlyCharges",
            "tenure",
            "Contract",
            "primary_action",
            "recommended_actions",
            "monthly_revenue_at_risk",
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
def export_retention_targeting_csv(
    scope: str = Query("test", description="Targeting scope: 'test' or 'full'"),
    priority_tiers: list[str] | None = Query(None, description="Filter by priority tier"),
    risk_levels: list[str] | None = Query(None, description="Filter by risk level"),
    primary_actions: list[str] | None = Query(None, description="Filter by primary retention play"),
) -> StreamingResponse:
    """Export filtered retention targeting list as CSV (mirrors Streamlit download button)."""
    valid_scope = _validate_scope(scope)
    retention_df, _ = get_retention_data(valid_scope)
    filtered = _filter_retention_df(retention_df, priority_tiers, risk_levels, primary_actions)
    csv_text = filtered.to_csv(index=False)
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="retention_targeting_list.csv"'},
    )
