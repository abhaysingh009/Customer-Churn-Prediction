"""Pydantic schemas for Phase 7 Retention Intelligence API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class RetentionKPIs(BaseModel):
    total_customers: int
    at_risk_count: int
    high_risk_count: int
    high_risk_monthly_revenue: float
    total_at_risk_monthly_revenue: float


class RetentionPrioritySummaryItem(BaseModel):
    priority_tier: str
    customer_count: int
    customer_pct: float
    total_monthly_charges: float
    avg_monthly_charges: float
    avg_churn_probability_pct: float


class RetentionActionSummaryItem(BaseModel):
    recommended_action: str
    eligible_customers: int
    at_risk_customers_targeted: int
    suppressed_customers: int
    pct_of_at_risk: float


class RetentionOverviewResponse(BaseModel):
    scope: Literal["test", "full"]
    scope_warning: str | None = None
    kpis: RetentionKPIs
    priority_summary: list[RetentionPrioritySummaryItem]
    action_summary: list[RetentionActionSummaryItem]
    available_priority_tiers: list[str]
    available_primary_actions: list[str]
    billing_exposure_disclaimer: str
    methodology_note: str


class RetentionCustomerItem(BaseModel):
    customerID: str
    priority_tier: str
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    churn_probability: float
    churn_probability_pct: float
    MonthlyCharges: float | None = None
    tenure: float | None = None
    Contract: str | None = None
    primary_action: str
    recommended_actions: str
    monthly_revenue_at_risk: float


class RetentionCustomersResponse(BaseModel):
    scope: Literal["test", "full"]
    total_filtered: int
    page: int
    page_size: int
    total_pages: int
    customers: list[RetentionCustomerItem]
