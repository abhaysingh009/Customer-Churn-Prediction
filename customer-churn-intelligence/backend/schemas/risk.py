"""Pydantic schemas for Phase 6 Risk Stratification API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class RiskThresholdRule(BaseModel):
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    range_label: str
    basis: str


class RiskThresholdsInfo(BaseModel):
    low_max: float
    high_min: float
    rules: list[RiskThresholdRule]


class RiskSegmentSummaryItem(BaseModel):
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    customer_count: int
    customer_pct: float
    avg_churn_probability: float | None = None
    avg_churn_probability_pct: float | None = None
    avg_monthly_charges: float | None = None
    avg_tenure: float | None = None
    actual_churn_count: int | None = None
    actual_churn_rate_pct: float | None = None


class ContractByRiskItem(BaseModel):
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    Contract: str
    customer_count: int
    pct_within_risk: float


class RiskBoxQuantileItem(BaseModel):
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    min: float
    q1: float
    median: float
    q3: float
    max: float


class RiskOverviewKPIs(BaseModel):
    total_customers: int
    counts_by_risk: dict[str, int]
    pcts_by_risk: dict[str, float]
    overall_avg_churn_probability: float
    overall_avg_churn_probability_pct: float
    has_actual_churn: bool


class RiskOverviewResponse(BaseModel):
    scope: Literal["test", "full"]
    scope_warning: str | None = None
    thresholds: RiskThresholdsInfo
    calibration_caution: str
    kpis: RiskOverviewKPIs
    segment_summary: list[RiskSegmentSummaryItem]
    contract_distribution: list[ContractByRiskItem]
    tenure_quantiles: list[RiskBoxQuantileItem]
    monthly_charges_quantiles: list[RiskBoxQuantileItem]


class RiskCustomerItem(BaseModel):
    customerID: str
    churn_probability: float
    churn_probability_pct: float
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"]
    tenure: float | None = None
    Contract: str | None = None
    MonthlyCharges: float | None = None
    InternetService: str | None = None
    TechSupport: str | None = None


class RiskCustomersResponse(BaseModel):
    scope: Literal["test", "full"]
    total_filtered: int
    page: int
    page_size: int
    total_pages: int
    customers: list[RiskCustomerItem]
