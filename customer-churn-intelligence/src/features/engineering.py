"""Feature engineering module for Customer Churn Prediction & Retention Intelligence."""

from __future__ import annotations

from typing import Any

import pandas as pd

SERVICE_BINARY_COLS: list[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FEATURE_ENGINEERING_DOCS: list[dict[str, str]] = [
    {
        "feature_name": "service_count",
        "status": "Implemented",
        "definition": (
            "Integer count (0-9) of active services: sum of 'Yes' across "
            "PhoneService, MultipleLines, OnlineSecurity, OnlineBackup, "
            "DeviceProtection, TechSupport, StreamingTV, StreamingMovies, plus "
            "1 if InternetService != 'No'."
        ),
        "rationale": (
            "Summarizes overall service bundle depth and product stickiness in a "
            "single interpretable numerical feature without causing zero-division issues."
        ),
        "limitations": (
            "Treats all services with equal weight and assumes standard Telco service "
            "column names; missing optional service columns are safely skipped."
        ),
    },
    {
        "feature_name": "tenure_group",
        "status": "Implemented",
        "definition": (
            "Categorical tenure band: '0-12m' (0<=tenure<=12), '13-24m' (13-24), "
            "'25-48m' (25-48), '49-72+m' (>48)."
        ),
        "rationale": (
            "Phase 2 EDA showed non-linear churn decay across tenure (47.44% in 0-12m "
            "vs 9.51% in 49-72+m). Binning helps linear models capture this step-down."
        ),
        "limitations": (
            "Discretizes continuous tenure; boundary choices are domain-driven and "
            "may be redundant for tree-based models."
        ),
    },
    {
        "feature_name": "avg_charges_per_tenure",
        "status": "Deferred (Candidate)",
        "definition": "TotalCharges / tenure (fallback to MonthlyCharges when tenure == 0).",
        "rationale": "Could approximate historical average monthly spend vs current MonthlyCharges.",
        "limitations": (
            "Strongly collinear with MonthlyCharges (TotalCharges ≈ tenure * MonthlyCharges) "
            "and requires special-case handling for tenure == 0. Deferred to Phase 4/5 ablation."
        ),
    },
    {
        "feature_name": "is_new_customer",
        "status": "Deferred (Candidate)",
        "definition": "Binary indicator for tenure <= 12 months.",
        "rationale": "Flags high-risk early-tenure customers.",
        "limitations": "Redundant with the '0-12m' category in tenure_group.",
    },
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with defensible, leakage-free engineered features added.

    Does not mutate the input DataFrame and handles tenure == 0 safely.
    """
    out = df.copy(deep=True)

    # 1. service_count: count active subscribed services (0 to 9)
    available_binary_services = [c for c in SERVICE_BINARY_COLS if c in out.columns]
    if available_binary_services or "InternetService" in out.columns:
        count_series = pd.Series(0, index=out.index, dtype="int64")
        for col in available_binary_services:
            count_series = count_series + (
                out[col].astype("string").str.strip() == "Yes"
            ).fillna(False).astype("int64")
        if "InternetService" in out.columns:
            net_active = (
                out["InternetService"].notna()
                & (out["InternetService"].astype("string").str.strip() != "No")
            )
            count_series = count_series + net_active.astype("int64")
        out["service_count"] = count_series

    # 2. tenure_group: non-linear tenure bands (safe for tenure == 0)
    if "tenure" in out.columns:
        tenure_numeric = pd.to_numeric(out["tenure"], errors="coerce")
        max_t = float(tenure_numeric.dropna().max()) if tenure_numeric.notna().any() else 72.0
        upper = max(72.0, max_t) + 1.0
        bins = [-0.1, 12.0, 24.0, 48.0, upper]
        labels = ["0-12m", "13-24m", "25-48m", "49-72+m"]
        out["tenure_group"] = pd.cut(
            tenure_numeric, bins=bins, labels=labels, right=True, include_lowest=True
        ).astype("object")

    return out


def get_feature_engineering_report() -> list[dict[str, Any]]:
    """Return structured documentation for implemented and deferred features."""
    return [dict(item) for item in FEATURE_ENGINEERING_DOCS]
