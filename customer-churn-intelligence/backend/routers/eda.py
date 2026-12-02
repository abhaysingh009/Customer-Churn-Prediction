"""Exploratory Data Analysis router (Phase 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from backend.utils import df_to_records, get_raw_dataframe, sanitize_for_json
from src.visualization.eda import (
    compute_categorical_churn_rates,
    compute_dataset_overview,
    compute_numerical_correlation,
    compute_numerical_summary,
    compute_segment_analysis,
    compute_tenure_group_analysis,
    prepare_eda_dataframe,
)

router = APIRouter(prefix="/api/eda", tags=["Exploratory Data Analysis"])

SUPPORTED_NUMERICAL_COLUMNS: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
SUPPORTED_CATEGORICAL_COLUMNS: list[str] = [
    "Contract",
    "PaymentMethod",
    "PaperlessBilling",
    "InternetService",
    "TechSupport",
    "OnlineSecurity",
    "PhoneService",
    "MultipleLines",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "gender",
]


@router.get("/overview")
def get_eda_overview() -> dict[str, Any]:
    """Return high-level EDA KPIs, churn bar data, tenure groups, and numerical correlations."""
    raw_df = get_raw_dataframe()
    eda_df, dq = prepare_eda_dataframe(raw_df)
    ov = compute_dataset_overview(eda_df)
    tenure_df = compute_tenure_group_analysis(eda_df)
    corr_df = compute_numerical_correlation(eda_df)

    corr_matrix = []
    if not corr_df.empty:
        for row_name in corr_df.index:
            corr_matrix.append(
                {
                    "feature": str(row_name),
                    **{str(col): float(corr_df.loc[row_name, col]) for col in corr_df.columns},
                }
            )

    return sanitize_for_json(
        {
            "kpis": {
                "total_customers": ov["total_customers"],
                "total_columns": ov["total_columns"],
                "churned_customers": ov["churned_customers"],
                "churn_rate_pct": ov["churn_rate_pct"],
                "retained_customers": ov["retained_customers"],
                "retention_rate_pct": ov["retention_rate_pct"],
            },
            "data_quality_note": dq,
            "supported_numerical_columns": [
                c for c in SUPPORTED_NUMERICAL_COLUMNS if c in eda_df.columns
            ],
            "supported_categorical_columns": [
                c for c in SUPPORTED_CATEGORICAL_COLUMNS if c in eda_df.columns
            ],
            "churn_distribution": [
                {"label": "No", "count": ov["retained_customers"], "pct": ov["retention_rate_pct"]},
                {"label": "Yes", "count": ov["churned_customers"], "pct": ov["churn_rate_pct"]},
            ],
            "tenure_groups": df_to_records(tenure_df),
            "numerical_correlation": corr_matrix,
        }
    )


@router.get("/category")
def get_eda_category(
    column: str = Query(..., description="Categorical feature name"),
) -> dict[str, Any]:
    """Return churn rate breakdown for a supported categorical feature."""
    if column not in SUPPORTED_CATEGORICAL_COLUMNS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported categorical column '{column}'. "
                f"Supported columns: {SUPPORTED_CATEGORICAL_COLUMNS}"
            ),
        )
    raw_df = get_raw_dataframe()
    eda_df, _ = prepare_eda_dataframe(raw_df)
    cat_df = compute_categorical_churn_rates(eda_df, column)
    return sanitize_for_json(
        {
            "column": column,
            "categories": df_to_records(cat_df),
        }
    )


@router.get("/numeric")
def get_eda_numeric(
    column: str = Query(..., description="Continuous numerical feature name"),
    bins: int = Query(15, ge=5, le=40, description="Number of histogram bins"),
) -> dict[str, Any]:
    """Return summary stats and binned Churn vs Retained distribution for a numerical feature."""
    if column not in SUPPORTED_NUMERICAL_COLUMNS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported numerical column '{column}'. "
                f"Supported columns: {SUPPORTED_NUMERICAL_COLUMNS}"
            ),
        )
    raw_df = get_raw_dataframe()
    eda_df, _ = prepare_eda_dataframe(raw_df)
    num_summary = compute_numerical_summary(eda_df, numeric_cols=[column])

    valid_vals = eda_df[column].dropna().astype(float)
    bin_edges = np.histogram_bin_edges(valid_vals, bins=bins)
    yes_vals = eda_df.loc[eda_df["Churn"] == "Yes", column].dropna().astype(float)
    no_vals = eda_df.loc[eda_df["Churn"] == "No", column].dropna().astype(float)
    yes_counts, _ = np.histogram(yes_vals, bins=bin_edges)
    no_counts, _ = np.histogram(no_vals, bins=bin_edges)

    histogram = [
        {
            "bin_start": round(float(bin_edges[i]), 2),
            "bin_end": round(float(bin_edges[i + 1]), 2),
            "bin_label": f"{bin_edges[i]:.1f}–{bin_edges[i + 1]:.1f}",
            "churn_yes_count": int(yes_counts[i]),
            "churn_no_count": int(no_counts[i]),
        }
        for i in range(len(yes_counts))
    ]

    return sanitize_for_json(
        {
            "column": column,
            "summary": num_summary.get(column, {}),
            "histogram": histogram,
        }
    )


@router.get("/segments")
def get_eda_segments() -> dict[str, Any]:
    """Return Contract x InternetService high-risk segment analysis (min_count=20)."""
    raw_df = get_raw_dataframe()
    eda_df, _ = prepare_eda_dataframe(raw_df)
    seg_df = compute_segment_analysis(eda_df, ["Contract", "InternetService"], min_count=20)
    return sanitize_for_json(
        {
            "group_columns": ["Contract", "InternetService"],
            "min_count": 20,
            "segments": df_to_records(seg_df),
        }
    )
