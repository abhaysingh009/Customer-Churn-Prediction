"""Reusable data cleaning and validation utilities for Phase 3."""

from __future__ import annotations

from typing import Any

import pandas as pd

EXPECTED_TARGET_VALUES: set[str] = {"Yes", "No"}

REQUIRED_CORE_COLUMNS: list[str] = [
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "Churn",
]


def clean_telco_data(
    raw_df: pd.DataFrame,
    id_col: str = "customerID",
    target_col: str = "Churn",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and validate the raw Telco Customer Churn dataset without mutating input.

    - Preserves all rows by default (no silent row dropping).
    - Strips whitespace in string columns.
    - Safely converts TotalCharges from string to numeric (blank -> NaN).
    - Validates customerID and Churn target values.
    """
    if raw_df.empty:
        raise ValueError("Input dataset is empty; cannot perform cleaning.")

    missing_required = [c for c in REQUIRED_CORE_COLUMNS if c not in raw_df.columns]
    if missing_required:
        raise ValueError(f"Missing required column(s): {missing_required}")

    df = raw_df.copy(deep=True)
    rows_before, cols_before = df.shape

    # Record missing values before cleaning
    missing_before = {col: int(df[col].isna().sum()) for col in df.columns}
    transformations: list[str] = []
    invalid_values: dict[str, Any] = {}

    # Strip leading/trailing whitespace from object/string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    transformations.append("Stripped leading/trailing whitespace from string columns.")

    # Safely convert TotalCharges to numeric
    tc_blank_count = 0
    tc_zero_tenure_overlap = 0
    if "TotalCharges" in df.columns and not pd.api.types.is_numeric_dtype(df["TotalCharges"]):
        blank_mask = df["TotalCharges"].notna() & (df["TotalCharges"] == "")
        tc_blank_count = int(blank_mask.sum())
        if "tenure" in df.columns:
            tc_zero_tenure_overlap = int((blank_mask & (df["tenure"] == 0)).sum())
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].replace("", pd.NA), errors="coerce"
        )
        invalid_values["TotalCharges_blank_strings"] = tc_blank_count
        invalid_values["TotalCharges_blank_with_tenure_zero"] = tc_zero_tenure_overlap
        transformations.append(
            f"Converted TotalCharges from string to float64 ({tc_blank_count} blank "
            f"entries coerced to NaN; {tc_zero_tenure_overlap} have tenure == 0)."
        )

    # Validate target column
    target_nulls = int(df[target_col].isna().sum())
    if target_nulls > 0:
        raise ValueError(f"Target column '{target_col}' contains {target_nulls} missing value(s).")

    unique_targets = set(df[target_col].astype(str).unique())
    unexpected_targets = sorted(list(unique_targets - EXPECTED_TARGET_VALUES))
    if unexpected_targets:
        raise ValueError(
            f"Target column '{target_col}' contains unexpected value(s): {unexpected_targets}. "
            f"Expected only {sorted(EXPECTED_TARGET_VALUES)}."
        )

    # Validate customerID presence and non-null
    if df[id_col].isna().any():
        raise ValueError(f"Identifier column '{id_col}' contains missing values.")

    # Validate SeniorCitizen if present
    if "SeniorCitizen" in df.columns:
        sc_vals = set(df["SeniorCitizen"].dropna().unique().tolist())
        if not sc_vals.issubset({0, 1}):
            invalid_values["SeniorCitizen_unexpected"] = sorted(list(sc_vals - {0, 1}))

    rows_after, cols_after = df.shape
    missing_after = {col: int(df[col].isna().sum()) for col in df.columns}

    summary: dict[str, Any] = {
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
        "rows_dropped": int(rows_before - rows_after),
        "drop_reason": "None (all records retained; TotalCharges NaNs handled by pipeline imputer).",
        "columns_before": int(cols_before),
        "columns_after": int(cols_after),
        "missing_before": {k: v for k, v in missing_before.items() if v > 0},
        "missing_after": {k: v for k, v in missing_after.items() if v > 0},
        "invalid_values_detected": invalid_values,
        "transformations_applied": transformations,
    }

    return df, summary
