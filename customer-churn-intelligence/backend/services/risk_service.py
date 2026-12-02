"""Cached Risk Stratification scoring service (Phase 6)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import pandas as pd

from backend.model_loader import get_authoritative_model_and_thresholds
from backend.utils import get_raw_dataframe
from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.risk_stratification import (
    RISK_LEVEL_ORDER,
    RiskThresholds,
    analyze_risk_distribution,
    score_customer_risk,
)
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test


def _compute_box_quantiles(scored_df: pd.DataFrame, col: str) -> list[dict[str, Any]]:
    """Compute min, q1, median, q3, max per risk level for chart rendering."""
    if col not in scored_df.columns:
        return []
    rows: list[dict[str, Any]] = []
    for level in RISK_LEVEL_ORDER:
        vals = scored_df.loc[scored_df["risk_level"] == level, col].dropna().astype(float)
        if vals.empty:
            continue
        rows.append(
            {
                "risk_level": level,
                "min": round(float(vals.min()), 2),
                "q1": round(float(vals.quantile(0.25)), 2),
                "median": round(float(vals.median()), 2),
                "q3": round(float(vals.quantile(0.75)), 2),
                "max": round(float(vals.max()), 2),
            }
        )
    return rows


@lru_cache(maxsize=2)
def _cached_risk_bundle(scope: Literal["test", "full"]) -> tuple[pd.DataFrame, dict[str, Any], RiskThresholds]:
    """Batch-score customers once per scope and cache results."""
    pipeline, thresholds = get_authoritative_model_and_thresholds()
    raw_df = get_raw_dataframe()
    cleaned_df, _ = clean_telco_data(raw_df)
    eng_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(eng_df)

    if scope == "test":
        split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        scored_df = score_customer_risk(
            pipeline,
            split["X_test"],
            customer_ids=split["ids_test"],
            actual_churn=split["y_test"],
            thresholds=thresholds,
        )
    else:
        scored_df = score_customer_risk(
            pipeline,
            X,
            customer_ids=ids,
            actual_churn=y,
            thresholds=thresholds,
        )

    analysis = analyze_risk_distribution(scored_df)
    return scored_df, analysis, thresholds


def get_risk_data(scope: Literal["test", "full"]) -> tuple[pd.DataFrame, dict[str, Any], RiskThresholds]:
    """Return a copy of cached scored DataFrame, analysis summary, and thresholds."""
    scored_df, analysis, thresholds = _cached_risk_bundle(scope)
    return scored_df.copy(deep=False), analysis, thresholds


def clear_risk_cache() -> None:
    """Clear the cached risk bundle (for testing missing-artifact scenarios)."""
    _cached_risk_bundle.cache_clear()
