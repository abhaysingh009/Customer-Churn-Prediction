"""Cached Retention Intelligence service reusing Phase 6 risk data (Phase 7)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import pandas as pd

from backend.services.risk_service import get_risk_data
from src.models.retention import (
    generate_retention_recommendations,
    summarize_retention_intelligence,
)


@lru_cache(maxsize=2)
def _cached_retention_bundle(scope: Literal["test", "full"]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute retention recommendations and portfolio summary once per scope."""
    scored_df, _, _ = get_risk_data(scope)
    retention_df = generate_retention_recommendations(scored_df, max_actions=None)
    summary = summarize_retention_intelligence(retention_df)
    return retention_df, summary


def get_retention_data(scope: Literal["test", "full"]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a shallow copy of cached retention DataFrame and summary dictionary."""
    retention_df, summary = _cached_retention_bundle(scope)
    return retention_df.copy(deep=False), summary


def clear_retention_cache() -> None:
    """Clear the cached retention bundle (for testing missing-artifact scenarios)."""
    _cached_retention_bundle.cache_clear()
