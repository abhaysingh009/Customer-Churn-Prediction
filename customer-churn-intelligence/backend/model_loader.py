"""Process-level cached loader for the authoritative Phase 5 revision_1 model and thresholds."""

from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException
from sklearn.pipeline import Pipeline

from backend.config import AUTHORITATIVE_MODEL_PATH, AUTHORITATIVE_THRESHOLD_PATH
from src.models.risk_stratification import (
    DEFAULT_LOW_RISK_MAX,
    RiskThresholds,
    load_risk_model_and_thresholds,
)


@lru_cache(maxsize=1)
def _load_once() -> tuple[Pipeline, RiskThresholds]:
    """Load the authoritative model pipeline and risk thresholds once per process."""
    return load_risk_model_and_thresholds(
        AUTHORITATIVE_MODEL_PATH,
        AUTHORITATIVE_THRESHOLD_PATH,
        low_max=DEFAULT_LOW_RISK_MAX,
    )


def get_authoritative_model_and_thresholds() -> tuple[Pipeline, RiskThresholds]:
    """Return cached authoritative pipeline and thresholds, or raise HTTP 503 safely."""
    try:
        return _load_once()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Authoritative model or threshold artifact is unavailable.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to load authoritative prediction model.",
        ) from exc
