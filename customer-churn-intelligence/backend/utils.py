"""Shared safe serialization, dataset loading, and artifact reading helpers."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.config import RAW_DATASET_PATH


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars and NaN/Inf into JSON-safe Python values."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if hasattr(obj, "item"):
        return sanitize_for_json(obj.item())
    if pd.isna(obj):
        return None
    return obj


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame into a list of JSON-safe dictionaries."""
    if df is None or df.empty:
        return []
    records = df.to_dict(orient="records")
    return [sanitize_for_json(row) for row in records]


@lru_cache(maxsize=1)
def _cached_raw_df(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def get_raw_dataframe() -> pd.DataFrame:
    """Load the raw dataset safely without exposing filesystem paths in errors."""
    if not RAW_DATASET_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Dataset is currently unavailable.",
        )
    try:
        df = _cached_raw_df(str(RAW_DATASET_PATH))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to load dataset.",
        ) from exc
    if df.empty:
        raise HTTPException(status_code=503, detail="Dataset is empty.")
    return df


def load_csv_artifact(path: Path, artifact_label: str) -> pd.DataFrame:
    """Load a saved CSV artifact or raise an HTTP 503 without leaking local paths."""
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{artifact_label} is currently unavailable.",
        )
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read {artifact_label}.",
        ) from exc


def load_json_artifact(path: Path, artifact_label: str) -> dict[str, Any]:
    """Load a saved JSON artifact or raise an HTTP 503 without leaking local paths."""
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{artifact_label} is currently unavailable.",
        )
    try:
        with path.open("r", encoding="utf-8") as f:
            return sanitize_for_json(json.load(f))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read {artifact_label}.",
        ) from exc
