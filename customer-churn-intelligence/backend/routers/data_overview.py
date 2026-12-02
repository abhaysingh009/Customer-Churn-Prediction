"""Data Overview & Quality Audit router (Phase 3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.utils import df_to_records, get_raw_dataframe, sanitize_for_json
from src.data.audit import get_basic_info, get_data_quality_metrics

router = APIRouter(prefix="/api/data", tags=["Data Overview"])


@router.get("/overview")
def get_data_overview() -> dict[str, Any]:
    """Return dataset dimensions, quality metrics, schema summary, and 20-row sample preview."""
    raw_df = get_raw_dataframe()
    basic = get_basic_info(raw_df)
    dq = get_data_quality_metrics(raw_df)
    ws_counts = dq.get("whitespace_only_counts", {})

    schema_summary = [
        {
            "column": col,
            "raw_dtype": basic["dtypes"][col],
            "null_count": int(dq["missing_counts"][col]),
            "whitespace_only_count": int(ws_counts.get(col, 0)),
            "unique_count": int(dq["unique_counts"][col]),
        }
        for col in basic["columns"]
    ]

    return sanitize_for_json(
        {
            "summary": {
                "num_rows": basic["num_rows"],
                "num_columns": basic["num_columns"],
                "duplicate_rows": dq["duplicate_rows"],
                "memory_mb": round(float(basic["memory_mb"]), 4),
            },
            "whitespace_findings": {
                col: int(cnt) for col, cnt in ws_counts.items() if int(cnt) > 0
            },
            "schema_summary": schema_summary,
            "sample_preview": df_to_records(raw_df.head(20)),
        }
    )
