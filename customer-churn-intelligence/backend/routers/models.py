"""Model Training & Comparison router (Phase 3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.config import REPORTS_DIR
from backend.utils import (
    df_to_records,
    load_csv_artifact,
    load_json_artifact,
    sanitize_for_json,
)

router = APIRouter(prefix="/api/models", tags=["Model Comparison"])

SUPPORTED_PHASES: tuple[str, ...] = ("baseline", "optimization", "revision_1")


@router.get("/comparison")
def get_model_comparison(
    phase: str = Query(
        "revision_1",
        description="Experiment phase: baseline, optimization, or revision_1",
    ),
) -> dict[str, Any]:
    """Return saved model evaluation comparisons, CV summaries, and threshold curves."""
    if phase not in SUPPORTED_PHASES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported phase '{phase}'. "
                f"Supported phases: {list(SUPPORTED_PHASES)}"
            ),
        )

    if phase == "revision_1":
        rev1_dir = REPORTS_DIR / "models" / "optimization" / "revision_1"
        comp_df = load_csv_artifact(rev1_dir / "revision_1_test_comparison.csv", "Revision 1 test comparison")
        val_th_df = load_csv_artifact(rev1_dir / "validation_threshold_analysis.csv", "Validation threshold analysis")
        dev_cv_df = load_csv_artifact(rev1_dir / "dev_cv_summary.csv", "Development CV summary")
        meta = load_json_artifact(rev1_dir / "revision_1_metrics.json", "Revision 1 metrics")

        return sanitize_for_json(
            {
                "phase": "revision_1",
                "metadata": {
                    "best_model_name": meta.get("best_model_name"),
                    "best_params": meta.get("best_params"),
                    "selected_threshold": meta.get("selected_threshold"),
                    "threshold_method": meta.get("threshold_summary", {}).get("method"),
                },
                "test_comparison": df_to_records(comp_df),
                "threshold_tradeoff": df_to_records(val_th_df),
                "cv_summary": df_to_records(dev_cv_df),
            }
        )

    if phase == "optimization":
        opt_dir = REPORTS_DIR / "models" / "optimization"
        cw_df = load_csv_artifact(opt_dir / "class_weight_comparison.csv", "Class-weight comparison")
        cv_df = load_csv_artifact(opt_dir / "cv_summary.csv", "Optimization CV summary")
        th_df = load_csv_artifact(opt_dir / "threshold_analysis.csv", "OOF threshold analysis")
        fin_df = load_csv_artifact(opt_dir / "final_test_comparison.csv", "Optimization final comparison")
        meta = load_json_artifact(opt_dir / "selected_model_metrics.json", "Selected model metrics")

        return sanitize_for_json(
            {
                "phase": "optimization",
                "metadata": {
                    "best_tuned_model": meta.get("best_tuned_model"),
                    "best_params": meta.get("best_params"),
                    "selected_threshold": meta.get("selected_threshold"),
                },
                "test_comparison": df_to_records(fin_df),
                "threshold_tradeoff": df_to_records(th_df),
                "class_weight_comparison": df_to_records(cw_df),
                "cv_summary": df_to_records(cv_df),
            }
        )

    # phase == "baseline"
    base_dir = REPORTS_DIR / "models" / "baseline"
    comp_df = load_csv_artifact(base_dir / "baseline_model_comparison.csv", "Baseline model comparison")
    metrics_data = load_json_artifact(base_dir / "baseline_metrics.json", "Baseline metrics")

    confusion_matrices = []
    for name, res in metrics_data.items():
        cm = res["confusion_matrix"]
        confusion_matrices.append(
            {
                "model": name,
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
            }
        )

    return sanitize_for_json(
        {
            "phase": "baseline",
            "test_comparison": df_to_records(comp_df),
            "confusion_matrices": confusion_matrices,
        }
    )
