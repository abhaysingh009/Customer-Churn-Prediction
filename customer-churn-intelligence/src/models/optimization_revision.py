"""Phase 5 Revision 1: Dedicated validation-split threshold selection and full-train refit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.models.optimization import (
    compute_threshold_metrics,
    evaluate_pipeline_at_threshold,
    run_hyperparameter_tuning,
)


def split_dev_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Split training data into stratified model-development (80%) and threshold-validation (20%)."""
    X_dev, X_val, y_dev, y_val = train_test_split(
        X_train,
        y_train,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train,
    )

    def _dist(s: pd.Series) -> dict[str, Any]:
        counts = s.value_counts().to_dict()
        total = len(s)
        return {
            "total": int(total),
            "class_0_no": int(counts.get(0, 0)),
            "class_1_yes": int(counts.get(1, 0)),
            "churn_rate_pct": round((counts.get(1, 0) / total) * 100, 2) if total > 0 else 0.0,
        }

    return {
        "X_dev": X_dev,
        "X_val": X_val,
        "y_dev": y_dev,
        "y_val": y_val,
        "val_size": val_size,
        "random_state": random_state,
        "dev_distribution": _dist(y_dev),
        "val_distribution": _dist(y_val),
    }


def select_threshold_on_validation(
    fitted_dev_pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate decision thresholds on dedicated validation probabilities (not used in tuning)."""
    if thresholds is None:
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]

    classes = list(getattr(fitted_dev_pipeline, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else 1
    val_probs = np.asarray(fitted_dev_pipeline.predict_proba(X_val)[:, pos_idx], dtype=float)

    rows = [compute_threshold_metrics(y_val, val_probs, t) for t in thresholds]
    threshold_df = pd.DataFrame(rows)

    best_f1_row = threshold_df.sort_values(
        by=["f1_score", "precision"], ascending=[False, False]
    ).iloc[0]

    def _target_recall_row(min_recall: float) -> dict[str, Any] | None:
        qualifying = threshold_df[threshold_df["recall"] >= min_recall]
        if qualifying.empty:
            return None
        return (
            qualifying.sort_values(by=["precision", "f1_score"], ascending=[False, False])
            .iloc[0]
            .to_dict()
        )

    ref_050 = threshold_df[threshold_df["threshold"] == 0.50]
    summary = {
        "method": "Dedicated stratified 20% validation subset carved from training data (excluded from CV tuning)",
        "best_f1_threshold": best_f1_row.to_dict(),
        "reference_050": ref_050.iloc[0].to_dict() if not ref_050.empty else None,
        "recall_ge_60": _target_recall_row(0.60),
        "recall_ge_70": _target_recall_row(0.70),
        "recall_ge_80": _target_recall_row(0.80),
    }
    return threshold_df, summary


def refit_and_evaluate_revision(
    unfitted_best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_threshold: float,
) -> tuple[Pipeline, dict[str, dict[str, Any]]]:
    """Refit the selected tuned pipeline on full X_train and evaluate once on X_test."""
    refitted_pipeline = clone(unfitted_best_pipeline)
    refitted_pipeline.fit(X_train, y_train)

    test_eval = {
        "Refitted Tuned Best @ 0.50": evaluate_pipeline_at_threshold(
            refitted_pipeline, X_test, y_test, 0.50, "Refitted Tuned Best @ 0.50"
        ),
        "Refitted Tuned Best @ Selected Threshold": evaluate_pipeline_at_threshold(
            refitted_pipeline,
            X_test,
            y_test,
            selected_threshold,
            "Refitted Tuned Best @ Selected Threshold",
        ),
    }
    return refitted_pipeline, test_eval


def save_revision_artifacts(
    best_model_name: str,
    refitted_pipeline: Pipeline,
    selected_threshold: float,
    metadata: dict[str, Any],
    output_dir: str | Path = "models/optimized/revision_1",
) -> dict[str, Path]:
    """Persist revision_1 refitted pipeline, threshold, and metadata separately."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    model_path = out_dir / "best_tuned_model_refit.joblib"
    joblib.dump(refitted_pipeline, model_path)
    saved["best_tuned_model_refit"] = model_path

    thresh_path = out_dir / "selected_threshold.json"
    with thresh_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_model_name,
                "selected_threshold": round(float(selected_threshold), 2),
                "selection_criterion": "Maximum F1-score on dedicated 20% stratified validation subset",
            },
            f,
            indent=2,
        )
    saved["selected_threshold"] = thresh_path

    meta_path = out_dir / "revision_1_metadata.json"
    full_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "serialization_warning": (
            "joblib artifacts execute arbitrary Python objects on load; "
            "only load artifacts from trusted sources."
        ),
        **metadata,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(full_meta, f, indent=2)
    saved["metadata"] = meta_path
    return saved
