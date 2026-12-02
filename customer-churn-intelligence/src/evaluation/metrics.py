"""Model evaluation metrics and comparison utilities for binary churn classification."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _extract_positive_scores(pipeline: Any, X: pd.DataFrame) -> np.ndarray | None:
    """Extract predicted probabilities or decision scores for positive class (1)."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        classes = list(getattr(pipeline, "classes_", [0, 1]))
        if 1 in classes:
            pos_idx = classes.index(1)
            return np.asarray(probs[:, pos_idx], dtype=float)
        return np.zeros(len(X), dtype=float)

    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X)
        return np.asarray(scores, dtype=float)

    return None


def evaluate_classifier(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    is_reference_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate a fitted classifier pipeline on held-out test data (pos_label=1)."""
    y_true = np.asarray(y_test, dtype=int)
    y_pred = np.asarray(pipeline.predict(X_test), dtype=int)
    y_scores = _extract_positive_scores(pipeline, X_test)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No (0)", "Yes (1)"],
        output_dict=True,
        zero_division=0,
    )

    roc_auc: float | None = None
    pr_auc: float | None = None
    roc_curve_data: dict[str, list[float]] | None = None
    pr_curve_data: dict[str, list[float]] | None = None

    has_both_classes = len(np.unique(y_true)) >= 2
    if y_scores is not None and has_both_classes:
        roc_val = float(roc_auc_score(y_true, y_scores))
        pr_val = float(average_precision_score(y_true, y_scores))
        if math.isfinite(roc_val):
            roc_auc = round(roc_val, 4)
        if math.isfinite(pr_val):
            pr_auc = round(pr_val, 4)

        fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
        prec_c, rec_c, _ = precision_recall_curve(y_true, y_scores, pos_label=1)
        roc_curve_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        pr_curve_data = {"precision": prec_c.tolist(), "recall": rec_c.tolist()}

    return {
        "model_name": model_name,
        "is_reference_baseline": bool(is_reference_baseline),
        "positive_class": "Yes (1)",
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "roc_curve": roc_curve_data,
        "pr_curve": pr_curve_data,
    }


def evaluate_all_models(
    fitted_models: dict[str, dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Evaluate all fitted baseline models on the same held-out test set."""
    results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for model_name, info in fitted_models.items():
        res = evaluate_classifier(
            pipeline=info["pipeline"],
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            is_reference_baseline=info.get("is_reference_baseline", False),
        )
        results[model_name] = res
        m = res["metrics"]
        rows.append(
            {
                "model_name": model_name,
                "is_reference_baseline": res["is_reference_baseline"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
            }
        )

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["f1_score", "roc_auc"],
            ascending=[False, False],
            na_position="last",
        )
        .reset_index(drop=True)
    )
    return results, comparison_df
