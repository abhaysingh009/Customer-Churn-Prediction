"""CLI script to train, evaluate, and compare Phase 4 baseline ML models."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.evaluation.metrics import evaluate_all_models
from src.features.engineering import add_engineered_features
from src.models.baseline import save_baseline_artifacts, train_baseline_models
from src.preprocessing.pipeline import (
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)
from src.visualization.model_evaluation import generate_baseline_charts

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "baseline"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "baseline"


def _format_baseline_report(
    comparison_df: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    split_data: dict[str, Any],
) -> str:
    """Build a data-driven Markdown report from actual evaluation outputs."""
    tr = split_data["train_distribution"]
    te = split_data["test_distribution"]

    non_dummy = comparison_df[~comparison_df["is_reference_baseline"]].copy()
    best_recall_row = non_dummy.sort_values("recall", ascending=False).iloc[0]
    best_f1_row = non_dummy.sort_values("f1_score", ascending=False).iloc[0]
    best_auc_row = non_dummy.sort_values("roc_auc", ascending=False).iloc[0]
    dummy_row = comparison_df[comparison_df["is_reference_baseline"]].iloc[0]

    lines: list[str] = [
        "# Phase 4: Baseline Machine Learning Evaluation Report",
        "",
        "## 1. Project & Dataset Overview",
        "- **Dataset:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`)",
        "- **Positive Class:** `Churn = Yes` (`1`)",
        "- **Split:** 80% Train / 20% Test, stratified on `Churn`, `random_state=42`",
        f"- **Train Set:** {tr['total']:,} rows (No=0: {tr['class_0_no']:,}, Yes=1: {tr['class_1_yes']:,}, Churn Rate: {tr['churn_rate_pct']}%)",
        f"- **Test Set:** {te['total']:,} rows (No=0: {te['class_0_no']:,}, Yes=1: {te['class_1_yes']:,}, Churn Rate: {te['churn_rate_pct']}%)",
        "",
        "## 2. Baseline Models",
        "- **Dummy Classifier (`most_frequent`):** Reference baseline; always predicts `No (0)`.",
        "- **Logistic Regression (`max_iter=1000`):** Linear baseline with standard class weighting.",
        "- **Decision Tree:** Default single-tree baseline (`random_state=42`).",
        "- **Random Forest (`n_estimators=100`):** Bagged ensemble baseline (`random_state=42`).",
        "",
        "## 3. Model Comparison Table (Held-Out Test Set)",
        "| Model | Reference | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison_df.iterrows():
        ref_lbl = "Yes" if r["is_reference_baseline"] else "No"
        lines.append(
            f"| {r['model_name']} | {ref_lbl} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} |"
        )

    lines.extend(["", "## 4. Confusion Matrices (Test Set, n = {:,})".format(te["total"])])
    for model_name, res in results.items():
        cm = res["confusion_matrix"]
        tn, fp = cm[0]
        fn, tp = cm[1]
        lines.append(
            f"- **{model_name}:** TN={tn}, FP={fp}, FN={fn}, TP={tp} "
            f"(Detected {tp}/{tp + fn} churners)"
        )

    lines.extend([
        "",
        "## 5. Key Findings",
        f"- **Highest Churn Recall & Most Churners Detected:** `{best_recall_row['model_name']}` "
        f"(Recall = {best_recall_row['recall']:.4f}, F1 = {best_recall_row['f1_score']:.4f}).",
        f"- **Best F1-Score:** `{best_f1_row['model_name']}` (F1 = {best_f1_row['f1_score']:.4f}).",
        f"- **Best ROC-AUC:** `{best_auc_row['model_name']}` (ROC-AUC = {best_auc_row['roc_auc']:.4f}).",
        f"- **Why Accuracy Is Misleading:** The Dummy Classifier achieves **{dummy_row['accuracy']:.4f}** "
        f"accuracy simply by predicting `No` for every customer, resulting in **0.0000 recall** and "
        f"**0.0000 F1** for the churn class (`Yes`).",
        "- **Precision–Recall Trade-off:** Models with higher recall catch more actual churners (fewer false "
        "negatives) at the cost of some false positives, whereas conservative thresholds/models yield higher "
        "precision but miss more churning customers.",
        "",
        "## 6. Limitations & Next Steps",
        "- These are untuned baseline models with default class weights and standard `0.50` decision thresholds.",
        "- Next phase: Class-imbalance handling experiments, hyperparameter tuning via cross-validation, "
        "threshold analysis, and SHAP explainability.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    """Execute Phase 4 baseline training, evaluation, and artifact export."""
    if not DEFAULT_DATASET_PATH.exists():
        print(f"Error: Dataset not found at '{DEFAULT_DATASET_PATH}'.", file=sys.stderr)
        return 1

    raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
    cleaned_df, _ = clean_telco_data(raw_df)
    featured_df = add_engineered_features(cleaned_df)
    X, y, customer_ids = separate_features_target_ids(featured_df)
    feature_lists = get_feature_lists(X)

    split_data = split_train_test(X, y, customer_ids, test_size=0.2, random_state=42)
    X_train, X_test = split_data["X_train"], split_data["X_test"]
    y_train, y_test = split_data["y_train"], split_data["y_test"]

    fitted_models = train_baseline_models(
        X_train=X_train,
        y_train=y_train,
        feature_lists=feature_lists,
        random_state=42,
    )
    results, comparison_df = evaluate_all_models(fitted_models, X_test, y_test)

    # Verification checks on evaluation outputs
    for model_name, res in results.items():
        cm_sum = int(np.sum(res["confusion_matrix"]))
        assert cm_sum == len(y_test), f"{model_name} CM sum {cm_sum} != {len(y_test)}"
        for m_name, m_val in res["metrics"].items():
            assert m_val is not None and math.isfinite(m_val), f"{model_name} {m_name} invalid: {m_val}"

    DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DEFAULT_REPORTS_DIR / "baseline_model_comparison.csv"
    json_path = DEFAULT_REPORTS_DIR / "baseline_metrics.json"
    md_path = DEFAULT_REPORTS_DIR / "baseline_report.md"

    comparison_df.to_csv(csv_path, index=False)
    # Strip large curve point arrays from JSON summary for compactness while keeping full metrics
    metrics_export = {
        name: {
            "model_name": res["model_name"],
            "is_reference_baseline": res["is_reference_baseline"],
            "positive_class": res["positive_class"],
            "metrics": res["metrics"],
            "confusion_matrix": res["confusion_matrix"],
            "classification_report": res["classification_report"],
        }
        for name, res in results.items()
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2)

    md_path.write_text(_format_baseline_report(comparison_df, results, split_data), encoding="utf-8")
    chart_paths = generate_baseline_charts(results, comparison_df, y_test, DEFAULT_REPORTS_DIR)

    split_meta = {
        "test_size": split_data["test_size"],
        "random_state": split_data["random_state"],
        "train_distribution": split_data["train_distribution"],
        "test_distribution": split_data["test_distribution"],
    }
    artifact_paths = save_baseline_artifacts(
        fitted_models=fitted_models,
        evaluation_metrics=metrics_export,
        dataset_name=DEFAULT_DATASET_PATH.name,
        feature_lists=feature_lists,
        split_info=split_meta,
        random_state=42,
        output_dir=DEFAULT_MODELS_DIR,
    )

    print("=== Phase 4 Baseline Modeling Completed ===")
    print(comparison_df.to_string(index=False))
    print(f"\nReports saved to: {DEFAULT_REPORTS_DIR} ({len(chart_paths)} charts + CSV/JSON/MD)")
    print(f"Model artifacts saved to: {DEFAULT_MODELS_DIR} ({len(artifact_paths)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
