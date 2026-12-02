"""CLI script to run Phase 5 class-weight, CV tuning, threshold analysis, and final evaluation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.optimization import (
    analyze_thresholds_oof,
    evaluate_pipeline_at_threshold,
    run_class_weight_experiment,
    run_hyperparameter_tuning,
    save_optimized_artifacts,
)
from src.preprocessing.pipeline import (
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)
from src.visualization.optimization_charts import generate_optimization_charts

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASELINE_MODELS_DIR = PROJECT_ROOT / "models" / "baseline"
OPT_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "optimization"
OPT_MODELS_DIR = PROJECT_ROOT / "models" / "optimized"


def _format_optimization_report(
    cw_df: pd.DataFrame,
    cv_summary_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    threshold_summary: dict[str, Any],
    final_df: pd.DataFrame,
    final_results: dict[str, dict[str, Any]],
    best_model_name: str,
    selected_threshold: float,
    runtime_sec: float,
) -> str:
    """Generate a factual Markdown report from actual Phase 5 experiment results."""
    lines: list[str] = [
        "# Phase 5: Model Improvement, Tuning & Threshold Analysis Report",
        "",
        "## 1. Experiment Design & Leakage Prevention",
        "- **Training Set Only:** All class-weight comparisons, 5-fold `StratifiedKFold(shuffle=True, random_state=42)` "
        "GridSearchCV tuning, and out-of-fold (OOF) threshold analysis were executed strictly on the 80% training split (`n = 5,634`).",
        "- **Held-Out Test Set (`n = 1,409`):** Evaluated **once** at the end after model and threshold selection.",
        "- **Pipeline Isolation:** Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fitted inside each CV fold.",
        f"- **Total Experiment Runtime:** {runtime_sec:.2f} seconds.",
        "",
        "## 2. Experiment A — Class Imbalance Handling (`class_weight='balanced'`)",
        "| Model Family | Class Weight | CV Precision | CV Recall | CV F1 (± std) | CV ROC-AUC | CV PR-AUC | OOF FP | OOF FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in cw_df.iterrows():
        lines.append(
            f"| {r['model_family']} | {r['class_weight']} | {r['cv_precision_mean']:.4f} | "
            f"{r['cv_recall_mean']:.4f} | {r['cv_f1_mean']:.4f} (±{r['cv_f1_std']:.4f}) | "
            f"{r['cv_roc_auc_mean']:.4f} | {r['cv_pr_auc_mean']:.4f} | {r['oof_fp']} | {r['oof_fn']} |"
        )

    lines.extend([
        "",
        "## 3. Experiment B — Hyperparameter Tuning (5-Fold Training CV, Primary Metric: F1)",
        "| Model | Best Params | CV F1 (± std) | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | Candidates | Fit Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in cv_summary_df.iterrows():
        lines.append(
            f"| {r['model_name']} | `{json.dumps(r['best_params'])}` | {r['cv_f1_mean']:.4f} (±{r['cv_f1_std']:.4f}) | "
            f"{r['cv_recall_mean']:.4f} | {r['cv_precision_mean']:.4f} | {r['cv_roc_auc_mean']:.4f} | "
            f"{r['cv_pr_auc_mean']:.4f} | {r['n_candidates']} | {r['fit_seconds']:.2f} |"
        )
    lines.append(f"\n- **Selected Best Tuned Model (Highest Mean CV F1):** `{best_model_name}`")

    lines.extend([
        "",
        "## 4. Experiment C — Decision Threshold Analysis (Training OOF Predictions)",
        f"- **Method:** {threshold_summary['method']}.",
        "- **Limitation:** Using OOF predictions from the same 5-fold CV framework used for tuning can slightly "
        "optimistically align threshold selection with the training folds; generalization is checked on the held-out test set.",
        f"- **Best OOF F1 Threshold:** `{selected_threshold:.2f}` (F1 = {threshold_summary['best_f1_threshold']['f1_score']:.4f}, "
        f"Recall = {threshold_summary['best_f1_threshold']['recall']:.4f}, Precision = {threshold_summary['best_f1_threshold']['precision']:.4f})",
    ])
    if threshold_summary["reference_050"]:
        r05 = threshold_summary["reference_050"]
        lines.append(
            f"- **Reference Threshold `0.50`:** F1 = {r05['f1_score']:.4f}, Recall = {r05['recall']:.4f}, Precision = {r05['precision']:.4f}"
        )
    for target_key, label in [("recall_ge_60", ">= 60% Recall"), ("recall_ge_70", ">= 70% Recall"), ("recall_ge_80", ">= 80% Recall")]:
        row = threshold_summary[target_key]
        if row:
            lines.append(
                f"- **Threshold for {label}:** `{row['threshold']:.2f}` "
                f"(Recall = {row['recall']:.4f}, Precision = {row['precision']:.4f}, F1 = {row['f1_score']:.4f})"
            )
        else:
            lines.append(f"- **Threshold for {label}:** Not achievable across [0.10, 0.90].")

    lines.extend([
        "",
        "## 5. Final Held-Out Test Set Evaluation (n = 1,409)",
        "Threshold-dependent metrics (`Accuracy`, `Precision`, `Recall`, `F1`) change with the decision cutoff, "
        "whereas ranking metrics (`ROC-AUC`, `PR-AUC`) are invariant to the decision threshold.",
        "",
        "| Model Configuration | Threshold | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in final_df.iterrows():
        lines.append(
            f"| {r['model_label']} | {r['threshold']:.2f} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} |"
        )

    lines.extend(["", "## 6. Held-Out Confusion Matrices"])
    for label, res in final_results.items():
        cm = res["confusion_matrix"]
        lines.append(
            f"- **{label} (`t={res['threshold']:.2f}`):** TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}"
        )

    lines.extend([
        "",
        "## 7. Limitations & Next Steps",
        "- No statistical significance test was run between Phase 4 and Phase 5 configurations.",
        "- Next phase: Model explainability (SHAP global/local feature attributions) and customer risk stratification.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    """Run Phase 5 experiments and export reports and optimized artifacts."""
    t_start = time.perf_counter()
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

    # Experiment A: Class weighting comparison (training CV only)
    cw_df = run_class_weight_experiment(X_train, y_train, feature_lists, random_state=42)

    # Experiment B: Hyperparameter tuning (training CV only)
    tuning_out = run_hyperparameter_tuning(X_train, y_train, feature_lists, random_state=42)
    cv_summary_df = tuning_out["cv_summary_df"]
    all_cv_df = tuning_out["all_cv_df"]
    best_model_name = tuning_out["best_model_name"]
    best_pipeline = tuning_out["tuned_models"][best_model_name]["best_estimator"]

    # Identify best class-balanced candidate from Experiment A
    balanced_only = cw_df[cw_df["class_weight"] == "Balanced"].sort_values("cv_f1_mean", ascending=False)
    best_balanced_family = str(balanced_only.iloc[0]["model_family"])
    best_balanced_pipeline = tuning_out["tuned_models"][best_balanced_family]["best_estimator"]

    # Experiment C: Decision threshold analysis (training OOF only)
    threshold_df, threshold_summary = analyze_thresholds_oof(
        best_pipeline, X_train, y_train, random_state=42
    )
    selected_threshold = float(threshold_summary["best_f1_threshold"]["threshold"])

    # Final single held-out test evaluation
    lr_baseline = joblib.load(BASELINE_MODELS_DIR / "logistic_regression.joblib")
    rf_baseline = joblib.load(BASELINE_MODELS_DIR / "random_forest.joblib")

    eval_candidates: list[tuple[str, Any, float]] = [
        ("Phase 4 LR Baseline @ 0.50", lr_baseline, 0.50),
        ("Phase 4 RF Baseline @ 0.50", rf_baseline, 0.50),
        ("Tuned Best @ 0.50", best_pipeline, 0.50),
        ("Tuned Best @ Selected Threshold", best_pipeline, selected_threshold),
    ]
    if best_balanced_family != best_model_name:
        eval_candidates.append(
            (f"Balanced Candidate ({best_balanced_family}) @ 0.50", best_balanced_pipeline, 0.50)
        )

    final_results: dict[str, dict[str, Any]] = {}
    final_rows: list[dict[str, Any]] = []
    for label, pipe, thresh in eval_candidates:
        res = evaluate_pipeline_at_threshold(pipe, X_test, y_test, thresh, label)
        final_results[label] = res
        td = res["threshold_dependent_metrics"]
        ti = res["threshold_independent_metrics"]
        final_rows.append(
            {
                "model_label": label,
                "threshold": res["threshold"],
                "accuracy": td["accuracy"],
                "precision": td["precision"],
                "recall": td["recall"],
                "f1_score": td["f1_score"],
                "roc_auc": ti["roc_auc"],
                "pr_auc": ti["pr_auc"],
            }
        )

    final_df = pd.DataFrame(final_rows)
    total_runtime = round(time.perf_counter() - t_start, 2)

    OPT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cw_df.to_csv(OPT_REPORTS_DIR / "class_weight_comparison.csv", index=False)
    cv_summary_df.to_csv(OPT_REPORTS_DIR / "cv_summary.csv", index=False)
    all_cv_df.to_csv(OPT_REPORTS_DIR / "cv_all_results.csv", index=False)
    threshold_df.to_csv(OPT_REPORTS_DIR / "threshold_analysis.csv", index=False)
    final_df.to_csv(OPT_REPORTS_DIR / "final_test_comparison.csv", index=False)

    summary_json = {
        "runtime_seconds": total_runtime,
        "best_tuned_model": best_model_name,
        "best_params": tuning_out["tuned_models"][best_model_name]["summary"]["best_params"],
        "selected_threshold": selected_threshold,
        "threshold_summary": threshold_summary,
        "final_test_results": final_results,
    }
    with (OPT_REPORTS_DIR / "selected_model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    report_md = _format_optimization_report(
        cw_df=cw_df,
        cv_summary_df=cv_summary_df,
        threshold_df=threshold_df,
        threshold_summary=threshold_summary,
        final_df=final_df,
        final_results=final_results,
        best_model_name=best_model_name,
        selected_threshold=selected_threshold,
        runtime_sec=total_runtime,
    )
    (OPT_REPORTS_DIR / "optimization_report.md").write_text(report_md, encoding="utf-8")

    chart_paths = generate_optimization_charts(
        class_weight_df=cw_df,
        cv_summary_df=cv_summary_df,
        threshold_df=threshold_df,
        selected_threshold=selected_threshold,
        final_comparison_df=final_df,
        final_results=final_results,
        output_dir=OPT_REPORTS_DIR,
    )

    artifact_paths = save_optimized_artifacts(
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        selected_threshold=selected_threshold,
        balanced_candidate_name=best_balanced_family,
        balanced_pipeline=best_balanced_pipeline,
        metadata=summary_json,
        output_dir=OPT_MODELS_DIR,
    )

    print(f"=== Phase 5 Optimization Completed in {total_runtime:.2f}s ===")
    print(f"Best Tuned Model: {best_model_name} | Selected Threshold: {selected_threshold:.2f}")
    print("\nFinal Held-Out Test Comparison:")
    print(final_df.to_string(index=False))
    print(f"\nReports saved to: {OPT_REPORTS_DIR} ({len(chart_paths)} charts + CSV/JSON/MD)")
    print(f"Optimized artifacts saved to: {OPT_MODELS_DIR} ({len(artifact_paths)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
