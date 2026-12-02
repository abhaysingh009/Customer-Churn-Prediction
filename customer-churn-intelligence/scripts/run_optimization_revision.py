"""CLI script for Phase 5 Audit & Correction (revision_1)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.optimization import run_hyperparameter_tuning
from src.models.optimization_revision import (
    refit_and_evaluate_revision,
    save_revision_artifacts,
    select_threshold_on_validation,
    split_dev_validation,
)
from src.preprocessing.pipeline import (
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASELINE_METRICS_JSON = PROJECT_ROOT / "reports" / "models" / "baseline" / "baseline_metrics.json"
REV_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "optimization" / "revision_1"
REV_MODELS_DIR = PROJECT_ROOT / "models" / "optimized" / "revision_1"


def _format_revision_report(
    rf_audit: dict[str, Any],
    dev_val: dict[str, Any],
    cv_summary_df: pd.DataFrame,
    best_model_name: str,
    best_params: dict[str, Any],
    threshold_summary: dict[str, Any],
    selected_threshold: float,
    comparison_df: pd.DataFrame,
    refit_eval: dict[str, dict[str, Any]],
    runtime_sec: float,
) -> str:
    dev_d = dev_val["dev_distribution"]
    val_d = dev_val["val_distribution"]
    v05 = threshold_summary["reference_050"]
    v_sel = threshold_summary["best_f1_threshold"]

    lines: list[str] = [
        "# Phase 5 Audit & Correction Report (`revision_1`)",
        "",
        "## 1. Audit of Phase 4 Random Forest Discrepancy",
        "- **Authoritative Phase 4 RF Baseline (`reports/models/baseline/baseline_metrics.json`):** "
        f"Accuracy = `{rf_audit['authoritative_metrics']['accuracy']:.4f}`, "
        f"Precision = `{rf_audit['authoritative_metrics']['precision']:.4f}`, "
        f"Recall = `{rf_audit['authoritative_metrics']['recall']:.4f}`, "
        f"F1 = `{rf_audit['authoritative_metrics']['f1_score']:.4f}`, "
        f"ROC-AUC = `{rf_audit['authoritative_metrics']['roc_auc']:.4f}`, "
        f"PR-AUC = `{rf_audit['authoritative_metrics']['pr_auc']:.4f}`, "
        f"CM = `{rf_audit['authoritative_cm']}`.",
        "- **Root Cause of Phase 5 Discrepancy (`0.7736`, `[[910, 125], [194, 180]]`):** "
        "In `scikit-learn`, `RandomForestClassifier.predict()` assigns class `1` when `p > 0.50` "
        "(exact `p == 0.50` ties from 100 trees go to class `0`), whereas Phase 5's "
        "`evaluate_pipeline_at_threshold(..., 0.50)` used `p >= 0.50` (7 tie rows shifted to class `1`).",
        "- **Resolution:** Preserved all Phase 4 files untouched and used the authoritative Phase 4 "
        "saved metrics directly in `revision_1` comparisons.",
        "",
        "## 2. Corrected Threshold-Selection Methodology",
        "- Carved a dedicated stratified 80/20 split from the original training set (`n = 5,634`, `random_state = 42`):",
        f"  - **Model-Development Subset (`X_dev`):** {dev_d['total']:,} rows "
        f"(No=0: {dev_d['class_0_no']:,}, Yes=1: {dev_d['class_1_yes']:,}, Churn Rate: {dev_d['churn_rate_pct']}%)",
        f"  - **Threshold-Validation Subset (`X_val`):** {val_d['total']:,} rows "
        f"(No=0: {val_d['class_0_no']:,}, Yes=1: {val_d['class_1_yes']:,}, Churn Rate: {val_d['churn_rate_pct']}%)",
        "- **Original Held-Out Test Set (`n = 1,409`):** Completely excluded from tuning and threshold selection.",
        f"- **Runtime:** {runtime_sec:.2f} seconds.",
        "",
        "## 3. Hyperparameter Tuning (5-Fold CV on `X_dev` Only)",
        "| Model | Best Params | CV F1 (± std) | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in cv_summary_df.iterrows():
        lines.append(
            f"| {r['model_name']} | `{json.dumps(r['best_params'])}` | {r['cv_f1_mean']:.4f} (±{r['cv_f1_std']:.4f}) | "
            f"{r['cv_recall_mean']:.4f} | {r['cv_precision_mean']:.4f} | {r['cv_roc_auc_mean']:.4f} | {r['cv_pr_auc_mean']:.4f} |"
        )
    lines.append(f"\n- **Selected Tuned Model:** `{best_model_name}` with `{json.dumps(best_params)}`")

    lines.extend([
        "",
        "## 4. Dedicated Validation Set Threshold Analysis (`X_val`, n = 1,127)",
        f"- **Reference Threshold `0.50`:** Accuracy = {v05['accuracy']:.4f}, Precision = {v05['precision']:.4f}, "
        f"Recall = {v05['recall']:.4f}, F1 = {v05['f1_score']:.4f}, FP = {int(v05['fp'])}, FN = {int(v05['fn'])}",
        f"- **Selected Threshold `{selected_threshold:.2f}` (Max Validation F1):** Accuracy = {v_sel['accuracy']:.4f}, "
        f"Precision = {v_sel['precision']:.4f}, Recall = {v_sel['recall']:.4f}, F1 = {v_sel['f1_score']:.4f}, "
        f"FP = {int(v_sel['fp'])}, FN = {int(v_sel['fn'])}",
    ])
    for key, lbl in [("recall_ge_60", ">= 60% Recall"), ("recall_ge_70", ">= 70% Recall"), ("recall_ge_80", ">= 80% Recall")]:
        row = threshold_summary[key]
        if row:
            lines.append(
                f"- **Validation {lbl}:** threshold `{row['threshold']:.2f}` "
                f"(Recall={row['recall']:.4f}, Precision={row['precision']:.4f}, F1={row['f1_score']:.4f})"
            )
        else:
            lines.append(f"- **Validation {lbl}:** Not achievable in [0.10, 0.90].")

    lines.extend([
        "",
        "## 5. Final Refitted Model Evaluation on Held-Out Test Set (`n = 1,409`)",
        "The selected pipeline was refitted on the **full training set (`n = 5,634`)** and evaluated once on `X_test`.",
        "",
        "| Model Configuration | Threshold | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in comparison_df.iterrows():
        lines.append(
            f"| {r['model_label']} | {r['threshold']:.2f} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} |"
        )

    lines.extend(["", "**Confusion Matrices (Held-Out Test Set):**"])
    for lbl, res in refit_eval.items():
        cm = res["confusion_matrix"]
        lines.append(f"- **{lbl} (`t={res['threshold']:.2f}`):** TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

    lines.extend([
        "",
        "## 6. Limitations & Probability Transfer Note",
        "- The threshold was selected on a model trained on `X_dev` (`4,507` rows) and then applied to a "
        "model refitted on full `X_train` (`5,634` rows). Because training size and fitted coefficients/probabilities "
        "shift slightly on refit, the validation threshold is not guaranteed to generalize identically.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    """Run Phase 5 revision_1 audit and correction workflow."""
    t0 = time.perf_counter()
    if not DEFAULT_DATASET_PATH.exists() or not BASELINE_METRICS_JSON.exists():
        print("Error: Required dataset or Phase 4 baseline_metrics.json not found.", file=sys.stderr)
        return 1

    with BASELINE_METRICS_JSON.open("r", encoding="utf-8") as f:
        phase4_metrics = json.load(f)

    rf_auth = phase4_metrics["Random Forest"]
    lr_auth = phase4_metrics["Logistic Regression"]

    raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
    cleaned_df, _ = clean_telco_data(raw_df)
    featured_df = add_engineered_features(cleaned_df)
    X, y, customer_ids = separate_features_target_ids(featured_df)
    feature_lists = get_feature_lists(X)

    # Original 80/20 split (X_test remains untouched until final evaluation)
    split_data = split_train_test(X, y, customer_ids, test_size=0.2, random_state=42)
    X_train, X_test = split_data["X_train"], split_data["X_test"]
    y_train, y_test = split_data["y_train"], split_data["y_test"]

    # Carve 80/20 dev/validation from X_train only
    dev_val = split_dev_validation(X_train, y_train, val_size=0.2, random_state=42)

    # Tune strictly on X_dev, y_dev
    tuning_out = run_hyperparameter_tuning(
        dev_val["X_dev"], dev_val["y_dev"], feature_lists, random_state=42
    )
    cv_summary_df = tuning_out["cv_summary_df"]
    best_model_name = tuning_out["best_model_name"]
    best_params = tuning_out["tuned_models"][best_model_name]["summary"]["best_params"]
    fitted_dev_pipeline = tuning_out["tuned_models"][best_model_name]["best_estimator"]

    # Threshold selection strictly on X_val, y_val
    threshold_df, threshold_summary = select_threshold_on_validation(
        fitted_dev_pipeline, dev_val["X_val"], dev_val["y_val"]
    )
    selected_threshold = float(threshold_summary["best_f1_threshold"]["threshold"])

    # Refit on full X_train (n=5,634) and evaluate once on X_test (n=1,409)
    refitted_pipeline, refit_eval = refit_and_evaluate_revision(
        fitted_dev_pipeline, X_train, y_train, X_test, y_test, selected_threshold
    )

    comp_rows = [
        {
            "model_label": "Phase 4 LR Baseline (Authoritative)",
            "threshold": 0.50,
            **lr_auth["metrics"],
        },
        {
            "model_label": "Phase 4 RF Baseline (Authoritative)",
            "threshold": 0.50,
            **rf_auth["metrics"],
        },
    ]
    for lbl, res in refit_eval.items():
        comp_rows.append(
            {
                "model_label": lbl,
                "threshold": res["threshold"],
                **res["threshold_dependent_metrics"],
                **res["threshold_independent_metrics"],
            }
        )
    comparison_df = pd.DataFrame(comp_rows)
    runtime_sec = round(time.perf_counter() - t0, 2)

    REV_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_summary_df.to_csv(REV_REPORTS_DIR / "dev_cv_summary.csv", index=False)
    threshold_df.to_csv(REV_REPORTS_DIR / "validation_threshold_analysis.csv", index=False)
    comparison_df.to_csv(REV_REPORTS_DIR / "revision_1_test_comparison.csv", index=False)

    rf_audit = {
        "authoritative_metrics": rf_auth["metrics"],
        "authoritative_cm": rf_auth["confusion_matrix"],
        "discrepancy_cause": "RandomForestClassifier.predict() uses p > 0.50 while threshold helper used p >= 0.50 (7 tie rows).",
    }

    meta_json = {
        "runtime_seconds": runtime_sec,
        "rf_baseline_audit": rf_audit,
        "dev_distribution": dev_val["dev_distribution"],
        "val_distribution": dev_val["val_distribution"],
        "best_model_name": best_model_name,
        "best_params": best_params,
        "selected_threshold": selected_threshold,
        "threshold_summary": threshold_summary,
        "refit_test_evaluation": refit_eval,
    }
    with (REV_REPORTS_DIR / "revision_1_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2)

    report_md = _format_revision_report(
        rf_audit=rf_audit,
        dev_val=dev_val,
        cv_summary_df=cv_summary_df,
        best_model_name=best_model_name,
        best_params=best_params,
        threshold_summary=threshold_summary,
        selected_threshold=selected_threshold,
        comparison_df=comparison_df,
        refit_eval=refit_eval,
        runtime_sec=runtime_sec,
    )
    (REV_REPORTS_DIR / "revision_1_report.md").write_text(report_md, encoding="utf-8")

    save_revision_artifacts(
        best_model_name=best_model_name,
        refitted_pipeline=refitted_pipeline,
        selected_threshold=selected_threshold,
        metadata=meta_json,
        output_dir=REV_MODELS_DIR,
    )

    print(f"=== Phase 5 Revision 1 Completed in {runtime_sec:.2f}s ===")
    print(f"Best Tuned Model (on X_dev): {best_model_name} | Params: {best_params}")
    print(f"Selected Validation Threshold: {selected_threshold:.2f}")
    print("\nFinal Comparison:")
    print(comparison_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
