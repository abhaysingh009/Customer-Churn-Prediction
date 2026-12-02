"""
Phase 6 CLI: Compute SHAP explainability for the Phase 5 revision_1 optimized model.

Usage:
    python scripts/run_shap.py

Outputs (all saved to reports/models/explainability/):
    - shap_feature_importance_bar.png
    - shap_summary_beeswarm.png
    - shap_waterfall_example.png
    - shap_importance.csv
    - shap_global_report.md
    - shap_computation_metadata.json
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import shap

# Ensure project root is on the path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test
from src.models.explainability import (
    compute_global_importance,
    compute_shap_values_for_churn,
    explain_individual_customer,
    load_authoritative_model_and_threshold,
)
from src.visualization.shap_charts import generate_static_shap_charts

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models" / "explainability"
SHAP_SAMPLE_SIZE = 500
RANDOM_STATE = 42


def main() -> int:
    print("=" * 65)
    print("Phase 6 — SHAP Explainability  (Customer Churn Intelligence)")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Step 1 — Load model and threshold
    # ------------------------------------------------------------------
    print("\n[1/6] Loading Phase 5 revision_1 model and threshold ...")
    pipeline, threshold = load_authoritative_model_and_threshold(MODEL_PATH, THRESHOLD_PATH)
    print(f"      Model   : {MODEL_PATH.name}")
    print(f"      Threshold: {threshold}")

    # ------------------------------------------------------------------
    # Step 2 — Load and preprocess dataset
    # ------------------------------------------------------------------
    print("\n[2/6] Loading and preprocessing real dataset ...")
    if not RAW_CSV.exists():
        print(f"ERROR: Dataset not found at '{RAW_CSV}'.")
        return 1

    raw_df = pd.read_csv(RAW_CSV)
    print(f"      Raw shape : {raw_df.shape}")

    cleaned_df, _ = clean_telco_data(raw_df)
    engineered_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(engineered_df)
    split = split_train_test(X, y, ids, test_size=0.2, random_state=RANDOM_STATE)
    X_train = split["X_train"]
    X_test = split["X_test"]
    y_test = split["y_test"]
    ids_test = split["ids_test"]
    print(f"      X_train   : {X_train.shape}  |  X_test: {X_test.shape}")

    # ------------------------------------------------------------------
    # Step 3 — Compute SHAP values on X_train sample
    # ------------------------------------------------------------------
    print(f"\n[3/6] Computing SHAP values (sample_size={SHAP_SAMPLE_SIZE}, random_state={RANDOM_STATE}) ...")
    shap_result = compute_shap_values_for_churn(
        pipeline, X_train, sample_size=SHAP_SAMPLE_SIZE, random_state=RANDOM_STATE
    )
    print(f"      SHAP matrix shape : {shap_result['shap_values'].shape}")
    print(f"      Feature count     : {len(shap_result['feature_names'])}")
    print(f"      Base value (Churn=Yes) : {shap_result['base_value']:.4f}")

    # ------------------------------------------------------------------
    # Step 4 — Global importance
    # ------------------------------------------------------------------
    print("\n[4/6] Computing global SHAP feature importance ...")
    importance_df = compute_global_importance(
        shap_result["shap_values"],
        shap_result["X_transformed"],
        shap_result["feature_names"],
        shap_result["readable_feature_names"],
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "shap_importance.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"      Saved importance CSV → {csv_path.relative_to(PROJECT_ROOT)}")
    print("      Top 10 features:")
    for _, row in importance_df.head(10).iterrows():
        print(f"        #{int(row['rank']):>2}  {row['feature_label']:<35}  "
              f"mean|SHAP|={row['mean_abs_shap']:.4f}  ({row['direction_summary'][:30]})")

    # ------------------------------------------------------------------
    # Step 5 — Individual customer example (first churned customer in test)
    # ------------------------------------------------------------------
    print("\n[5/6] Generating individual customer explanation ...")
    churned_mask = y_test == 1
    if churned_mask.any():
        example_idx = X_test[churned_mask].index[0]
    else:
        example_idx = X_test.index[0]

    example_row = X_test.loc[[example_idx]]
    example_id = str(ids_test.loc[example_idx]) if example_idx in ids_test.index else str(example_idx)

    individual = explain_individual_customer(
        pipeline, example_row, customer_id=example_id, threshold=threshold
    )
    print(f"      Customer ID            : {individual['customer_id']}")
    print(f"      Predicted probability  : {individual['predicted_probability']:.4f}")
    print(f"      Prediction at t={threshold} : {individual['predicted_class_at_threshold']}")
    print(f"      Top increasing factor  : "
          f"{individual['top_increasing_factors'][0]['feature_label'] if individual['top_increasing_factors'] else 'N/A'}")

    # ------------------------------------------------------------------
    # Step 6 — Static charts, metadata, and report
    # ------------------------------------------------------------------
    print("\n[6/6] Generating static charts and saving report artifacts ...")
    saved_pngs = generate_static_shap_charts(
        shap_result, importance_df, individual, output_dir=OUTPUT_DIR, max_display=15
    )
    for p in saved_pngs:
        print(f"      Saved → {p.relative_to(PROJECT_ROOT)}")

    # Metadata JSON
    meta = {
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "threshold_path": str(THRESHOLD_PATH.relative_to(PROJECT_ROOT)),
        "shap_version": shap.__version__,
        "sample_size": SHAP_SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "class_explained": "Churn = Yes (class index 1)",
        "output_scale": "probability",
        "n_features": int(shap_result["shap_values"].shape[1]),
        "base_value_churn_yes": round(float(shap_result["base_value"]), 6),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = OUTPUT_DIR / "shap_computation_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"      Saved metadata       → {meta_path.relative_to(PROJECT_ROOT)}")

    # Global report Markdown
    top10 = importance_df.head(10)
    md_lines = [
        "# SHAP Global Explainability Report — Phase 6",
        "",
        f"**Model:** `{MODEL_PATH.relative_to(PROJECT_ROOT)}`  ",
        f"**SHAP version:** `{shap.__version__}`  ",
        f"**Sample size (background):** {SHAP_SAMPLE_SIZE}  ",
        f"**Random state:** {RANDOM_STATE}  ",
        f"**Positive class explained:** Churn = Yes (class index 1)  ",
        f"**Output scale:** Predicted churn probability (`TreeExplainer` raw probability output)  ",
        f"**Base value (expected probability for Churn=Yes):** {shap_result['base_value']:.4f}  ",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
        "## Top 10 Features by Mean |SHAP Value|",
        "",
        "| Rank | Feature | Mean \\|SHAP\\| | Direction |",
        "|------|---------|--------------|-----------|",
    ]
    for _, row in top10.iterrows():
        md_lines.append(
            f"| {int(row['rank'])} | {row['feature_label']} | {row['mean_abs_shap']:.4f} | {row['direction_summary']} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## Interpretation Summary",
        "",
        "SHAP (SHapley Additive exPlanations) values quantify each feature's marginal "
        "contribution to shifting the model output from the base value toward the final "
        "predicted churn probability for a given customer.",
        "",
        "Key findings:",
    ]

    top3 = top10.head(3)
    for _, row in top3.iterrows():
        md_lines.append(
            f"- **{row['feature_label']}** (mean|SHAP|={row['mean_abs_shap']:.4f}): "
            f"{row['direction_summary']}."
        )

    md_lines += [
        "",
        "> **Disclaimer:** SHAP values explain model outputs, not causal behavior. "
        "Correlations observed here reflect patterns in historical data and do not "
        "imply that changing a feature value will deterministically change churn.",
        "",
    ]

    report_path = OUTPUT_DIR / "shap_global_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"      Saved report         → {report_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 65)
    print("Phase 6 SHAP explainability complete.")
    print(f"All artifacts saved to: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}/")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
