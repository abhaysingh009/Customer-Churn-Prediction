"""Phase 7 CLI: Customer Risk Stratification on the held-out test set.

Usage:
    python scripts/run_risk_stratification.py

Outputs (saved to reports/models/risk_stratification/):
    - risk_segment_summary.csv
    - contract_by_risk_summary.csv
    - scored_customers_test.csv
    - risk_distribution_counts_pct.png
    - risk_vs_tenure_and_charges.png
    - contract_by_risk_segment.png
    - risk_stratification_report.md
    - risk_stratification_metadata.json
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.risk_stratification import (
    DEFAULT_LOW_RISK_MAX,
    analyze_risk_distribution,
    load_risk_model_and_thresholds,
    score_customer_risk,
)
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test
from src.visualization.risk_charts import generate_static_risk_charts

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models" / "risk_stratification"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main() -> int:
    print("=" * 68)
    print("Phase 7 — Customer Risk Stratification (Held-Out Test Evaluation)")
    print("=" * 68)

    # 1. Load authoritative Phase 5 revision_1 model and thresholds
    print("\n[1/5] Loading Phase 5 revision_1 model and risk thresholds ...")
    pipeline, thresholds = load_risk_model_and_thresholds(
        MODEL_PATH, THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
    )
    print(f"      Model       : {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(
        f"      Boundaries  : Low < {thresholds.low_max:.2f} | "
        f"Medium [{thresholds.low_max:.2f}, {thresholds.high_min:.2f}) | "
        f"High >= {thresholds.high_min:.2f}"
    )

    # 2. Load raw data, clean, engineer features, and extract held-out test split
    print("\n[2/5] Loading dataset and extracting held-out test split ...")
    if not RAW_CSV.exists():
        print(f"ERROR: Dataset not found at '{RAW_CSV}'.")
        return 1

    raw_df = pd.read_csv(RAW_CSV)
    cleaned_df, _ = clean_telco_data(raw_df)
    engineered_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(engineered_df)
    split = split_train_test(X, y, ids, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    X_test = split["X_test"]
    y_test = split["y_test"]
    ids_test = split["ids_test"]
    print(f"      Held-out test rows : {len(X_test):,} (random_state={RANDOM_STATE}, test_size={TEST_SIZE})")

    # 3. Score held-out test customers
    print("\n[3/5] Scoring held-out test customers and assigning risk segments ...")
    scored_test = score_customer_risk(
        pipeline,
        X_test,
        customer_ids=ids_test,
        actual_churn=y_test,
        thresholds=thresholds,
    )
    analysis = analyze_risk_distribution(scored_test)
    seg_df = analysis["segment_summary_df"]
    contract_df = analysis["contract_distribution_df"]

    print(f"      Total scored       : {analysis['total_customers']:,}")
    print(f"      Overall avg prob   : {analysis['overall_avg_churn_probability_pct']:.2f}%")
    for _, r in seg_df.iterrows():
        actual_str = f" | actual churn={r['actual_churn_rate_pct']:.2f}%" if "actual_churn_rate_pct" in r else ""
        print(
            f"      - {r['risk_level']:<11}: {int(r['customer_count']):>4} ({r['customer_pct']:>5.2f}%) "
            f"| avg prob={r['avg_churn_probability_pct']:.2f}%{actual_str}"
        )

    # 4. Save CSVs and static charts
    print("\n[4/5] Saving CSVs and static charts ...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_csv = OUTPUT_DIR / "risk_segment_summary.csv"
    con_csv = OUTPUT_DIR / "contract_by_risk_summary.csv"
    scored_csv = OUTPUT_DIR / "scored_customers_test.csv"

    seg_df.to_csv(seg_csv, index=False)
    contract_df.to_csv(con_csv, index=False)
    scored_test.to_csv(scored_csv, index=False)
    print(f"      Saved → {seg_csv.relative_to(PROJECT_ROOT)}")
    print(f"      Saved → {con_csv.relative_to(PROJECT_ROOT)}")
    print(f"      Saved → {scored_csv.relative_to(PROJECT_ROOT)}")

    saved_pngs = generate_static_risk_charts(scored_test, analysis, output_dir=OUTPUT_DIR)
    for p in saved_pngs:
        print(f"      Saved → {p.relative_to(PROJECT_ROOT)}")

    # 5. Save Metadata JSON & Markdown Report
    print("\n[5/5] Saving metadata JSON and Markdown report ...")
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    metadata = {
        "model_artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "threshold_artifact": str(THRESHOLD_PATH.relative_to(PROJECT_ROOT)),
        "risk_boundaries": {
            "Low Risk": f"[0.00, {thresholds.low_max:.2f})",
            "Medium Risk": f"[{thresholds.low_max:.2f}, {thresholds.high_min:.2f})",
            "High Risk": f"[{thresholds.high_min:.2f}, 1.00]",
        },
        "low_max": thresholds.low_max,
        "high_min": thresholds.high_min,
        "boundary_notes": (
            "High-risk boundary (0.60) is aligned with Phase 5 revision_1 selected classification "
            "threshold. Low/medium boundary (0.30) is an initial business rule, not tuned on test data."
        ),
        "dataset_used": str(RAW_CSV.relative_to(PROJECT_ROOT)),
        "evaluation_split": "held_out_test_set",
        "sample_size": int(len(scored_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "positive_class_explained": "Churn = Yes (class index 1)",
        "overall_avg_churn_probability": analysis["overall_avg_churn_probability"],
        "counts_by_risk": analysis["counts_by_risk"],
        "pcts_by_risk": analysis["pcts_by_risk"],
        "timestamp_utc": timestamp_utc,
    }
    meta_path = OUTPUT_DIR / "risk_stratification_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"      Saved → {meta_path.relative_to(PROJECT_ROOT)}")

    # Markdown report
    lines = [
        "# Customer Risk Stratification Report — Phase 7",
        "",
        f"**Model:** `{MODEL_PATH.relative_to(PROJECT_ROOT)}` (Phase 5 `revision_1` Random Forest)  ",
        f"**Evaluation Sample:** Held-out stratified test set (`n = {len(scored_test):,}`, `random_state = {RANDOM_STATE}`)  ",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
        "## 1. Risk Segmentation Rules",
        "",
        "| Risk Segment | Probability Range | Rule Basis |",
        "|---|---|---|",
        f"| Low Risk | `0.00` – `{thresholds.low_max - 0.0001:.4f}` (`< {thresholds.low_max:.2f}`) | Initial business rule |",
        f"| Medium Risk | `{thresholds.low_max:.2f}` – `{thresholds.high_min - 0.0001:.4f}` (`[{thresholds.low_max:.2f}, {thresholds.high_min:.2f})`) | Intermediate watch band |",
        f"| High Risk | `{thresholds.high_min:.2f}` – `1.0000` (`>= {thresholds.high_min:.2f}`) | Aligned with Phase 5 selected threshold (`{thresholds.high_min:.2f}`) |",
        "",
        "> **Methodological Note:** Risk boundaries were not optimized on the test set. "
        "Predicted risk reflects model-estimated churn probability, not certainty that a customer will churn.",
        "",
        "---",
        "",
        "## 2. Held-Out Test Set Risk Distribution",
        "",
        "| Risk Level | Customers | Share (%) | Avg Pred Prob (%) | Actual Churn Rate (%) | Avg Monthly Charges ($) | Avg Tenure (Months) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in seg_df.iterrows():
        lines.append(
            f"| {r['risk_level']} | {int(r['customer_count']):,} | {r['customer_pct']:.2f}% | "
            f"{r['avg_churn_probability_pct']:.2f}% | {r['actual_churn_rate_pct']:.2f}% | "
            f"${r['avg_monthly_charges']:.2f} | {r['avg_tenure']:.1f} |"
        )

    overall_actual_churn_pct = round(float(scored_test["actual_churn"].mean()) * 100.0, 2)
    high_row = seg_df.loc[seg_df["risk_level"] == "High Risk"].iloc[0]
    med_row = seg_df.loc[seg_df["risk_level"] == "Medium Risk"].iloc[0]
    low_row = seg_df.loc[seg_df["risk_level"] == "Low Risk"].iloc[0]

    lines += [
        "",
        "---",
        "",
        "## 3. Key Observations",
        "",
        f"- **Risk ranking & separation:** Retrospective observed churn rates in the held-out test set rise monotonically from "
        f"**{low_row['actual_churn_rate_pct']:.2f}%** (Low Risk) to "
        f"**{med_row['actual_churn_rate_pct']:.2f}%** (Medium Risk) to "
        f"**{high_row['actual_churn_rate_pct']:.2f}%** (High Risk).",
        f"- **Tenure & billing contrast:** High-risk customers average "
        f"**{high_row['avg_tenure']:.1f} months** tenure and "
        f"**\\${high_row['avg_monthly_charges']:.2f}** monthly charges, "
        f"compared with **{low_row['avg_tenure']:.1f} months** and "
        f"**\\${low_row['avg_monthly_charges']:.2f}** for Low Risk.",
        "",
        "---",
        "",
        "## 4. Probability Calibration Limitation",
        "",
        f"- **Observed overestimation:** On the held-out test set, the overall average predicted churn probability is "
        f"**{analysis['overall_avg_churn_probability_pct']:.2f}%** compared with the actual churn rate of "
        f"**{overall_actual_churn_pct:.2f}%**. In the High Risk segment, the average predicted probability is "
        f"**{high_row['avg_churn_probability_pct']:.2f}%** versus a retrospective observed churn rate of "
        f"**{high_row['actual_churn_rate_pct']:.2f}%**.",
        "- **Cause:** The Phase 5 `revision_1` Random Forest uses `class_weight='balanced'`, which reweights minority-class errors during training and shifts raw predicted probabilities upward toward `0.50`.",
        "- **Risk ranking vs. probability calibration:** These scores provide reliable **relative risk ranking and segment separation**, not calibrated absolute probabilities. Predicted scores should not be interpreted as guaranteed churn likelihoods.",
        "- **Retrospective evaluation:** Observed segment churn rates reported above are retrospective outcomes from the held-out test set (`n = 1,409`), not prospective guarantees.",
        "",
    ]
    report_path = OUTPUT_DIR / "risk_stratification_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"      Saved → {report_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 68)
    print("Phase 7 Customer Risk Stratification complete.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
