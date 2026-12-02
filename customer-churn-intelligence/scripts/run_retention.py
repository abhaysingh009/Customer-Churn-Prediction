"""Phase 8 CLI: Retention Intelligence & Customer Targeting on the held-out test set.

Usage:
    python scripts/run_retention.py

Outputs (saved to reports/models/retention/):
    - retention_recommendations_test.csv
    - retention_priority_summary.csv
    - retention_action_summary.csv
    - retention_action_frequency.png
    - retention_revenue_at_risk.png
    - retention_intelligence_report.md
    - retention_metadata.json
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
from src.models.retention import generate_retention_recommendations, summarize_retention_intelligence
from src.models.risk_stratification import DEFAULT_LOW_RISK_MAX, load_risk_model_and_thresholds, score_customer_risk
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test
from src.visualization.retention_charts import generate_static_retention_charts

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models" / "retention"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main() -> int:
    print("=" * 68)
    print("Phase 8 — Retention Intelligence & Customer Targeting")
    print("=" * 68)

    pipeline, thresholds = load_risk_model_and_thresholds(
        MODEL_PATH, THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
    )
    if not RAW_CSV.exists():
        print(f"ERROR: Dataset not found at '{RAW_CSV}'.")
        return 1

    raw_df = pd.read_csv(RAW_CSV)
    cleaned_df, _ = clean_telco_data(raw_df)
    eng_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(eng_df)
    split = split_train_test(X, y, ids, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    scored_test = score_customer_risk(
        pipeline,
        split["X_test"],
        customer_ids=split["ids_test"],
        actual_churn=split["y_test"],
        thresholds=thresholds,
    )
    retention_df = generate_retention_recommendations(scored_test, max_actions=None)
    summary = summarize_retention_intelligence(retention_df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rec_csv = OUTPUT_DIR / "retention_recommendations_test.csv"
    prio_csv = OUTPUT_DIR / "retention_priority_summary.csv"
    act_csv = OUTPUT_DIR / "retention_action_summary.csv"

    retention_df.to_csv(rec_csv, index=False)
    summary["priority_summary_df"].to_csv(prio_csv, index=False)
    summary["action_summary_df"].to_csv(act_csv, index=False)

    saved_pngs = generate_static_retention_charts(summary, output_dir=OUTPUT_DIR)

    meta = {
        "model_artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "threshold_artifact": str(THRESHOLD_PATH.relative_to(PROJECT_ROOT)),
        "evaluation_split": "held_out_test_set",
        "sample_size": summary["total_customers"],
        "at_risk_count": summary["at_risk_count"],
        "high_risk_count": summary["high_risk_count"],
        "high_risk_monthly_revenue": summary["high_risk_monthly_revenue"],
        "total_at_risk_monthly_revenue": summary["total_at_risk_monthly_revenue"],
        "random_state": RANDOM_STATE,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = OUTPUT_DIR / "retention_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    prio_df = summary["priority_summary_df"]
    act_df = summary["action_summary_df"]
    lines = [
        "# Retention Intelligence & Customer Targeting Report — Phase 8",
        "",
        f"**Model:** `{MODEL_PATH.relative_to(PROJECT_ROOT)}` (Phase 5 `revision_1`)  ",
        f"**Evaluation Sample:** Held-out test set (`n = {summary['total_customers']:,}`, `random_state = {RANDOM_STATE}`)  ",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
        "## 1. Priority Tier Summary",
        "",
        "| Priority Tier | Customers | Share (%) | Total Monthly Charges ($) | Avg Monthly Charges ($) | Avg Pred Prob (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in prio_df.iterrows():
        lines.append(
            f"| {r['priority_tier']} | {int(r['customer_count']):,} | {r['customer_pct']:.2f}% | "
            f"${r['total_monthly_charges']:,.2f} | ${r['avg_monthly_charges']:.2f} | {r['avg_churn_probability_pct']:.2f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Recommended Retention Plays (High + Medium Risk Customers)",
        "",
        "| Recommended Play | Eligible | Targeted | Suppressed | Share of At-Risk (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in act_df.iterrows():
        lines.append(
            f"| {r['recommended_action']} | {int(r['eligible_customers']):,} | "
            f"{int(r['at_risk_customers_targeted']):,} | {int(r['suppressed_customers']):,} | "
            f"{r['pct_of_at_risk']:.2f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Methodological Note",
        "",
        "- Recommendations are deterministic business plays mapped to each customer's Phase 7 risk tier and SHAP-identified drivers (`Contract`, `tenure`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `MonthlyCharges`).",
        "- Low-risk customers receive standard loyalty recognition without unnecessary discount offers.",
        "- Predicted probabilities come from a `class_weight='balanced'` Random Forest (uncalibrated), so targeting priority reflects relative risk ranking rather than guaranteed churn.",
        "",
    ]
    report_path = OUTPUT_DIR / "retention_intelligence_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Total customers       : {summary['total_customers']:,}")
    print(f"At-risk (High+Med)    : {summary['at_risk_count']:,} (${summary['total_at_risk_monthly_revenue']:,.2f}/mo)")
    print(f"High-risk (Priority 1): {summary['high_risk_count']:,} (${summary['high_risk_monthly_revenue']:,.2f}/mo)")
    for p in [rec_csv, prio_csv, act_csv, *saved_pngs, meta_path, report_path]:
        print(f"Saved → {p.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
