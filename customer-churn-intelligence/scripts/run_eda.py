"""Standalone CLI script to run Phase 2 Exploratory Data Analysis and export outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.visualization.eda import save_eda_outputs

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"


def find_raw_csv(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    """Locate the CSV dataset file inside data/raw/."""
    preferred = raw_dir / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if preferred.exists():
        return preferred
    csv_files = sorted(raw_dir.glob("*.csv"))
    return csv_files[0] if csv_files else None


def main() -> int:
    """Load the dataset, run EDA, save reports/charts, and print a concise summary."""
    csv_path = find_raw_csv()
    if csv_path is None:
        print(f"Error: No CSV dataset found in '{RAW_DATA_DIR}'.", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"Error: Failed to load '{csv_path}': {exc}", file=sys.stderr)
        return 1

    if df.empty:
        print(f"Error: Dataset '{csv_path}' is empty.", file=sys.stderr)
        return 1

    result = save_eda_outputs(df, output_dir=DEFAULT_OUTPUT_DIR)
    ov = result["summary"]["dataset_overview"]
    dq = result["summary"]["data_quality_notes"]

    print("=== Phase 2 EDA Completed ===")
    print(f"Dataset: {csv_path.name}")
    print(f"Customers: {ov['total_customers']:,} | Columns: {ov['total_columns']}")
    print(
        f"Churned: {ov['churned_customers']:,} ({ov['churn_rate_pct']}%) | "
        f"Retained: {ov['retained_customers']:,} ({ov['retention_rate_pct']}%)"
    )
    print(
        f"TotalCharges whitespace/empty converted to NaN (analysis copy only): "
        f"{dq['total_charges_whitespace_or_empty_to_nan']}"
    )
    print(f"JSON summary: {result['json_path']}")
    print(f"Markdown report: {result['md_path']}")
    print(f"Static charts generated: {len(result['chart_paths'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
