"""CLI script to inspect the raw Telco Customer Churn dataset and generate audit reports."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.audit import run_full_audit, save_audit_reports

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_AUDIT_DIR = PROJECT_ROOT / "data" / "audit"


def inspect_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    target_col: str = "Churn",
) -> int:
    """Load the raw dataset, run the audit, print a summary, and save reports."""
    if not dataset_path.exists():
        print(f"Error: Dataset file not found at '{dataset_path}'.", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(dataset_path)
    except pd.errors.EmptyDataError:
        print(f"Error: Dataset file '{dataset_path}' is empty.", file=sys.stderr)
        return 1
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"Error: Failed to parse CSV '{dataset_path}': {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: Could not read '{dataset_path}': {exc}", file=sys.stderr)
        return 1

    if df.empty or df.shape[1] == 0:
        print(f"Error: Loaded dataset '{dataset_path}' contains 0 rows or 0 columns.", file=sys.stderr)
        return 1

    if target_col not in df.columns:
        print(
            f"Error: Expected target column '{target_col}' is missing from '{dataset_path}'.",
            file=sys.stderr,
        )
        return 1

    audit_result = run_full_audit(df, target_col=target_col)
    md_path, json_path = save_audit_reports(
        audit_result,
        output_dir=audit_dir,
        dataset_name=dataset_path.name,
    )

    basic = audit_result["basic_info"]
    quality = audit_result["data_quality"]
    target = audit_result["target_audit"]

    print("=== Dataset Audit Summary ===")
    print(f"File: {dataset_path.name}")
    print(f"Dimensions: {basic['num_rows']:,} rows x {basic['num_columns']} columns")
    print(f"Memory Usage: {basic['memory_mb']} MB")
    print(f"Duplicate Rows: {quality['duplicate_rows']:,}")
    print(f"Duplicate customerIDs: {quality['duplicate_ids']}")

    null_cols = {k: v for k, v in quality["missing_counts"].items() if v > 0}
    ws_cols = {k: v for k, v in quality["whitespace_only_counts"].items() if v > 0}
    print(f"Columns with NaN: {null_cols if null_cols else 'None'}")
    print(f"Columns with whitespace-only values: {ws_cols if ws_cols else 'None'}")
    print(f"Target ({target_col}) Counts: {target['class_counts']}")
    print(f"Target ({target_col}) Percentages: {target['class_percentages']}")
    print(f"Reports saved to:\n  - {md_path}\n  - {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(inspect_dataset())
