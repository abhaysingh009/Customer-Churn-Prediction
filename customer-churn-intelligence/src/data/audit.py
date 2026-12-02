"""Reusable dataset auditing utilities for Phase 1 data inspection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_TELCO_COLUMNS: list[str] = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

EXPECTED_TARGET_VALUES: set[str] = {"Yes", "No"}


def _to_python_scalar(value: Any) -> Any:
    """Convert NumPy/Pandas scalars and NaNs into JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        scalar = value.item()
        if isinstance(scalar, float) and (math.isnan(scalar) or math.isinf(scalar)):
            return None
        return scalar
    return value


def get_basic_info(df: pd.DataFrame) -> dict[str, Any]:
    """Return dataset shape, column names, dtypes, and memory usage."""
    memory_bytes = int(df.memory_usage(deep=True).sum())
    return {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_bytes": memory_bytes,
        "memory_mb": round(memory_bytes / (1024 * 1024), 4),
    }


def get_data_quality_metrics(
    df: pd.DataFrame,
    id_col: str = "customerID",
) -> dict[str, Any]:
    """Compute missing values, duplicates, whitespace/empty strings, and suspicious values."""
    num_rows = len(df)
    missing_counts: dict[str, int] = {}
    missing_percentages: dict[str, float] = {}
    empty_string_counts: dict[str, int] = {}
    whitespace_only_counts: dict[str, int] = {}
    unique_counts: dict[str, int] = {}
    constant_columns: list[str] = []
    suspicious_values: dict[str, list[str]] = {}

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        missing_counts[col] = null_count
        missing_percentages[col] = round((null_count / num_rows) * 100, 4) if num_rows > 0 else 0.0

        nunique = int(series.nunique(dropna=True))
        unique_counts[col] = nunique
        if num_rows > 0 and nunique <= 1:
            constant_columns.append(col)

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna().astype(str)
            empty_count = int((non_null == "").sum())
            ws_count = int(((non_null != "") & (non_null.str.strip() == "")).sum())
            empty_string_counts[col] = empty_count
            whitespace_only_counts[col] = ws_count

            notes: list[str] = []
            if empty_count > 0:
                notes.append(f"{empty_count} empty string(s)")
            if ws_count > 0:
                notes.append(f"{ws_count} whitespace-only value(s)")

            # Detect object columns that parse as numeric once whitespace is excluded
            stripped = non_null.str.strip()
            non_empty_stripped = stripped[stripped != ""]
            if len(non_empty_stripped) > 0:
                parsed = pd.to_numeric(non_empty_stripped, errors="coerce")
                if parsed.notna().all():
                    notes.append(
                        "Stored as string/object despite all non-empty values being numeric"
                    )
            if notes:
                suspicious_values[col] = notes
        else:
            empty_string_counts[col] = 0
            whitespace_only_counts[col] = 0
            if pd.api.types.is_numeric_dtype(series) and num_rows > 0:
                neg_count = int((series.dropna() < 0).sum())
                if neg_count > 0:
                    suspicious_values[col] = [f"{neg_count} negative value(s)"]

    duplicate_rows = int(df.duplicated().sum()) if num_rows > 0 else 0
    duplicate_row_pct = round((duplicate_rows / num_rows) * 100, 4) if num_rows > 0 else 0.0

    duplicate_ids: int | None = None
    if id_col in df.columns:
        duplicate_ids = int(df[id_col].duplicated().sum()) if num_rows > 0 else 0

    return {
        "missing_counts": missing_counts,
        "missing_percentages": missing_percentages,
        "duplicate_rows": duplicate_rows,
        "duplicate_row_percentage": duplicate_row_pct,
        "duplicate_ids": duplicate_ids,
        "empty_string_counts": empty_string_counts,
        "whitespace_only_counts": whitespace_only_counts,
        "unique_counts": unique_counts,
        "constant_columns": constant_columns,
        "suspicious_values": suspicious_values,
    }


def get_numerical_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute summary statistics for all numerical columns."""
    numeric_cols = df.select_dtypes(include=["number"]).columns
    summary: dict[str, dict[str, Any]] = {}

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) == 0:
            summary[col] = {
                "count": 0,
                "mean": None,
                "std": None,
                "min": None,
                "q25": None,
                "median": None,
                "q75": None,
                "max": None,
            }
            continue

        quantiles = series.quantile([0.25, 0.5, 0.75])
        summary[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
            "min": _to_python_scalar(series.min()),
            "q25": round(float(quantiles.loc[0.25]), 4),
            "median": round(float(quantiles.loc[0.5]), 4),
            "q75": round(float(quantiles.loc[0.75]), 4),
            "max": _to_python_scalar(series.max()),
        }

    return summary


def get_categorical_summary(
    df: pd.DataFrame,
    max_categories_detail: int = 25,
) -> dict[str, dict[str, Any]]:
    """Compute category counts and percentages for non-numerical columns."""
    cat_cols = df.select_dtypes(exclude=["number"]).columns
    summary: dict[str, dict[str, Any]] = {}
    num_rows = len(df)

    for col in cat_cols:
        series = df[col]
        vc = series.value_counts(dropna=False)
        unique_categories = int(series.nunique(dropna=True))

        frequencies: dict[str, int] = {}
        percentages: dict[str, float] = {}
        truncated = len(vc) > max_categories_detail

        items = vc.iloc[:max_categories_detail].items() if truncated else vc.items()
        for key, count in items:
            label = "<NA>" if pd.isna(key) else str(key)
            cnt = int(count)
            frequencies[label] = cnt
            percentages[label] = round((cnt / num_rows) * 100, 4) if num_rows > 0 else 0.0

        summary[col] = {
            "unique_categories": unique_categories,
            "frequencies": frequencies,
            "percentages": percentages,
            "frequencies_truncated": truncated,
        }

    return summary


def audit_target_variable(
    df: pd.DataFrame,
    target_col: str = "Churn",
    expected_values: set[str] | None = None,
) -> dict[str, Any]:
    """Audit the target column for presence, class distribution, validity, and imbalance."""
    if expected_values is None:
        expected_values = EXPECTED_TARGET_VALUES

    if target_col not in df.columns:
        return {
            "target_column": target_col,
            "exists": False,
            "unique_values": [],
            "class_counts": {},
            "class_percentages": {},
            "both_classes_present": False,
            "is_imbalanced": None,
            "majority_to_minority_ratio": None,
            "has_only_valid_values": False,
            "unexpected_values": [],
        }

    series = df[target_col]
    num_rows = len(df)
    vc = series.value_counts(dropna=False)

    class_counts: dict[str, int] = {}
    class_percentages: dict[str, float] = {}
    for key, count in vc.items():
        label = "<NA>" if pd.isna(key) else str(key)
        cnt = int(count)
        class_counts[label] = cnt
        class_percentages[label] = round((cnt / num_rows) * 100, 4) if num_rows > 0 else 0.0

    non_null_values = [str(v) for v in series.dropna().unique().tolist()]
    unexpected_values = sorted([v for v in non_null_values if v not in expected_values])
    both_classes_present = expected_values.issubset(set(non_null_values))

    valid_counts = [int(c) for k, c in vc.items() if not pd.isna(k) and int(c) > 0]
    if len(valid_counts) >= 2:
        ratio = round(max(valid_counts) / min(valid_counts), 4)
        min_pct = (min(valid_counts) / sum(valid_counts)) * 100
        is_imbalanced = bool(min_pct < 40.0)
    else:
        ratio = None
        is_imbalanced = None

    return {
        "target_column": target_col,
        "exists": True,
        "unique_values": non_null_values,
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "both_classes_present": both_classes_present,
        "is_imbalanced": is_imbalanced,
        "majority_to_minority_ratio": ratio,
        "has_only_valid_values": bool(
            len(unexpected_values) == 0 and int(series.isna().sum()) == 0
        ),
        "unexpected_values": unexpected_values,
    }


def run_integrity_checks(
    df: pd.DataFrame,
    quality: dict[str, Any],
    target_audit: dict[str, Any],
    id_col: str = "customerID",
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Run dataset integrity checks without modifying or dropping any columns."""
    if expected_columns is None:
        expected_columns = EXPECTED_TELCO_COLUMNS

    num_rows = len(df)
    has_id_col = id_col in df.columns
    ids_unique = bool(has_id_col and quality["duplicate_ids"] == 0)

    current_cols = set(df.columns)
    expected_set = set(expected_columns)
    unexpected_columns = sorted(list(current_cols - expected_set))
    missing_expected_columns = sorted(list(expected_set - current_cols))

    likely_id_columns: list[str] = []
    if num_rows > 0:
        for col in df.columns:
            if col.lower().endswith("id") or (
                (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]))
                and quality["unique_counts"].get(col, 0) == num_rows
            ):
                likely_id_columns.append(col)

    return {
        "customer_id_exists": has_id_col,
        "customer_ids_unique": ids_unique,
        "target_exists": target_audit["exists"],
        "target_values_valid": target_audit["has_only_valid_values"],
        "unexpected_columns": unexpected_columns,
        "missing_expected_columns": missing_expected_columns,
        "likely_id_columns": likely_id_columns,
        "suspicious_columns": list(quality["suspicious_values"].keys()),
    }


def run_full_audit(
    df: pd.DataFrame,
    id_col: str = "customerID",
    target_col: str = "Churn",
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Run the complete Phase 1 audit pipeline and return structured results."""
    basic_info = get_basic_info(df)
    data_quality = get_data_quality_metrics(df, id_col=id_col)
    numerical_summary = get_numerical_summary(df)
    categorical_summary = get_categorical_summary(df)
    target_audit = audit_target_variable(df, target_col=target_col)
    integrity_checks = run_integrity_checks(
        df=df,
        quality=data_quality,
        target_audit=target_audit,
        id_col=id_col,
        expected_columns=expected_columns,
    )

    return {
        "basic_info": basic_info,
        "data_quality": data_quality,
        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary,
        "target_audit": target_audit,
        "integrity_checks": integrity_checks,
    }


def format_audit_markdown(
    audit_result: dict[str, Any],
    dataset_name: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv",
) -> str:
    """Render a readable Markdown audit report from computed audit results."""
    basic = audit_result["basic_info"]
    quality = audit_result["data_quality"]
    num_summary = audit_result["numerical_summary"]
    cat_summary = audit_result["categorical_summary"]
    target = audit_result["target_audit"]
    integrity = audit_result["integrity_checks"]

    lines: list[str] = [
        f"# Data Audit Report: `{dataset_name}`",
        "",
        "## 1. Dataset Summary",
        f"- **Dataset File:** `{dataset_name}`",
        f"- **Rows:** {basic['num_rows']:,}",
        f"- **Columns:** {basic['num_columns']}",
        f"- **Memory Usage:** {basic['memory_mb']} MB ({basic['memory_bytes']:,} bytes)",
        "",
        "## 2. Dataset Dimensions",
        f"- Shape: `({basic['num_rows']}, {basic['num_columns']})`",
        "",
        "## 3. Column Inventory & 4. Data Types",
        "| # | Column | Dtype | Unique Values | Missing | Missing % |",
        "|---:|---|---|---:|---:|---:|",
    ]

    for idx, col in enumerate(basic["columns"], start=1):
        dtype = basic["dtypes"][col]
        uniq = quality["unique_counts"][col]
        miss = quality["missing_counts"][col]
        miss_pct = quality["missing_percentages"][col]
        lines.append(f"| {idx} | `{col}` | `{dtype}` | {uniq:,} | {miss:,} | {miss_pct:.2f}% |")

    lines.extend([
        "",
        "## 5. Missing-Value Analysis",
    ])
    cols_with_nulls = [c for c, cnt in quality["missing_counts"].items() if cnt > 0]
    if cols_with_nulls:
        for col in cols_with_nulls:
            lines.append(
                f"- `{col}`: {quality['missing_counts'][col]:,} null(s) "
                f"({quality['missing_percentages'][col]:.2f}%)"
            )
    else:
        lines.append("- No explicit `NaN` / null values detected in any column.")

    ws_cols = [c for c, cnt in quality["whitespace_only_counts"].items() if cnt > 0]
    if ws_cols:
        lines.append("")
        lines.append("**Whitespace-Only Values (Hidden Missingness):**")
        for col in ws_cols:
            lines.append(
                f"- `{col}`: {quality['whitespace_only_counts'][col]:,} whitespace-only value(s)"
            )

    lines.extend([
        "",
        "## 6. Duplicate Analysis",
        f"- **Exact Duplicate Rows:** {quality['duplicate_rows']:,} ({quality['duplicate_row_percentage']:.2f}%)",
        f"- **Duplicate `customerID` Values:** {quality['duplicate_ids'] if quality['duplicate_ids'] is not None else 'N/A (column not present)'}",
        "",
        "## 7. Numerical Statistics",
    ])

    if num_summary:
        lines.extend([
            "| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for col, stats in num_summary.items():
            lines.append(
                f"| `{col}` | {stats['count']:,} | {stats['mean']} | {stats['std']} | "
                f"{stats['min']} | {stats['q25']} | {stats['median']} | {stats['q75']} | {stats['max']} |"
            )
    else:
        lines.append("- No numerical columns detected.")

    lines.extend([
        "",
        "## 8. Categorical Statistics",
    ])
    for col, info in cat_summary.items():
        lines.append(f"### `{col}` (Unique: {info['unique_categories']:,})")
        if info["frequencies_truncated"]:
            lines.append(
                f"- High-cardinality column; showing top {len(info['frequencies'])} entries."
            )
        lines.append("| Category | Count | Percentage |")
        lines.append("|---|---:|---:|")
        for cat, cnt in info["frequencies"].items():
            pct = info["percentages"][cat]
            lines.append(f"| `{cat}` | {cnt:,} | {pct:.2f}% |")
        lines.append("")

    lines.extend([
        "## 9. Target Variable Analysis (`Churn`)",
        f"- **Target Column Exists:** {target['exists']}",
        f"- **Both Expected Classes (`Yes`, `No`) Present:** {target['both_classes_present']}",
        f"- **All Values Valid:** {target['has_only_valid_values']}",
        f"- **Class Imbalance Detected (<40% minority threshold):** {target['is_imbalanced']}",
        f"- **Majority-to-Minority Ratio:** {target['majority_to_minority_ratio']}",
        "",
    ])
    if target["class_counts"]:
        lines.append("| Class | Count | Percentage |")
        lines.append("|---|---:|---:|")
        for cls_name, cnt in target["class_counts"].items():
            pct = target["class_percentages"][cls_name]
            lines.append(f"| `{cls_name}` | {cnt:,} | {pct:.2f}% |")

    lines.extend([
        "",
        "## 10. Data Quality Findings & Integrity Checks",
        f"- **`customerID` Exists:** {integrity['customer_id_exists']}",
        f"- **`customerID` Unique:** {integrity['customer_ids_unique']}",
        f"- **Likely ID Columns:** {', '.join(f'`{c}`' for c in integrity['likely_id_columns']) or 'None'}",
        f"- **Constant Columns:** {', '.join(f'`{c}`' for c in quality['constant_columns']) or 'None'}",
        f"- **Unexpected Columns:** {', '.join(f'`{c}`' for c in integrity['unexpected_columns']) or 'None'}",
        f"- **Missing Expected Columns:** {', '.join(f'`{c}`' for c in integrity['missing_expected_columns']) or 'None'}",
        "",
        "**Suspicious Values / Type Notes:**",
    ])
    if quality["suspicious_values"]:
        for col, notes in quality["suspicious_values"].items():
            lines.append(f"- `{col}`: {'; '.join(notes)}")
    else:
        lines.append("- None detected.")

    lines.extend([
        "",
        "## 11. Potential Risks or Concerns",
    ])
    if "TotalCharges" in quality["suspicious_values"]:
        lines.append(
            "- `TotalCharges` is stored as an `object`/string column and contains whitespace-only "
            "values, which will cause numeric conversion errors if not handled during preprocessing."
        )
    if target["is_imbalanced"]:
        lines.append(
            "- Target variable `Churn` is moderately imbalanced; accuracy alone will be misleading, "
            "so stratified splitting and metrics such as ROC-AUC, PR-AUC, F1, and recall should be used."
        )
    if integrity["likely_id_columns"]:
        lines.append(
            "- Identifier column(s) such as `customerID` must be excluded from model training features "
            "to prevent memorization/leakage."
        )
    if "SeniorCitizen" in num_summary:
        lines.append(
            "- `SeniorCitizen` is encoded as integer `0`/`1`; treat it as a binary categorical indicator "
            "during EDA and preprocessing."
        )

    lines.extend([
        "",
        "## 12. Recommendations for the Next Phase",
        "1. **Exploratory Data Analysis (Phase 2):** Analyze churn rates across contract types, tenure, "
        "monthly/total charges, and service subscriptions.",
        "2. **Preprocessing (Future Phase):** Coerce `TotalCharges` to numeric, investigate and handle "
        "missing values cleanly, exclude `customerID` from modeling features, and apply stratified train/test splitting.",
        "3. **Evaluation Strategy:** Use stratified cross-validation and track recall, precision, F1-score, "
        "and ROC-AUC due to class imbalance.",
        "",
    ])

    return "\n".join(lines)


def save_audit_reports(
    audit_result: dict[str, Any],
    output_dir: str | Path,
    dataset_name: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv",
) -> tuple[Path, Path]:
    """Write Markdown and JSON audit reports to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    md_path = out_path / "data_audit_report.md"
    json_path = out_path / "data_audit.json"

    md_content = format_audit_markdown(audit_result, dataset_name=dataset_name)
    md_path.write_text(md_content, encoding="utf-8")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(audit_result, f, indent=2)

    return md_path, json_path
