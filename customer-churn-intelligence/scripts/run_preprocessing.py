"""Standalone CLI script to run Phase 3 data cleaning, feature engineering, and preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features, get_feature_engineering_report
from src.preprocessing.pipeline import (
    TARGET_MAPPING,
    build_preprocessing_pipeline,
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "preprocessing"


def _format_preprocessing_markdown(metadata: dict[str, Any]) -> str:
    """Format Phase 3 preprocessing metadata into a readable Markdown report."""
    cl = metadata["cleaning_summary"]
    fl = metadata["feature_lists"]
    sp = metadata["split_info"]
    pp = metadata["preprocessing_info"]
    fe = metadata["feature_engineering"]

    lines: list[str] = [
        "# Phase 3: Data Preprocessing & Feature Engineering Report",
        "",
        "## 1. Cleaning Summary",
        f"- **Rows Before Cleaning:** {cl['rows_before']:,}",
        f"- **Rows After Cleaning:** {cl['rows_after']:,} (Dropped: {cl['rows_dropped']})",
        f"- **Drop Reason:** {cl['drop_reason']}",
        f"- **Columns Before / After Cleaning:** {cl['columns_before']} / {cl['columns_after']}",
        f"- **Missing Values Before Cleaning:** {cl['missing_before'] or 'None (explicit NaN)'}",
        f"- **Missing Values After Cleaning:** {cl['missing_after'] or 'None'}",
        f"- **Invalid / Special Values Detected:** `{cl['invalid_values_detected']}`",
        "",
        "**Transformations Applied:**",
    ]
    for t in cl["transformations_applied"]:
        lines.append(f"- {t}")

    lines.extend([
        "",
        "## 2. Target Mapping & Metadata Separation",
        f"- **Target Mapping:** `{metadata['target_mapping']}`",
        "- **`customerID` Handling:** Extracted separately for train/test record alignment; excluded from `X` and all preprocessing transformers.",
        "",
        "## 3. Feature Lists",
        f"- **Continuous Numerical Features ({len(fl['numerical'])}):** {', '.join(f'`{c}`' for c in fl['numerical'])}",
        f"- **Binary Indicator Features ({len(fl['binary'])}):** {', '.join(f'`{c}`' for c in fl['binary'])} (retained as 0/1 without scaling)",
        f"- **Categorical Features ({len(fl['categorical'])}):** {', '.join(f'`{c}`' for c in fl['categorical'])}",
        "",
        "## 4. Train / Test Split Information",
        f"- **Test Size:** {sp['test_size'] * 100:.0f}%",
        f"- **Random Seed:** `{sp['random_state']}`",
        "- **Stratified on Target (`Churn`):** Yes",
        f"- **Train Set:** {sp['train_distribution']['total']:,} rows "
        f"(No=0: {sp['train_distribution']['class_0_no']:,}, Yes=1: {sp['train_distribution']['class_1_yes']:,}, "
        f"Churn Rate: {sp['train_distribution']['churn_rate_pct']}%)",
        f"- **Test Set:** {sp['test_distribution']['total']:,} rows "
        f"(No=0: {sp['test_distribution']['class_0_no']:,}, Yes=1: {sp['test_distribution']['class_1_yes']:,}, "
        f"Churn Rate: {sp['test_distribution']['churn_rate_pct']}%)",
        "",
        "## 5. Preprocessing Pipeline Steps",
        "- **Leakage Prevention:** Train/test split performed **before** fitting any imputer, encoder, or scaler. Pipeline fitted on `X_train` only.",
        "- **Numerical Pipeline:** `SimpleImputer(strategy='median')` → `StandardScaler()`",
        "- **Binary Pipeline (`SeniorCitizen`):** `SimpleImputer(strategy='most_frequent')` (unscaled 0/1)",
        "- **Categorical Pipeline:** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`",
        f"- **Transformed Train Shape:** `{pp['X_train_transformed_shape']}`",
        f"- **Transformed Test Shape:** `{pp['X_test_transformed_shape']}`",
        f"- **Missing Values in Transformed Train / Test:** {pp['train_missing_after_transform']} / {pp['test_missing_after_transform']}",
        f"- **Output Feature Count:** {pp['output_feature_count']}",
        "",
        "## 6. Feature Engineering Decisions",
        "| Feature | Status | Definition | Rationale | Limitations |",
        "|---|---|---|---|---|",
    ])
    for item in fe:
        lines.append(
            f"| `{item['feature_name']}` | {item['status']} | {item['definition']} | "
            f"{item['rationale']} | {item['limitations']} |"
        )

    lines.extend([
        "",
        "## 7. Limitations & Warnings",
        "- All 11 `TotalCharges` whitespace-only records correspond to `tenure == 0` accounts (`Churn == No`); "
        "median imputation inside `X_train` avoids pre-split leakage while handling any future unseen missingness.",
        "- `StandardScaler` is applied to numerical features by default so the shared pipeline supports linear, "
        "margin-based, and neural models; tree-based models are invariant to monotonic feature scaling.",
        "- No ML models were trained and no fitted pipeline artifact was saved in Phase 3.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    """Execute Phase 3 preprocessing verification on the real dataset."""
    if not DEFAULT_DATASET_PATH.exists():
        print(f"Error: Dataset not found at '{DEFAULT_DATASET_PATH}'.", file=sys.stderr)
        return 1

    raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
    cleaned_df, cleaning_summary = clean_telco_data(raw_df)
    featured_df = add_engineered_features(cleaned_df)

    X, y, customer_ids = separate_features_target_ids(featured_df)
    assert "customerID" not in X.columns, "customerID leaked into X!"
    assert "Churn" not in X.columns, "Churn leaked into X!"

    feature_lists = get_feature_lists(X)
    split_data = split_train_test(X, y, customer_ids, test_size=0.2, random_state=42)

    preprocessor = build_preprocessing_pipeline(
        numerical_features=feature_lists["numerical"],
        categorical_features=feature_lists["categorical"],
        binary_features=feature_lists["binary"],
        scale_numeric=True,
    )

    # Fit ONLY on training data
    X_train_t = preprocessor.fit_transform(split_data["X_train"])
    X_test_t = preprocessor.transform(split_data["X_test"])

    train_nans = int(np.isnan(X_train_t).sum())
    test_nans = int(np.isnan(X_test_t).sum())
    assert train_nans == 0 and test_nans == 0, "Missing values remain after transformation!"

    feature_names_out = list(preprocessor.get_feature_names_out())
    assert not any("customerID" in name for name in feature_names_out), "customerID in output features!"

    metadata: dict[str, Any] = {
        "cleaning_summary": cleaning_summary,
        "target_mapping": TARGET_MAPPING,
        "feature_lists": feature_lists,
        "split_info": {
            "test_size": split_data["test_size"],
            "random_state": split_data["random_state"],
            "train_distribution": split_data["train_distribution"],
            "test_distribution": split_data["test_distribution"],
        },
        "preprocessing_info": {
            "X_train_raw_shape": list(split_data["X_train"].shape),
            "X_test_raw_shape": list(split_data["X_test"].shape),
            "X_train_transformed_shape": list(X_train_t.shape),
            "X_test_transformed_shape": list(X_test_t.shape),
            "train_missing_after_transform": train_nans,
            "test_missing_after_transform": test_nans,
            "output_feature_count": len(feature_names_out),
            "output_feature_names": feature_names_out,
        },
        "feature_engineering": get_feature_engineering_report(),
    }

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DEFAULT_OUTPUT_DIR / "preprocessing_metadata.json"
    md_path = DEFAULT_OUTPUT_DIR / "preprocessing_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    md_path.write_text(_format_preprocessing_markdown(metadata), encoding="utf-8")

    print("=== Phase 3 Preprocessing Completed ===")
    print(f"Cleaned shape: {cleaned_df.shape} | Engineered shape: {featured_df.shape}")
    print(f"X_train transformed: {X_train_t.shape} | X_test transformed: {X_test_t.shape}")
    print(f"Train churn rate: {split_data['train_distribution']['churn_rate_pct']}%")
    print(f"Test churn rate:  {split_data['test_distribution']['churn_rate_pct']}%")
    print(f"NaNs after transform (train/test): {train_nans}/{test_nans}")
    print(f"customerID in X or output features: False")
    print(f"Reports saved to:\n  - {md_path}\n  - {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
