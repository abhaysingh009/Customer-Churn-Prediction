"""Reusable preprocessing, target separation, train/test splitting, and sklearn pipelines."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_MAPPING: dict[str, int] = {"No": 0, "Yes": 1}

NUMERICAL_FEATURES: list[str] = ["tenure", "MonthlyCharges", "TotalCharges", "service_count"]
BINARY_FEATURES: list[str] = ["SeniorCitizen"]
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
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
    "tenure_group",
]


def separate_features_target_ids(
    df: pd.DataFrame,
    target_col: str = "Churn",
    id_col: str = "customerID",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate predictive features X, binary target y (No=0, Yes=1), and customer IDs."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from DataFrame.")
    if id_col not in df.columns:
        raise ValueError(f"Identifier column '{id_col}' is missing from DataFrame.")

    raw_target = df[target_col].astype("string").str.strip()
    if raw_target.isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")

    unexpected = sorted(list(set(raw_target.unique()) - set(TARGET_MAPPING.keys())))
    if unexpected:
        raise ValueError(
            f"Invalid target value(s) in '{target_col}': {unexpected}. "
            f"Expected only {list(TARGET_MAPPING.keys())}."
        )

    y = raw_target.map(TARGET_MAPPING).astype("int64")
    y.name = target_col

    customer_ids = df[id_col].copy()
    X = df.drop(columns=[target_col, id_col]).copy()
    return X, y, customer_ids


def get_feature_lists(X: pd.DataFrame) -> dict[str, list[str]]:
    """Detect and validate numerical, binary, and categorical feature lists from X."""
    required = ["tenure", "MonthlyCharges", "TotalCharges", "Contract"]
    missing_req = [c for c in required if c not in X.columns]
    if missing_req:
        raise ValueError(f"Missing required predictive feature(s): {missing_req}")

    if "customerID" in X.columns or "Churn" in X.columns:
        raise ValueError("Metadata/target columns ('customerID', 'Churn') must not be in X.")

    num_cols = [c for c in NUMERICAL_FEATURES if c in X.columns]
    bin_cols = [c for c in BINARY_FEATURES if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]

    # Safely include any additional unexpected feature columns by dtype
    known = set(num_cols + bin_cols + cat_cols)
    for col in X.columns:
        if col in known:
            continue
        if pd.api.types.is_numeric_dtype(X[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    return {
        "numerical": num_cols,
        "binary": bin_cols,
        "categorical": cat_cols,
    }


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    customer_ids: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Perform reproducible stratified train/test split while preserving customer IDs."""
    if y.nunique() < 2:
        raise ValueError("Target variable must contain at least 2 classes for stratified splitting.")

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both train and test splits must contain both target classes (0 and 1).")

    def _dist(series: pd.Series) -> dict[str, Any]:
        counts = series.value_counts().to_dict()
        total = len(series)
        return {
            "total": int(total),
            "class_0_no": int(counts.get(0, 0)),
            "class_1_yes": int(counts.get(1, 0)),
            "churn_rate_pct": round((counts.get(1, 0) / total) * 100, 2) if total > 0 else 0.0,
        }

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "ids_train": ids_train,
        "ids_test": ids_test,
        "test_size": test_size,
        "random_state": random_state,
        "train_distribution": _dist(y_train),
        "test_distribution": _dist(y_test),
    }


def build_preprocessing_pipeline(
    numerical_features: list[str],
    categorical_features: list[str],
    binary_features: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted sklearn ColumnTransformer for numerical, binary, and categorical features.

    - Numerical: median imputation + optional StandardScaler.
    - Binary (SeniorCitizen 0/1): most-frequent imputation, no scaling.
    - Categorical: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    if binary_features is None:
        binary_features = []

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    binary_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = []
    if numerical_features:
        transformers.append(("num", numeric_transformer, numerical_features))
    if binary_features:
        transformers.append(("bin", binary_transformer, binary_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
