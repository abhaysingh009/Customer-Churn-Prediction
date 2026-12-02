"""Phase 6 Model Explainability using SHAP for the revision_1 optimized Random Forest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_PATH = Path("models/optimized/revision_1/best_tuned_model_refit.joblib")
DEFAULT_THRESHOLD_PATH = Path("models/optimized/revision_1/selected_threshold.json")

_COLUMN_DISPLAY_MAP: dict[str, str] = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "service_count": "Active Service Count",
    "SeniorCitizen": "Senior Citizen (0/1)",
    "gender": "Gender",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "tenure_group": "Tenure Group",
}


def format_readable_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature name into a human-readable display label."""
    if "__" in raw_name:
        prefix, rest = raw_name.split("__", 1)
    else:
        prefix, rest = "", raw_name

    if prefix in {"num", "bin"}:
        return _COLUMN_DISPLAY_MAP.get(rest, rest)

    if prefix == "cat" and "_" in rest:
        for known_col in sorted(_COLUMN_DISPLAY_MAP.keys(), key=len, reverse=True):
            if rest.startswith(f"{known_col}_"):
                val = rest[len(known_col) + 1 :]
                return f"{_COLUMN_DISPLAY_MAP[known_col]}: {val}"
        col, val = rest.split("_", 1)
        col_label = _COLUMN_DISPLAY_MAP.get(col, col)
        return f"{col_label}: {val}"

    return _COLUMN_DISPLAY_MAP.get(rest, rest)


def load_authoritative_model_and_threshold(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    threshold_path: str | Path = DEFAULT_THRESHOLD_PATH,
) -> tuple[Pipeline, float]:
    """Load the Phase 5 revision_1 fitted pipeline and selected threshold (0.60)."""
    m_path = Path(model_path)
    t_path = Path(threshold_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Optimized model artifact not found at '{m_path}'.")
    if not t_path.exists():
        raise FileNotFoundError(f"Selected threshold file not found at '{t_path}'.")

    pipeline = joblib.load(m_path)
    if not isinstance(pipeline, Pipeline) or "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        raise ValueError("Loaded artifact must be an sklearn Pipeline with 'preprocessor' and 'classifier' steps.")

    with t_path.open("r", encoding="utf-8") as f:
        thresh_data = json.load(f)
    threshold = float(thresh_data["selected_threshold"])
    return pipeline, threshold


def _extract_positive_shap_matrix(
    raw_shap_values: Any,
    expected_value: Any,
    pos_idx: int,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across SHAP versions into (n_samples, n_features) for class 1."""
    if isinstance(raw_shap_values, list):
        arr = np.asarray(raw_shap_values[pos_idx], dtype=float)
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, pos_idx]

    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"SHAP output shape {arr.shape} does not match expected ({n_samples}, {n_features})."
        )

    if isinstance(expected_value, (list, np.ndarray)):
        base_val = float(np.asarray(expected_value).ravel()[pos_idx])
    else:
        base_val = float(expected_value)

    return arr, base_val


def compute_shap_values_for_churn(
    pipeline: Pipeline,
    X_raw: pd.DataFrame,
    sample_size: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Transform X_raw using fitted preprocessor and compute Churn=Yes SHAP values."""
    if X_raw.empty:
        raise ValueError("Input DataFrame is empty; cannot compute SHAP values.")

    if sample_size is not None and sample_size < len(X_raw):
        X_sample = X_raw.sample(n=sample_size, random_state=random_state)
    else:
        X_sample = X_raw.copy()

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    classes = list(getattr(classifier, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError(f"Positive class 1 not found in classifier classes: {classes}")
    pos_idx = classes.index(1)

    X_transformed = np.asarray(preprocessor.transform(X_sample), dtype=float)
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    readable_names = [format_readable_feature_name(f) for f in feature_names]

    if X_transformed.shape[1] != len(feature_names):
        raise ValueError(
            f"Transformed matrix columns ({X_transformed.shape[1]}) != feature names ({len(feature_names)})."
        )

    explainer = shap.TreeExplainer(classifier)
    raw_sv = explainer.shap_values(X_transformed)
    shap_matrix, base_value = _extract_positive_shap_matrix(
        raw_sv,
        explainer.expected_value,
        pos_idx=pos_idx,
        n_samples=X_transformed.shape[0],
        n_features=X_transformed.shape[1],
    )

    predicted_probs = np.asarray(pipeline.predict_proba(X_sample)[:, pos_idx], dtype=float)

    return {
        "shap_values": shap_matrix,
        "base_value": base_value,
        "X_transformed": X_transformed,
        "feature_names": feature_names,
        "readable_feature_names": readable_names,
        "X_sample_raw": X_sample,
        "predicted_probs": predicted_probs,
    }


def compute_global_importance(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str],
    readable_names: list[str],
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value and derive actual direction of impact."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)

    rows: list[dict[str, Any]] = []
    for idx, (raw_name, disp_name) in enumerate(zip(feature_names, readable_names)):
        feat_vals = X_transformed[:, idx]
        sv_col = shap_values[:, idx]

        # Derive direction strictly from actual correlation between feature value and SHAP value
        if np.std(feat_vals) > 1e-12 and np.std(sv_col) > 1e-12:
            corr = float(np.corrcoef(feat_vals, sv_col)[0, 1])
        else:
            corr = 0.0

        if corr > 0.15:
            direction = "Higher value increases churn risk"
        elif corr < -0.15:
            direction = "Higher value decreases churn risk"
        else:
            direction = "Mixed / context-dependent effect"

        rows.append(
            {
                "raw_feature": raw_name,
                "feature_label": disp_name,
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
                "mean_shap": round(float(mean_signed[idx]), 6),
                "value_shap_corr": round(corr, 4),
                "direction_summary": direction,
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


def explain_individual_customer(
    pipeline: Pipeline,
    X_row: pd.DataFrame,
    customer_id: str,
    threshold: float = 0.60,
    top_k: int = 5,
) -> dict[str, Any]:
    """Generate a Churn=Yes SHAP explanation for a single customer row."""
    if len(X_row) != 1:
        raise ValueError(f"Expected exactly 1 customer row, got {len(X_row)}.")

    res = compute_shap_values_for_churn(pipeline, X_row, sample_size=None)
    prob = float(res["predicted_probs"][0])
    pred_label = "Churn Risk (Yes)" if prob >= threshold else "Retained (No)"
    sv = res["shap_values"][0]
    x_vals = res["X_transformed"][0]

    contrib_rows = []
    for raw_name, label, val, s_val in zip(
        res["feature_names"], res["readable_feature_names"], x_vals, sv
    ):
        contrib_rows.append(
            {
                "raw_feature": raw_name,
                "feature_label": label,
                "transformed_value": round(float(val), 4),
                "shap_value": round(float(s_val), 6),
                "abs_shap": round(abs(float(s_val)), 6),
            }
        )
    contrib_df = pd.DataFrame(contrib_rows).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    increasing = contrib_df[contrib_df["shap_value"] > 0].head(top_k).to_dict(orient="records")
    decreasing = contrib_df[contrib_df["shap_value"] < 0].head(top_k).to_dict(orient="records")

    explanation_obj = shap.Explanation(
        values=sv,
        base_values=res["base_value"],
        data=x_vals,
        feature_names=res["readable_feature_names"],
    )

    return {
        "customer_id": str(customer_id),
        "predicted_probability": round(prob, 4),
        "threshold": round(float(threshold), 2),
        "predicted_class_at_threshold": pred_label,
        "base_value": round(float(res["base_value"]), 4),
        "top_increasing_factors": increasing,
        "top_decreasing_factors": decreasing,
        "all_contributions": contrib_df,
        "shap_explanation": explanation_obj,
    }
