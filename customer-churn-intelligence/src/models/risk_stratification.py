"""Phase 7 Customer Risk Stratification & Scoring Module.

Converts Churn = Yes probabilities from the Phase 5 revision_1 optimized model
into configurable customer risk segments (Low Risk, Medium Risk, High Risk)
and computes dynamic segment analytics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.engineering import add_engineered_features
from src.models.explainability import load_authoritative_model_and_threshold

DEFAULT_LOW_RISK_MAX: float = 0.30
DEFAULT_HIGH_RISK_MIN: float = 0.60

RISK_LEVEL_ORDER: list[str] = ["Low Risk", "Medium Risk", "High Risk"]

DEFAULT_MODEL_PATH = Path("models/optimized/revision_1/best_tuned_model_refit.joblib")
DEFAULT_THRESHOLD_PATH = Path("models/optimized/revision_1/selected_threshold.json")

_CUSTOMER_ATTRIBUTE_COLS: list[str] = [
    "tenure",
    "Contract",
    "MonthlyCharges",
    "TotalCharges",
    "InternetService",
    "TechSupport",
    "OnlineSecurity",
    "PaymentMethod",
    "PaperlessBilling",
    "Partner",
    "Dependents",
    "SeniorCitizen",
]


@dataclass(frozen=True)
class RiskThresholds:
    """Centralized, configurable probability boundaries for risk segmentation."""

    low_max: float = DEFAULT_LOW_RISK_MAX
    high_min: float = DEFAULT_HIGH_RISK_MIN

    def __post_init__(self) -> None:
        if not (0.0 < float(self.low_max) < float(self.high_min) <= 1.0):
            raise ValueError(
                f"Invalid RiskThresholds(low_max={self.low_max}, high_min={self.high_min}). "
                "Must satisfy 0 < low_max < high_min <= 1.0."
            )


def load_risk_model_and_thresholds(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    threshold_path: str | Path = DEFAULT_THRESHOLD_PATH,
    low_max: float = DEFAULT_LOW_RISK_MAX,
) -> tuple[Pipeline, RiskThresholds]:
    """Load the authoritative Phase 5 revision_1 pipeline and align high_min with selected_threshold."""
    pipeline, selected_threshold = load_authoritative_model_and_threshold(model_path, threshold_path)
    thresholds = RiskThresholds(low_max=low_max, high_min=float(selected_threshold))
    return pipeline, thresholds


def classify_risk_level(
    probability: float,
    thresholds: RiskThresholds | None = None,
) -> str:
    """Classify a single churn probability in [0.0, 1.0] into Low, Medium, or High Risk."""
    cfg = thresholds or RiskThresholds()
    if isinstance(probability, bool) or not isinstance(probability, (int, float, np.number)):
        raise ValueError(f"Probability must be numeric, got {type(probability).__name__}.")
    prob = float(probability)
    if np.isnan(prob) or np.isinf(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"Probability {prob} is outside the valid range [0.0, 1.0].")

    if prob < cfg.low_max:
        return "Low Risk"
    if prob < cfg.high_min:
        return "Medium Risk"
    return "High Risk"


def assign_risk_levels(
    probabilities: pd.Series | np.ndarray | list[float],
    thresholds: RiskThresholds | None = None,
) -> pd.Series:
    """Vectorized classification of churn probabilities into ordered risk segments."""
    cfg = thresholds or RiskThresholds()
    arr = np.asarray(probabilities, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D probabilities array, got shape {arr.shape}.")
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Probabilities contain NaN or infinite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("Probabilities must all lie within [0.0, 1.0].")

    labels = np.where(
        arr < cfg.low_max,
        "Low Risk",
        np.where(arr < cfg.high_min, "Medium Risk", "High Risk"),
    )
    return pd.Series(labels, name="risk_level", dtype="object")


def _extract_churn_yes_probabilities(pipeline: Pipeline, X_features: pd.DataFrame) -> np.ndarray:
    """Compute Churn = Yes (class 1) predicted probabilities from fitted pipeline."""
    if not isinstance(pipeline, Pipeline) or "classifier" not in pipeline.named_steps:
        raise ValueError("Model must be an sklearn Pipeline with a 'classifier' step.")
    classifier = pipeline.named_steps["classifier"]
    classes = list(getattr(classifier, "classes_", []))
    if 1 not in classes:
        raise ValueError(f"Positive class 1 (Churn = Yes) not found in classifier classes: {classes}")
    pos_idx = classes.index(1)

    probs = np.asarray(pipeline.predict_proba(X_features)[:, pos_idx], dtype=float)
    if np.any(np.isnan(probs)) or np.any(np.isinf(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Model produced invalid probabilities outside [0.0, 1.0].")
    return probs


def score_customer_risk(
    pipeline: Pipeline,
    df_cleaned: pd.DataFrame,
    customer_ids: pd.Series | None = None,
    actual_churn: pd.Series | None = None,
    thresholds: RiskThresholds | None = None,
) -> pd.DataFrame:
    """Score cleaned customer records and assign risk segments without mutating input.

    Expects cleaned customer DataFrame (with or without engineered features,
    with or without customerID/Churn). Preserves readable attributes for analysis.
    """
    if df_cleaned is None or df_cleaned.empty:
        raise ValueError("Input DataFrame is empty; cannot score customer risk.")

    work = df_cleaned.copy(deep=True)

    # Resolve customer IDs
    if customer_ids is not None:
        if len(customer_ids) != len(work):
            raise ValueError("Length of customer_ids does not match input DataFrame.")
        resolved_ids = pd.Series(customer_ids.values, index=work.index, name="customerID")
    elif "customerID" in work.columns:
        resolved_ids = work["customerID"].copy()
    else:
        raise ValueError("Missing 'customerID' column and no customer_ids Series provided.")

    # Resolve optional actual_churn labels (0/1 or Yes/No)
    resolved_actual: pd.Series | None = None
    if actual_churn is not None:
        if len(actual_churn) != len(work):
            raise ValueError("Length of actual_churn does not match input DataFrame.")
        resolved_actual = pd.Series(actual_churn.values, index=work.index, name="actual_churn")
    elif "Churn" in work.columns:
        raw_target = work["Churn"].astype("string").str.strip()
        if set(raw_target.dropna().unique()).issubset({"Yes", "No"}):
            resolved_actual = raw_target.map({"No": 0, "Yes": 1}).astype("int64")
        elif pd.api.types.is_numeric_dtype(work["Churn"]):
            resolved_actual = work["Churn"].astype("int64")

    # Validate core required columns before feature engineering
    required_core = ["tenure", "MonthlyCharges", "TotalCharges", "Contract"]
    missing_core = [c for c in required_core if c not in work.columns]
    if missing_core:
        raise ValueError(f"Missing required customer feature column(s): {missing_core}")

    # Add engineered features only if not already present (avoid duplicate engineering)
    if "service_count" not in work.columns or "tenure_group" not in work.columns:
        work = add_engineered_features(work)

    # Drop ID and target before scoring
    drop_cols = [c for c in ("customerID", "Churn") if c in work.columns]
    X_features = work.drop(columns=drop_cols)

    probs = _extract_churn_yes_probabilities(pipeline, X_features)
    risk_series = assign_risk_levels(probs, thresholds=thresholds)

    out = pd.DataFrame(index=work.index)
    out["customerID"] = resolved_ids.astype(str)
    out["churn_probability"] = np.round(probs, 6)
    out["churn_probability_pct"] = np.round(probs * 100.0, 2)
    out["risk_level"] = risk_series.values

    if resolved_actual is not None:
        out["actual_churn"] = resolved_actual.values

    for col in _CUSTOMER_ATTRIBUTE_COLS:
        if col in work.columns:
            out[col] = work[col].values

    out = out.sort_values(
        by=["churn_probability", "customerID"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return out


def analyze_risk_distribution(scored_df: pd.DataFrame) -> dict[str, Any]:
    """Compute dynamic segment counts, percentages, averages, and distributions."""
    if scored_df is None or scored_df.empty:
        raise ValueError("Scored DataFrame is empty; cannot compute risk distribution.")
    if "risk_level" not in scored_df.columns or "churn_probability" not in scored_df.columns:
        raise ValueError("Scored DataFrame must contain 'risk_level' and 'churn_probability'.")

    total = int(len(scored_df))
    has_actual = "actual_churn" in scored_df.columns and scored_df["actual_churn"].notna().any()
    has_charges = "MonthlyCharges" in scored_df.columns
    has_tenure = "tenure" in scored_df.columns

    segment_rows: list[dict[str, Any]] = []
    for level in RISK_LEVEL_ORDER:
        seg = scored_df[scored_df["risk_level"] == level]
        count = int(len(seg))
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0

        row: dict[str, Any] = {
            "risk_level": level,
            "customer_count": count,
            "customer_pct": pct,
            "avg_churn_probability": round(float(seg["churn_probability"].mean()), 4) if count > 0 else None,
            "avg_churn_probability_pct": round(float(seg["churn_probability"].mean()) * 100.0, 2) if count > 0 else None,
            "avg_monthly_charges": round(float(seg["MonthlyCharges"].mean()), 2) if (count > 0 and has_charges) else None,
            "avg_tenure": round(float(seg["tenure"].mean()), 2) if (count > 0 and has_tenure) else None,
        }
        if has_actual:
            valid_actual = seg["actual_churn"].dropna()
            if len(valid_actual) > 0:
                row["actual_churn_count"] = int(valid_actual.sum())
                row["actual_churn_rate_pct"] = round(float(valid_actual.mean()) * 100.0, 2)
            else:
                row["actual_churn_count"] = 0
                row["actual_churn_rate_pct"] = None
        segment_rows.append(row)

    segment_summary_df = pd.DataFrame(segment_rows)

    # Contract distribution within each risk segment
    contract_rows: list[dict[str, Any]] = []
    if "Contract" in scored_df.columns:
        for level in RISK_LEVEL_ORDER:
            seg = scored_df[scored_df["risk_level"] == level]
            seg_total = len(seg)
            if seg_total == 0:
                continue
            counts = seg["Contract"].value_counts()
            for contract_type, cnt in counts.items():
                contract_rows.append(
                    {
                        "risk_level": level,
                        "Contract": str(contract_type),
                        "customer_count": int(cnt),
                        "pct_within_risk": round((int(cnt) / seg_total) * 100.0, 2),
                    }
                )
    contract_distribution_df = pd.DataFrame(
        contract_rows,
        columns=["risk_level", "Contract", "customer_count", "pct_within_risk"],
    )

    counts_map = {r["risk_level"]: r["customer_count"] for r in segment_rows}
    pcts_map = {r["risk_level"]: r["customer_pct"] for r in segment_rows}

    return {
        "total_customers": total,
        "overall_avg_churn_probability": round(float(scored_df["churn_probability"].mean()), 4),
        "overall_avg_churn_probability_pct": round(float(scored_df["churn_probability"].mean()) * 100.0, 2),
        "counts_by_risk": counts_map,
        "pcts_by_risk": pcts_map,
        "segment_summary_df": segment_summary_df,
        "contract_distribution_df": contract_distribution_df,
        "has_actual_churn": bool(has_actual),
    }


def build_customer_risk_table(
    scored_df: pd.DataFrame,
    risk_filter: list[str] | None = None,
    sort_by: str = "churn_probability",
    ascending: bool = False,
) -> pd.DataFrame:
    """Build a readable customer-level risk table without transformed one-hot columns."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    if risk_filter is not None:
        df = df[df["risk_level"].isin(risk_filter)]

    if sort_by in df.columns and not df.empty:
        df = df.sort_values(by=sort_by, ascending=ascending, kind="mergesort")

    df["Predicted Churn Prob (%)"] = df["churn_probability"].map(lambda p: f"{p * 100:.1f}%")

    display_map = [
        ("customerID", "Customer ID"),
        ("Predicted Churn Prob (%)", "Predicted Churn Prob (%)"),
        ("risk_level", "Risk Level"),
        ("tenure", "Tenure (Months)"),
        ("Contract", "Contract"),
        ("MonthlyCharges", "Monthly Charges ($)"),
        ("InternetService", "Internet Service"),
        ("TechSupport", "Tech Support"),
    ]
    selected_cols = [src for src, _ in display_map if src in df.columns]
    rename_dict = {src: dst for src, dst in display_map if src in df.columns}

    return df[selected_cols].rename(columns=rename_dict).reset_index(drop=True)
