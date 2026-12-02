"""Baseline ML model definitions, sklearn Pipeline construction, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.pipeline import build_preprocessing_pipeline


def get_baseline_model_specs(random_state: int = 42) -> dict[str, dict[str, Any]]:
    """Return baseline classifier specifications with reproducible seeds."""
    return {
        "Dummy Classifier": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "is_reference_baseline": True,
            "description": "Always predicts the majority class (No=0). Reference baseline.",
        },
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
            "is_reference_baseline": False,
            "description": "Linear classification baseline with standard class weighting.",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=random_state),
            "is_reference_baseline": False,
            "description": "Non-linear single-tree baseline with default splitting.",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(n_estimators=100, random_state=random_state),
            "is_reference_baseline": False,
            "description": "Bagged ensemble baseline with 100 decision trees.",
        },
    }


def build_model_pipeline(preprocessor: Any, classifier: Any) -> Pipeline:
    """Create an unfitted sklearn Pipeline combining preprocessor and classifier."""
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", clone(classifier)),
        ]
    )


def train_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_lists: dict[str, list[str]],
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Build and fit all baseline model pipelines strictly on training data."""
    base_preprocessor = build_preprocessing_pipeline(
        numerical_features=feature_lists["numerical"],
        categorical_features=feature_lists["categorical"],
        binary_features=feature_lists.get("binary", []),
        scale_numeric=True,
    )

    specs = get_baseline_model_specs(random_state=random_state)
    fitted_models: dict[str, dict[str, Any]] = {}

    for model_name, spec in specs.items():
        pipeline = build_model_pipeline(base_preprocessor, spec["estimator"])
        pipeline.fit(X_train, y_train)
        fitted_models[model_name] = {
            "pipeline": pipeline,
            "is_reference_baseline": spec["is_reference_baseline"],
            "description": spec["description"],
        }

    return fitted_models


def save_baseline_artifacts(
    fitted_models: dict[str, dict[str, Any]],
    evaluation_metrics: dict[str, Any],
    dataset_name: str,
    feature_lists: dict[str, list[str]],
    split_info: dict[str, Any],
    random_state: int = 42,
    output_dir: str | Path = "models/baseline",
) -> dict[str, Path]:
    """Persist complete fitted pipelines (joblib) and model metadata JSON.

    Security note: joblib artifacts should only be loaded from trusted sources.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_files: dict[str, Path] = {}

    for model_name, info in fitted_models.items():
        slug = model_name.lower().replace(" ", "_")
        artifact_path = out_dir / f"{slug}.joblib"
        joblib.dump(info["pipeline"], artifact_path)
        saved_files[model_name] = artifact_path

    metadata = {
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset": dataset_name,
        "positive_class": "Churn = Yes (1)",
        "random_seed": random_state,
        "feature_configuration": feature_lists,
        "split_configuration": split_info,
        "serialization_warning": (
            "joblib artifacts execute arbitrary Python objects on load; "
            "only load artifacts from trusted sources."
        ),
        "artifacts": {name: str(path.name) for name, path in saved_files.items()},
        "evaluation_metrics": evaluation_metrics,
    }

    metadata_path = out_dir / "baseline_model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    saved_files["metadata"] = metadata_path
    return saved_files
