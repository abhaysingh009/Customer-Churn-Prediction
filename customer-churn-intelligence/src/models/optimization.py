"""Phase 5 model improvement: class weighting, CV tuning, and threshold analysis."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.models.baseline import build_model_pipeline
from src.preprocessing.pipeline import build_preprocessing_pipeline


def get_cv_splitter(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    """Return a reproducible StratifiedKFold cross-validator."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _get_scoring_dict() -> dict[str, Any]:
    """Return CV scoring metrics with explicit positive class = 1."""
    return {
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }


def run_class_weight_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_lists: dict[str, list[str]],
    random_state: int = 42,
) -> pd.DataFrame:
    """Experiment A: Compare standard vs class_weight='balanced' via 5-fold CV on X_train."""
    base_preprocessor = build_preprocessing_pipeline(
        numerical_features=feature_lists["numerical"],
        categorical_features=feature_lists["categorical"],
        binary_features=feature_lists.get("binary", []),
        scale_numeric=True,
    )
    cv = get_cv_splitter(n_splits=5, random_state=random_state)
    scoring = _get_scoring_dict()

    candidates = [
        ("Logistic Regression", "Standard (None)", LogisticRegression(max_iter=1000, class_weight=None, random_state=random_state)),
        ("Logistic Regression", "Balanced", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ("Decision Tree", "Standard (None)", DecisionTreeClassifier(class_weight=None, random_state=random_state)),
        ("Decision Tree", "Balanced", DecisionTreeClassifier(class_weight="balanced", random_state=random_state)),
        ("Random Forest", "Standard (None)", RandomForestClassifier(n_estimators=100, class_weight=None, random_state=random_state)),
        ("Random Forest", "Balanced", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=random_state)),
    ]

    rows: list[dict[str, Any]] = []
    for family, weight_label, clf in candidates:
        pipe = build_model_pipeline(base_preprocessor, clf)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        oof_preds = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict", n_jobs=1)
        cm = confusion_matrix(y_train, oof_preds, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        rows.append(
            {
                "model_family": family,
                "class_weight": weight_label,
                "cv_precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
                "cv_recall_mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_f1_std": round(float(np.std(cv_res["test_f1"])), 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "cv_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "oof_fp": fp,
                "oof_fn": fn,
                "oof_tp": tp,
                "oof_tn": tn,
            }
        )

    return pd.DataFrame(rows)


def get_tuning_specs(random_state: int = 42) -> dict[str, dict[str, Any]]:
    """Return computationally reasonable, compatible hyperparameter grids."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(solver="lbfgs", max_iter=1000, random_state=random_state),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=random_state),
            "param_grid": {
                "classifier__max_depth": [None, 3, 5, 8, 12],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__min_samples_leaf": [1, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=random_state),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 5, 10, 15],
                "classifier__min_samples_leaf": [1, 2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    }


def run_hyperparameter_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_lists: dict[str, list[str]],
    random_state: int = 42,
) -> dict[str, Any]:
    """Experiment B: 5-fold StratifiedKFold GridSearchCV strictly on X_train."""
    base_preprocessor = build_preprocessing_pipeline(
        numerical_features=feature_lists["numerical"],
        categorical_features=feature_lists["categorical"],
        binary_features=feature_lists.get("binary", []),
        scale_numeric=True,
    )
    cv = get_cv_splitter(n_splits=5, random_state=random_state)
    scoring = _get_scoring_dict()
    specs = get_tuning_specs(random_state=random_state)

    tuned_models: dict[str, Any] = {}
    cv_summary_rows: list[dict[str, Any]] = []
    all_cv_rows: list[dict[str, Any]] = []

    for model_name, spec in specs.items():
        t0 = time.perf_counter()
        pipe = build_model_pipeline(base_preprocessor, spec["estimator"])
        if model_name == "Random Forest":
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=spec["param_grid"],
                n_iter=16,
                scoring=scoring,
                refit="f1",
                cv=cv,
                n_jobs=2,
                random_state=random_state,
                return_train_score=False,
            )
        else:
            search = GridSearchCV(
                estimator=pipe,
                param_grid=spec["param_grid"],
                scoring=scoring,
                refit="f1",
                cv=cv,
                n_jobs=2,
                return_train_score=False,
            )
        search.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"Tuned {model_name} ({len(search.cv_results_['params'])} candidates) in {elapsed}s", flush=True)

        best_idx = int(search.best_index_)
        cv_res = search.cv_results_

        summary_row = {
            "model_name": model_name,
            "best_params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
            "cv_f1_mean": round(float(cv_res["mean_test_f1"][best_idx]), 4),
            "cv_f1_std": round(float(cv_res["std_test_f1"][best_idx]), 4),
            "cv_recall_mean": round(float(cv_res["mean_test_recall"][best_idx]), 4),
            "cv_precision_mean": round(float(cv_res["mean_test_precision"][best_idx]), 4),
            "cv_roc_auc_mean": round(float(cv_res["mean_test_roc_auc"][best_idx]), 4),
            "cv_pr_auc_mean": round(float(cv_res["mean_test_pr_auc"][best_idx]), 4),
            "fit_seconds": elapsed,
            "n_candidates": len(cv_res["params"]),
        }
        cv_summary_rows.append(summary_row)
        tuned_models[model_name] = {
            "best_estimator": search.best_estimator_,
            "summary": summary_row,
        }

        for idx, params in enumerate(cv_res["params"]):
            all_cv_rows.append(
                {
                    "model_name": model_name,
                    "params": json.dumps({k.replace("classifier__", ""): v for k, v in params.items()}),
                    "mean_test_f1": round(float(cv_res["mean_test_f1"][idx]), 4),
                    "std_test_f1": round(float(cv_res["std_test_f1"][idx]), 4),
                    "mean_test_recall": round(float(cv_res["mean_test_recall"][idx]), 4),
                    "mean_test_precision": round(float(cv_res["mean_test_precision"][idx]), 4),
                    "mean_test_roc_auc": round(float(cv_res["mean_test_roc_auc"][idx]), 4),
                    "mean_test_pr_auc": round(float(cv_res["mean_test_pr_auc"][idx]), 4),
                }
            )

    cv_summary_df = (
        pd.DataFrame(cv_summary_rows)
        .sort_values(by=["cv_f1_mean", "cv_roc_auc_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    all_cv_df = pd.DataFrame(all_cv_rows)

    best_model_name = str(cv_summary_df.iloc[0]["model_name"])
    return {
        "tuned_models": tuned_models,
        "cv_summary_df": cv_summary_df,
        "all_cv_df": all_cv_df,
        "best_model_name": best_model_name,
    }


def compute_threshold_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent classification metrics at a given probability cutoff."""
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def analyze_thresholds_oof(
    best_estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Experiment C: Generate OOF probabilities on X_train and evaluate thresholds."""
    if thresholds is None:
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]

    cv = get_cv_splitter(n_splits=5, random_state=random_state)
    oof_probs = cross_val_predict(
        best_estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]

    rows = [compute_threshold_metrics(y_train, oof_probs, t) for t in thresholds]
    threshold_df = pd.DataFrame(rows)

    best_f1_row = threshold_df.sort_values(
        by=["f1_score", "precision"], ascending=[False, False]
    ).iloc[0]

    def _target_recall_row(min_recall: float) -> dict[str, Any] | None:
        qualifying = threshold_df[threshold_df["recall"] >= min_recall]
        if qualifying.empty:
            return None
        chosen = qualifying.sort_values(
            by=["precision", "f1_score"], ascending=[False, False]
        ).iloc[0]
        return chosen.to_dict()

    ref_050 = threshold_df[threshold_df["threshold"] == 0.50]
    summary = {
        "method": "5-fold StratifiedKFold out-of-fold (OOF) probability predictions on X_train only",
        "best_f1_threshold": best_f1_row.to_dict(),
        "reference_050": ref_050.iloc[0].to_dict() if not ref_050.empty else None,
        "recall_ge_60": _target_recall_row(0.60),
        "recall_ge_70": _target_recall_row(0.70),
        "recall_ge_80": _target_recall_row(0.80),
    }
    return threshold_df, summary


def evaluate_pipeline_at_threshold(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    model_label: str,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on held-out X_test at a specified probability threshold."""
    y_true = np.asarray(y_test, dtype=int)
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    probs = pipeline.predict_proba(X_test)
    pos_idx = classes.index(1) if 1 in classes else 1
    y_prob = np.asarray(probs[:, pos_idx], dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No (0)", "Yes (1)"],
        output_dict=True,
        zero_division=0,
    )

    has_both = len(np.unique(y_true)) >= 2
    roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None
    pr_auc = round(float(average_precision_score(y_true, y_prob)), 4) if has_both else None

    return {
        "model_label": model_label,
        "threshold": round(float(threshold), 2),
        "threshold_dependent_metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        },
        "threshold_independent_metrics": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
    }


def save_optimized_artifacts(
    best_model_name: str,
    best_pipeline: Pipeline,
    selected_threshold: float,
    balanced_candidate_name: str | None,
    balanced_pipeline: Pipeline | None,
    metadata: dict[str, Any],
    output_dir: str | Path = "models/optimized",
) -> dict[str, Path]:
    """Persist Phase 5 optimized pipeline(s), selected threshold, and metadata separately."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    best_path = out_dir / "best_tuned_model.joblib"
    joblib.dump(best_pipeline, best_path)
    saved["best_tuned_model"] = best_path

    if balanced_pipeline is not None and balanced_candidate_name != best_model_name:
        bal_path = out_dir / "best_balanced_model.joblib"
        joblib.dump(balanced_pipeline, bal_path)
        saved["best_balanced_model"] = bal_path

    thresh_path = out_dir / "selected_threshold.json"
    with thresh_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_model_name,
                "selected_threshold": round(float(selected_threshold), 2),
                "selection_criterion": "Maximum OOF F1-score on training data",
            },
            f,
            indent=2,
        )
    saved["selected_threshold"] = thresh_path

    meta_path = out_dir / "optimized_model_metadata.json"
    full_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "serialization_warning": (
            "joblib artifacts execute arbitrary Python objects on load; "
            "only load artifacts from trusted sources."
        ),
        **metadata,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(full_meta, f, indent=2)
    saved["metadata"] = meta_path

    return saved
