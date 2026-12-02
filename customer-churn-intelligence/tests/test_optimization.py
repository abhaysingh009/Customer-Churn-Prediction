"""Deterministic synthetic unit tests for Phase 5 optimization and threshold analysis."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.baseline import build_model_pipeline
from src.models.optimization import (
    analyze_thresholds_oof,
    compute_threshold_metrics,
    evaluate_pipeline_at_threshold,
    get_cv_splitter,
    get_tuning_specs,
    run_class_weight_experiment,
    save_optimized_artifacts,
)
from src.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)


def _make_synthetic_df(n: int = 50) -> pd.DataFrame:
    rows = []
    for i in range(n):
        tenure = (i * 2) % 72
        churn = "Yes" if (i % 4 == 0) else "No"
        rows.append(
            {
                "customerID": f"OPT-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 5 == 0 else 0,
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No" if i % 3 == 0 else "Yes",
                "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 3 == 1 else "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes" if i % 4 == 1 else "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 2 == 0 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if i % 2 == 0 else "Credit card (automatic)",
                "MonthlyCharges": 30.0 + (i * 1.5),
                "TotalCharges": " " if tenure == 0 else str(float(tenure * 45)),
                "Churn": churn,
            }
        )
    return pd.DataFrame(rows)


class TestOptimizationPhase5(unittest.TestCase):
    """Test suite for Phase 5 class weighting, tuning specs, and threshold analysis."""

    def setUp(self) -> None:
        self.raw_df = _make_synthetic_df(50)
        cleaned_df, _ = clean_telco_data(self.raw_df)
        featured_df = add_engineered_features(cleaned_df)
        X, y, ids = separate_features_target_ids(featured_df)
        self.feature_lists = get_feature_lists(X)
        self.split = split_train_test(X, y, ids, test_size=0.2, random_state=42)

    def test_tuning_specs_and_cv_reproducibility(self) -> None:
        specs = get_tuning_specs(random_state=42)
        self.assertEqual(
            set(specs.keys()), {"Logistic Regression", "Decision Tree", "Random Forest"}
        )
        cv1 = list(get_cv_splitter(5, 42).split(self.split["X_train"], self.split["y_train"]))
        cv2 = list(get_cv_splitter(5, 42).split(self.split["X_train"], self.split["y_train"]))
        for (tr1, va1), (tr2, va2) in zip(cv1, cv2):
            np.testing.assert_array_equal(tr1, tr2)
            np.testing.assert_array_equal(va1, va2)

    def test_class_weight_experiment_output(self) -> None:
        cw_df = run_class_weight_experiment(
            self.split["X_train"], self.split["y_train"], self.feature_lists, random_state=42
        )
        self.assertEqual(len(cw_df), 6)
        self.assertTrue(np.isfinite(cw_df["cv_f1_mean"]).all())

    def test_threshold_metrics_edge_cases_and_auc_invariance(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.6, 0.9])

        # Threshold 0.0 -> predicts all 1
        all_one = compute_threshold_metrics(y_true, y_prob, 0.0)
        self.assertEqual(all_one["recall"], 1.0)
        self.assertEqual(all_one["tn"], 0)
        self.assertEqual(all_one["fp"], 2)

        # Threshold 1.0 -> predicts all 0
        all_zero = compute_threshold_metrics(y_true, y_prob, 1.0)
        self.assertEqual(all_zero["recall"], 0.0)
        self.assertEqual(all_zero["precision"], 0.0)
        self.assertEqual(all_zero["tp"], 0)

        # ROC-AUC and PR-AUC must be invariant across decision thresholds
        preproc = build_preprocessing_pipeline(
            self.feature_lists["numerical"],
            self.feature_lists["categorical"],
            self.feature_lists["binary"],
        )
        pipe = build_model_pipeline(preproc, LogisticRegression(max_iter=500, random_state=42))
        pipe.fit(self.split["X_train"], self.split["y_train"])

        res_low = evaluate_pipeline_at_threshold(
            pipe, self.split["X_test"], self.split["y_test"], 0.25, "Low"
        )
        res_high = evaluate_pipeline_at_threshold(
            pipe, self.split["X_test"], self.split["y_test"], 0.75, "High"
        )
        self.assertEqual(
            res_low["threshold_independent_metrics"]["roc_auc"],
            res_high["threshold_independent_metrics"]["roc_auc"],
        )
        self.assertEqual(
            res_low["threshold_independent_metrics"]["pr_auc"],
            res_high["threshold_independent_metrics"]["pr_auc"],
        )

    def test_oof_threshold_selection_and_artifact_persistence(self) -> None:
        preproc = build_preprocessing_pipeline(
            self.feature_lists["numerical"],
            self.feature_lists["categorical"],
            self.feature_lists["binary"],
        )
        pipe = build_model_pipeline(preproc, LogisticRegression(max_iter=500, random_state=42))
        pipe.fit(self.split["X_train"], self.split["y_train"])

        th_df, summary = analyze_thresholds_oof(
            pipe, self.split["X_train"], self.split["y_train"], random_state=42
        )
        self.assertEqual(len(th_df), 17)
        sel = summary["best_f1_threshold"]["threshold"]

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_optimized_artifacts(
                best_model_name="Logistic Regression",
                best_pipeline=pipe,
                selected_threshold=sel,
                balanced_candidate_name="Logistic Regression",
                balanced_pipeline=pipe,
                metadata={"test": True},
                output_dir=tmpdir,
            )
            self.assertTrue(saved["best_tuned_model"].exists())
            self.assertTrue(saved["selected_threshold"].exists())
            loaded_thresh = json.loads(Path(saved["selected_threshold"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded_thresh["selected_threshold"], round(float(sel), 2))


if __name__ == "__main__":
    unittest.main()
