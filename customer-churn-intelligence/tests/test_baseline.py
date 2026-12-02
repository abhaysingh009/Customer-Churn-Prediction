"""Deterministic unit tests for Phase 4 baseline model training and evaluation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.cleaning import clean_telco_data
from src.evaluation.metrics import evaluate_all_models, evaluate_classifier
from src.features.engineering import add_engineered_features
from src.models.baseline import get_baseline_model_specs, train_baseline_models
from src.preprocessing.pipeline import (
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)


def _make_synthetic_dataset(n: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n):
        tenure = (i * 2) % 72
        churn = "Yes" if (i % 4 == 0) else "No"
        rows.append(
            {
                "customerID": f"ID-{i:04d}",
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


class TestBaselineModels(unittest.TestCase):
    """Test suite for baseline model pipelines and evaluation."""

    def setUp(self) -> None:
        raw_df = _make_synthetic_dataset(40)
        cleaned_df, _ = clean_telco_data(raw_df)
        featured_df = add_engineered_features(cleaned_df)
        X, y, ids = separate_features_target_ids(featured_df)
        self.feature_lists = get_feature_lists(X)
        self.split = split_train_test(X, y, ids, test_size=0.25, random_state=42)

    def test_model_specs_and_pipeline_composition(self) -> None:
        specs = get_baseline_model_specs(random_state=42)
        self.assertEqual(
            set(specs.keys()),
            {"Dummy Classifier", "Logistic Regression", "Decision Tree", "Random Forest"},
        )
        self.assertTrue(specs["Dummy Classifier"]["is_reference_baseline"])

        fitted = train_baseline_models(
            self.split["X_train"],
            self.split["y_train"],
            self.feature_lists,
            random_state=42,
        )
        for name, info in fitted.items():
            pipe = info["pipeline"]
            self.assertIsInstance(pipe, Pipeline)
            self.assertIn("preprocessor", pipe.named_steps)
            self.assertIn("classifier", pipe.named_steps)
            feature_names = list(pipe.named_steps["preprocessor"].get_feature_names_out())
            self.assertFalse(any("customerID" in f for f in feature_names))
            self.assertFalse(any("Churn" in f for f in feature_names))

    def test_evaluation_metrics_confusion_matrix_and_dummy_benchmark(self) -> None:
        fitted = train_baseline_models(
            self.split["X_train"],
            self.split["y_train"],
            self.feature_lists,
            random_state=42,
        )
        results, comp_df = evaluate_all_models(
            fitted, self.split["X_test"], self.split["y_test"]
        )

        self.assertEqual(len(comp_df), 4)
        for name, res in results.items():
            cm = np.array(res["confusion_matrix"])
            self.assertEqual(cm.shape, (2, 2))
            self.assertEqual(int(cm.sum()), len(self.split["y_test"]))
            for m_val in res["metrics"].values():
                self.assertIsNotNone(m_val)
                self.assertTrue(np.isfinite(m_val))

        dummy = results["Dummy Classifier"]["metrics"]
        self.assertEqual(dummy["recall"], 0.0)
        self.assertEqual(dummy["f1_score"], 0.0)

    def test_reproducibility_with_fixed_seed(self) -> None:
        fitted_a = train_baseline_models(
            self.split["X_train"], self.split["y_train"], self.feature_lists, random_state=42
        )
        fitted_b = train_baseline_models(
            self.split["X_train"], self.split["y_train"], self.feature_lists, random_state=42
        )
        _, comp_a = evaluate_all_models(fitted_a, self.split["X_test"], self.split["y_test"])
        _, comp_b = evaluate_all_models(fitted_b, self.split["X_test"], self.split["y_test"])
        pd.testing.assert_frame_equal(comp_a, comp_b)

    def test_single_class_edge_case_in_y_test(self) -> None:
        fitted = train_baseline_models(
            self.split["X_train"], self.split["y_train"], self.feature_lists, random_state=42
        )
        single_class_y = pd.Series(np.zeros(len(self.split["X_test"]), dtype=int))
        res = evaluate_classifier(
            fitted["Logistic Regression"]["pipeline"],
            self.split["X_test"],
            single_class_y,
            model_name="Logistic Regression",
        )
        self.assertIsNone(res["metrics"]["roc_auc"])
        self.assertIsNone(res["metrics"]["pr_auc"])
        self.assertEqual(res["metrics"]["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
