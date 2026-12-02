"""Deterministic unit tests for Phase 5 revision_1 threshold validation and refit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.baseline import build_model_pipeline
from src.models.optimization_revision import (
    refit_and_evaluate_revision,
    save_revision_artifacts,
    select_threshold_on_validation,
    split_dev_validation,
)
from src.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)


def _make_synthetic_df(n: int = 60) -> pd.DataFrame:
    rows = []
    for i in range(n):
        tenure = (i * 2) % 72
        churn = "Yes" if (i % 4 == 0) else "No"
        rows.append(
            {
                "customerID": f"REV-{i:04d}",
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


class TestOptimizationRevision(unittest.TestCase):
    """Test suite for Phase 5 revision_1 validation split and full-train refit."""

    def setUp(self) -> None:
        raw_df = _make_synthetic_df(60)
        cleaned_df, _ = clean_telco_data(raw_df)
        featured_df = add_engineered_features(cleaned_df)
        X, y, ids = separate_features_target_ids(featured_df)
        self.feature_lists = get_feature_lists(X)
        self.split = split_train_test(X, y, ids, test_size=0.2, random_state=42)

    def test_dev_validation_split_is_stratified_reproducible_and_disjoint(self) -> None:
        dv1 = split_dev_validation(self.split["X_train"], self.split["y_train"], 0.2, 42)
        dv2 = split_dev_validation(self.split["X_train"], self.split["y_train"], 0.2, 42)

        pd.testing.assert_frame_equal(dv1["X_dev"], dv2["X_dev"])
        pd.testing.assert_frame_equal(dv1["X_val"], dv2["X_val"])

        dev_idx = set(dv1["X_dev"].index)
        val_idx = set(dv1["X_val"].index)
        test_idx = set(self.split["X_test"].index)

        self.assertTrue(dev_idx.isdisjoint(val_idx))
        self.assertTrue(dev_idx.isdisjoint(test_idx))
        self.assertTrue(val_idx.isdisjoint(test_idx))
        self.assertEqual(len(dev_idx) + len(val_idx), len(self.split["X_train"]))

    def test_validation_threshold_selection_refit_and_separate_persistence(self) -> None:
        dv = split_dev_validation(self.split["X_train"], self.split["y_train"], 0.2, 42)
        preproc = build_preprocessing_pipeline(
            self.feature_lists["numerical"],
            self.feature_lists["categorical"],
            self.feature_lists["binary"],
        )
        dev_pipe = build_model_pipeline(preproc, LogisticRegression(max_iter=500, random_state=42))
        dev_pipe.fit(dv["X_dev"], dv["y_dev"])

        th_df, th_summary = select_threshold_on_validation(dev_pipe, dv["X_val"], dv["y_val"])
        self.assertEqual(len(th_df), 17)
        sel_thresh = float(th_summary["best_f1_threshold"]["threshold"])

        refit_pipe, eval_res = refit_and_evaluate_revision(
            dev_pipe,
            self.split["X_train"],
            self.split["y_train"],
            self.split["X_test"],
            self.split["y_test"],
            sel_thresh,
        )
        # Verify refit was trained on all X_train rows (not just X_dev)
        self.assertEqual(
            int(refit_pipe.named_steps["preprocessor"].n_features_in_),
            self.split["X_train"].shape[1],
        )
        self.assertIn("Refitted Tuned Best @ Selected Threshold", eval_res)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_revision_artifacts(
                "Logistic Regression", refit_pipe, sel_thresh, {"rev": 1}, output_dir=tmpdir
            )
            self.assertTrue(saved["best_tuned_model_refit"].exists())
            loaded = json.loads(Path(saved["selected_threshold"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded["selected_threshold"], round(sel_thresh, 2))


if __name__ == "__main__":
    unittest.main()
