"""
Unit tests for Phase 6 explainability module (src/models/explainability.py).

Uses a small synthetic dataset (60 rows) to avoid requiring the full real dataset.
Where the actual revision_1 model is needed, it is loaded from the known artifact path.
Tests that depend on the saved model artifact are skipped when the artifact is absent
(e.g. CI without model artifacts).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers — build a tiny synthetic dataset that mirrors the Telco schema
# ---------------------------------------------------------------------------

def _make_synthetic_df(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Return a tiny DataFrame with the same column structure as cleaned Telco data."""
    rng = np.random.default_rng(seed)
    yes_no = ["Yes", "No"]
    df = pd.DataFrame(
        {
            "customerID": [f"CUST-{i:04d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.choice([0, 1], n).astype(int),
            "Partner": rng.choice(yes_no, n),
            "Dependents": rng.choice(yes_no, n),
            "tenure": rng.integers(1, 73, n).astype(float),
            "PhoneService": rng.choice(yes_no, n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "PaperlessBilling": rng.choice(yes_no, n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
            ),
            "MonthlyCharges": rng.uniform(20.0, 120.0, n).round(2),
            "TotalCharges": rng.uniform(50.0, 8000.0, n).round(2),
            "Churn": rng.choice(yes_no, n),
        }
    )
    return df


def _get_synthetic_pipeline(df: pd.DataFrame):
    """Fit a minimal sklearn Pipeline on synthetic data mirroring the project structure."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier

    from src.data.cleaning import clean_telco_data
    from src.features.engineering import add_engineered_features
    from src.preprocessing.pipeline import (
        get_feature_lists,
        separate_features_target_ids,
    )
    from sklearn.pipeline import Pipeline as SKPipeline

    cleaned, _ = clean_telco_data(df)
    eng = add_engineered_features(cleaned)
    X, y, _ = separate_features_target_ids(eng)
    feat_lists = get_feature_lists(X)
    num_feats = feat_lists["numerical"]
    bin_feats = feat_lists["binary"]
    cat_feats = feat_lists["categorical"]

    # Build a preprocessor identical in structure to the production one
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    bin_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_feats),
        ("bin", bin_pipe, bin_feats),
        ("cat", cat_pipe, cat_feats),
    ])

    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    pipeline = SKPipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(X, y)
    return pipeline, X, y


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------

class TestFormatReadableFeatureName(unittest.TestCase):
    """Test the feature name formatter."""

    def setUp(self):
        from src.models.explainability import format_readable_feature_name
        self.fmt = format_readable_feature_name

    def test_num_prefix_known(self):
        self.assertEqual(self.fmt("num__tenure"), "Tenure (months)")

    def test_num_prefix_monthly_charges(self):
        self.assertEqual(self.fmt("num__MonthlyCharges"), "Monthly Charges ($)")

    def test_bin_prefix(self):
        self.assertEqual(self.fmt("bin__SeniorCitizen"), "Senior Citizen (0/1)")

    def test_cat_prefix_with_value(self):
        result = self.fmt("cat__gender_Female")
        self.assertIn("Gender", result)
        self.assertIn("Female", result)

    def test_no_prefix_passthrough(self):
        result = self.fmt("unknown_feature")
        self.assertEqual(result, "unknown_feature")

    def test_service_count(self):
        self.assertEqual(self.fmt("num__service_count"), "Active Service Count")

    def test_cat_tenure_group_underscore_column(self):
        self.assertEqual(self.fmt("cat__tenure_group_0-12m"), "Tenure Group: 0-12m")


class TestLoadModelAndThreshold(unittest.TestCase):
    """Test load_authoritative_model_and_threshold."""

    def test_missing_model_raises(self):
        from src.models.explainability import load_authoritative_model_and_threshold
        with self.assertRaises(FileNotFoundError):
            load_authoritative_model_and_threshold(
                model_path="nonexistent_model.joblib",
                threshold_path=PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json",
            )

    def test_missing_threshold_raises(self):
        from src.models.explainability import load_authoritative_model_and_threshold
        model_path = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
        if not model_path.exists():
            self.skipTest("revision_1 model artifact not present")
        with self.assertRaises(FileNotFoundError):
            load_authoritative_model_and_threshold(
                model_path=model_path,
                threshold_path="nonexistent_threshold.json",
            )


class TestExtractPositiveShapMatrix(unittest.TestCase):
    """Test _extract_positive_shap_matrix normalization logic."""

    def _call(self, raw, expected_value, pos_idx=1, n_samples=10, n_features=5):
        from src.models.explainability import _extract_positive_shap_matrix
        return _extract_positive_shap_matrix(raw, expected_value, pos_idx, n_samples, n_features)

    def test_3d_array_extraction(self):
        raw = np.zeros((10, 5, 2))
        raw[:, :, 1] = 0.5
        arr, base = self._call(raw, [0.3, 0.7], pos_idx=1, n_samples=10, n_features=5)
        self.assertEqual(arr.shape, (10, 5))
        np.testing.assert_allclose(arr, 0.5)
        self.assertAlmostEqual(base, 0.7)

    def test_list_of_arrays(self):
        class0 = np.ones((10, 5)) * 0.1
        class1 = np.ones((10, 5)) * 0.9
        raw = [class0, class1]
        arr, base = self._call(raw, [0.2, 0.8], pos_idx=1, n_samples=10, n_features=5)
        self.assertEqual(arr.shape, (10, 5))
        np.testing.assert_allclose(arr, 0.9)

    def test_shape_mismatch_raises(self):
        raw = np.zeros((10, 5, 2))
        with self.assertRaises(ValueError):
            self._call(raw, [0.3, 0.7], pos_idx=1, n_samples=8, n_features=5)


class TestComputeShapValues(unittest.TestCase):
    """Test compute_shap_values_for_churn with synthetic pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.df = _make_synthetic_df(n=60, seed=42)
        cls.pipeline, cls.X, cls.y = _get_synthetic_pipeline(cls.df)

    def test_output_shape(self):
        from src.models.explainability import compute_shap_values_for_churn
        result = compute_shap_values_for_churn(self.pipeline, self.X, sample_size=30, random_state=42)
        sv = result["shap_values"]
        n_features = result["X_transformed"].shape[1]
        self.assertEqual(sv.shape, (30, n_features))

    def test_feature_name_alignment(self):
        from src.models.explainability import compute_shap_values_for_churn
        result = compute_shap_values_for_churn(self.pipeline, self.X, sample_size=20, random_state=42)
        self.assertEqual(len(result["feature_names"]), result["shap_values"].shape[1])
        self.assertEqual(len(result["readable_feature_names"]), result["shap_values"].shape[1])

    def test_positive_class_index_1(self):
        """Classifier must have class 1 (Churn=Yes) in its classes_."""
        clf = self.pipeline.named_steps["classifier"]
        self.assertIn(1, list(clf.classes_))

    def test_reproducible_sampling(self):
        from src.models.explainability import compute_shap_values_for_churn
        r1 = compute_shap_values_for_churn(self.pipeline, self.X, sample_size=20, random_state=42)
        r2 = compute_shap_values_for_churn(self.pipeline, self.X, sample_size=20, random_state=42)
        np.testing.assert_array_equal(
            r1["X_sample_raw"].index.values,
            r2["X_sample_raw"].index.values,
        )

    def test_empty_dataframe_raises(self):
        from src.models.explainability import compute_shap_values_for_churn
        empty = self.X.iloc[0:0].copy()
        with self.assertRaises(ValueError):
            compute_shap_values_for_churn(self.pipeline, empty)


class TestComputeGlobalImportance(unittest.TestCase):
    """Test compute_global_importance output structure."""

    @classmethod
    def setUpClass(cls):
        df = _make_synthetic_df(n=60, seed=0)
        cls.pipeline, cls.X, cls.y = _get_synthetic_pipeline(df)

        from src.models.explainability import compute_shap_values_for_churn
        cls.result = compute_shap_values_for_churn(cls.pipeline, cls.X, sample_size=40, random_state=42)

    def test_output_columns(self):
        from src.models.explainability import compute_global_importance
        df = compute_global_importance(
            self.result["shap_values"],
            self.result["X_transformed"],
            self.result["feature_names"],
            self.result["readable_feature_names"],
        )
        for col in ["rank", "feature_label", "mean_abs_shap", "direction_summary"]:
            self.assertIn(col, df.columns)

    def test_sorted_descending(self):
        from src.models.explainability import compute_global_importance
        df = compute_global_importance(
            self.result["shap_values"],
            self.result["X_transformed"],
            self.result["feature_names"],
            self.result["readable_feature_names"],
        )
        vals = df["mean_abs_shap"].values
        self.assertTrue(all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)))

    def test_rank_starts_at_1(self):
        from src.models.explainability import compute_global_importance
        df = compute_global_importance(
            self.result["shap_values"],
            self.result["X_transformed"],
            self.result["feature_names"],
            self.result["readable_feature_names"],
        )
        self.assertEqual(int(df["rank"].iloc[0]), 1)


class TestExplainIndividualCustomer(unittest.TestCase):
    """Test explain_individual_customer output structure."""

    @classmethod
    def setUpClass(cls):
        df = _make_synthetic_df(n=60, seed=7)
        cls.pipeline, cls.X, cls.y = _get_synthetic_pipeline(df)

    def test_output_keys(self):
        from src.models.explainability import explain_individual_customer
        row = self.X.iloc[[0]]
        result = explain_individual_customer(self.pipeline, row, customer_id="TEST-001", threshold=0.5)
        for key in [
            "customer_id", "predicted_probability", "threshold",
            "predicted_class_at_threshold", "base_value",
            "top_increasing_factors", "top_decreasing_factors",
            "all_contributions", "shap_explanation",
        ]:
            self.assertIn(key, result)

    def test_predicted_probability_in_range(self):
        from src.models.explainability import explain_individual_customer
        row = self.X.iloc[[0]]
        result = explain_individual_customer(self.pipeline, row, customer_id="X", threshold=0.5)
        self.assertGreaterEqual(result["predicted_probability"], 0.0)
        self.assertLessEqual(result["predicted_probability"], 1.0)

    def test_wrong_row_count_raises(self):
        from src.models.explainability import explain_individual_customer
        with self.assertRaises(ValueError):
            explain_individual_customer(self.pipeline, self.X.iloc[:3], customer_id="BAD", threshold=0.5)

    def test_shap_explanation_has_values(self):
        import shap as shap_lib
        from src.models.explainability import explain_individual_customer
        row = self.X.iloc[[1]]
        result = explain_individual_customer(self.pipeline, row, customer_id="X2", threshold=0.5)
        exp = result["shap_explanation"]
        self.assertIsInstance(exp, shap_lib.Explanation)
        self.assertEqual(len(exp.values), result["all_contributions"].shape[0])


    def test_shap_additivity_matches_probability(self):
        from src.models.explainability import explain_individual_customer
        row = self.X.iloc[[0]]
        result = explain_individual_customer(self.pipeline, row, customer_id="ADD-1", threshold=0.60)
        exp = result["shap_explanation"]
        reconstructed = float(exp.base_values + np.sum(exp.values))
        raw_prob = float(self.pipeline.predict_proba(row)[0, 1])
        self.assertAlmostEqual(reconstructed, raw_prob, places=6)

    def test_missing_and_unexpected_values_handled_safely(self):
        from src.models.explainability import explain_individual_customer
        row = self.X.iloc[[0]].copy()
        row.loc[row.index[0], "TotalCharges"] = np.nan
        row.loc[row.index[0], "Contract"] = "Unknown-Contract-Type"
        result = explain_individual_customer(self.pipeline, row, customer_id="EDGE-1", threshold=0.60)
        self.assertGreaterEqual(result["predicted_probability"], 0.0)
        self.assertLessEqual(result["predicted_probability"], 1.0)


class TestWithRealModel(unittest.TestCase):
    """Integration-style tests that use the actual revision_1 artifact (skipped if absent)."""

    MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
    THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"

    def setUp(self):
        if not self.MODEL_PATH.exists() or not self.THRESHOLD_PATH.exists():
            self.skipTest("revision_1 model artifacts not present — skipping real-model tests")

    def test_load_returns_pipeline_and_float(self):
        from sklearn.pipeline import Pipeline
        from src.models.explainability import load_authoritative_model_and_threshold
        pipeline, threshold = load_authoritative_model_and_threshold(self.MODEL_PATH, self.THRESHOLD_PATH)
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(threshold, float)
        self.assertEqual(threshold, 0.60)

    def test_pipeline_has_preprocessor_and_classifier(self):
        from src.models.explainability import load_authoritative_model_and_threshold
        pipeline, _ = load_authoritative_model_and_threshold(self.MODEL_PATH, self.THRESHOLD_PATH)
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

    def test_shap_output_shape_50_features(self):
        from src.models.explainability import load_authoritative_model_and_threshold, compute_shap_values_for_churn
        from src.data.cleaning import clean_telco_data
        from src.features.engineering import add_engineered_features
        from src.preprocessing.pipeline import separate_features_target_ids, split_train_test

        import pandas as pd
        raw_csv = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if not raw_csv.exists():
            self.skipTest("Raw CSV not present")

        pipeline, threshold = load_authoritative_model_and_threshold(self.MODEL_PATH, self.THRESHOLD_PATH)
        raw_df = pd.read_csv(raw_csv)
        cleaned, _ = clean_telco_data(raw_df)
        eng = add_engineered_features(cleaned)
        X, y, ids = separate_features_target_ids(eng)
        split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        X_train = split["X_train"]

        result = compute_shap_values_for_churn(pipeline, X_train, sample_size=50, random_state=42)
        sv = result["shap_values"]
        self.assertEqual(sv.shape[0], 50)
        self.assertEqual(sv.shape[1], 50)  # 50 transformed features


if __name__ == "__main__":
    unittest.main()
