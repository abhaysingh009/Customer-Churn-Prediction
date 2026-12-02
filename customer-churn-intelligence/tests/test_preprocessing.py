"""Deterministic unit tests for Phase 3 cleaning, feature engineering, and preprocessing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    get_feature_lists,
    separate_features_target_ids,
    split_train_test,
)


def _make_synthetic_df(n: int = 20) -> pd.DataFrame:
    """Create a deterministic synthetic Telco-like DataFrame for unit tests."""
    rows = []
    for i in range(n):
        tenure = 0 if i == 0 else (i * 3)
        tc = " " if i == 0 else str(float(tenure * 50))
        rows.append(
            {
                "customerID": f"CUST-{i:03d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 4 == 0 else 0,
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No" if i % 3 == 0 else "Yes",
                "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 3 == 1 else "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes" if i % 5 == 0 else "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 2 == 0 else "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 50.0 + (i * 2.5),
                "TotalCharges": tc,
                "Churn": "Yes" if i % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


class TestPhase3Preprocessing(unittest.TestCase):
    """Test suite for cleaning, feature engineering, splitting, and preprocessing."""

    def setUp(self) -> None:
        self.raw_df = _make_synthetic_df(20)

    def test_cleaning_total_charges_and_raw_immutability(self) -> None:
        raw_copy = self.raw_df.copy(deep=True)
        cleaned_df, summary = clean_telco_data(self.raw_df)

        pd.testing.assert_frame_equal(self.raw_df, raw_copy)
        self.assertEqual(summary["rows_before"], 20)
        self.assertEqual(summary["rows_after"], 20)
        self.assertEqual(summary["rows_dropped"], 0)
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"]))
        self.assertTrue(pd.isna(cleaned_df.loc[0, "TotalCharges"]))
        self.assertEqual(summary["invalid_values_detected"]["TotalCharges_blank_strings"], 1)

    def test_target_mapping_invalid_rejection_and_id_exclusion(self) -> None:
        cleaned_df, _ = clean_telco_data(self.raw_df)
        X, y, ids = separate_features_target_ids(cleaned_df)

        self.assertNotIn("customerID", X.columns)
        self.assertNotIn("Churn", X.columns)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(ids))
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertEqual(y.iloc[0], 1)  # i=0 -> Churn='Yes' -> 1
        self.assertEqual(ids.iloc[0], "CUST-000")

        bad_df = self.raw_df.copy()
        bad_df.loc[0, "Churn"] = "Unknown"
        with self.assertRaises(ValueError):
            clean_telco_data(bad_df)
        with self.assertRaises(ValueError):
            separate_features_target_ids(bad_df)

    def test_feature_engineering_and_zero_tenure_edge_case(self) -> None:
        cleaned_df, _ = clean_telco_data(self.raw_df)
        featured_df = add_engineered_features(cleaned_df)

        self.assertIn("service_count", featured_df.columns)
        self.assertIn("tenure_group", featured_df.columns)
        # Row 0 has tenure == 0 -> must map cleanly to '0-12m' without NaN or errors
        self.assertEqual(featured_df.loc[0, "tenure_group"], "0-12m")
        self.assertGreaterEqual(featured_df.loc[0, "service_count"], 1)

    def test_reproducible_stratified_split(self) -> None:
        cleaned_df, _ = clean_telco_data(self.raw_df)
        featured_df = add_engineered_features(cleaned_df)
        X, y, ids = separate_features_target_ids(featured_df)

        split1 = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        split2 = split_train_test(X, y, ids, test_size=0.2, random_state=42)

        pd.testing.assert_frame_equal(split1["X_train"], split2["X_train"])
        pd.testing.assert_series_equal(split1["ids_test"], split2["ids_test"])
        self.assertEqual(len(split1["X_train"]), 16)
        self.assertEqual(len(split1["X_test"]), 4)
        self.assertEqual(set(split1["y_train"].unique()), {0, 1})
        self.assertEqual(set(split1["y_test"].unique()), {0, 1})

    def test_pipeline_imputation_encoding_unknown_and_no_leakage(self) -> None:
        cleaned_df, _ = clean_telco_data(self.raw_df)
        featured_df = add_engineered_features(cleaned_df)
        X, y, ids = separate_features_target_ids(featured_df)
        fl = get_feature_lists(X)

        split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        X_train = split["X_train"].copy()
        X_test = split["X_test"].copy()

        # Inject extreme value in X_test to verify X_train imputer median is unaffected (no leakage)
        X_train_median_tc = float(X_train["TotalCharges"].median())
        X_test.iloc[0, X_test.columns.get_loc("TotalCharges")] = 999999.0
        # Inject missing categorical & unseen category in X_test
        X_test.iloc[1, X_test.columns.get_loc("Contract")] = "BrandNewPlan"
        X_test.iloc[2, X_test.columns.get_loc("PaymentMethod")] = np.nan

        pipe = build_preprocessing_pipeline(
            numerical_features=fl["numerical"],
            categorical_features=fl["categorical"],
            binary_features=fl["binary"],
            scale_numeric=True,
        )
        X_train_t = pipe.fit_transform(X_train)
        X_test_t = pipe.transform(X_test)

        self.assertEqual(int(np.isnan(X_train_t).sum()), 0)
        self.assertEqual(int(np.isnan(X_test_t).sum()), 0)

        # Verify fitted imputer learned median strictly from X_train
        fitted_num_imputer = pipe.named_transformers_["num"].named_steps["imputer"]
        tc_idx = fl["numerical"].index("TotalCharges")
        self.assertAlmostEqual(float(fitted_num_imputer.statistics_[tc_idx]), X_train_median_tc)


if __name__ == "__main__":
    unittest.main()
