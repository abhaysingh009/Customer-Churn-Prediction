"""Unit tests for src.data.audit using synthetic DataFrames."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from src.data.audit import (
    audit_target_variable,
    get_basic_info,
    get_categorical_summary,
    get_data_quality_metrics,
    get_numerical_summary,
    run_full_audit,
)


class TestDataAudit(unittest.TestCase):
    """Test suite for reusable dataset audit functions."""

    def setUp(self) -> None:
        self.sample_df = pd.DataFrame(
            {
                "customerID": ["C001", "C002", "C003", "C004"],
                "tenure": [1, 12, 24, 36],
                "MonthlyCharges": [20.0, 40.0, 60.0, 80.0],
                "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year"],
                "Churn": ["Yes", "No", "Yes", "No"],
            }
        )

    def test_basic_dimensions(self) -> None:
        info = get_basic_info(self.sample_df)
        self.assertEqual(info["num_rows"], 4)
        self.assertEqual(info["num_columns"], 5)
        self.assertEqual(
            info["columns"],
            ["customerID", "tenure", "MonthlyCharges", "Contract", "Churn"],
        )
        self.assertGreater(info["memory_bytes"], 0)

    def test_missing_values_and_whitespace_detection(self) -> None:
        df = pd.DataFrame(
            {
                "customerID": ["C001", "C002", "C003", "C004"],
                "MonthlyCharges": [20.0, np.nan, 60.0, 80.0],
                "TotalCharges": ["20.0", " ", "", "80.0"],
                "Churn": ["Yes", "No", "Yes", "No"],
            }
        )
        quality = get_data_quality_metrics(df)
        self.assertEqual(quality["missing_counts"]["MonthlyCharges"], 1)
        self.assertEqual(quality["missing_percentages"]["MonthlyCharges"], 25.0)
        self.assertEqual(quality["whitespace_only_counts"]["TotalCharges"], 1)
        self.assertEqual(quality["empty_string_counts"]["TotalCharges"], 1)
        self.assertIn("TotalCharges", quality["suspicious_values"])

    def test_duplicate_rows_and_duplicate_ids(self) -> None:
        df = pd.DataFrame(
            {
                "customerID": ["C001", "C001", "C002"],
                "tenure": [5, 5, 10],
                "Churn": ["Yes", "Yes", "No"],
            }
        )
        quality = get_data_quality_metrics(df, id_col="customerID")
        self.assertEqual(quality["duplicate_rows"], 1)
        self.assertEqual(quality["duplicate_ids"], 1)

    def test_numerical_statistics(self) -> None:
        summary = get_numerical_summary(self.sample_df)
        self.assertIn("tenure", summary)
        self.assertIn("MonthlyCharges", summary)
        mc = summary["MonthlyCharges"]
        self.assertEqual(mc["count"], 4)
        self.assertEqual(mc["mean"], 50.0)
        self.assertEqual(mc["min"], 20.0)
        self.assertEqual(mc["median"], 50.0)
        self.assertEqual(mc["max"], 80.0)
        self.assertEqual(mc["q25"], 35.0)
        self.assertEqual(mc["q75"], 65.0)

    def test_categorical_frequencies(self) -> None:
        summary = get_categorical_summary(self.sample_df)
        self.assertIn("Contract", summary)
        contract = summary["Contract"]
        self.assertEqual(contract["unique_categories"], 3)
        self.assertEqual(contract["frequencies"]["Month-to-month"], 2)
        self.assertEqual(contract["percentages"]["Month-to-month"], 50.0)

    def test_target_class_counts(self) -> None:
        target = audit_target_variable(self.sample_df, target_col="Churn")
        self.assertTrue(target["exists"])
        self.assertTrue(target["both_classes_present"])
        self.assertTrue(target["has_only_valid_values"])
        self.assertEqual(target["class_counts"], {"Yes": 2, "No": 2})
        self.assertEqual(target["class_percentages"], {"Yes": 50.0, "No": 50.0})
        self.assertFalse(target["is_imbalanced"])

    def test_invalid_or_missing_target_column(self) -> None:
        df_missing_target = self.sample_df.drop(columns=["Churn"])
        missing_result = audit_target_variable(df_missing_target, target_col="Churn")
        self.assertFalse(missing_result["exists"])
        self.assertFalse(missing_result["both_classes_present"])
        self.assertFalse(missing_result["has_only_valid_values"])

        df_invalid_target = self.sample_df.copy()
        df_invalid_target["Churn"] = ["Yes", "No", "Maybe", "No"]
        invalid_result = audit_target_variable(df_invalid_target, target_col="Churn")
        self.assertTrue(invalid_result["exists"])
        self.assertFalse(invalid_result["has_only_valid_values"])
        self.assertEqual(invalid_result["unexpected_values"], ["Maybe"])

    def test_empty_dataframe_handling(self) -> None:
        empty_df = pd.DataFrame(columns=["customerID", "tenure", "Churn"])
        audit = run_full_audit(empty_df)
        self.assertEqual(audit["basic_info"]["num_rows"], 0)
        self.assertEqual(audit["basic_info"]["num_columns"], 3)
        self.assertEqual(audit["data_quality"]["duplicate_rows"], 0)
        self.assertEqual(audit["data_quality"]["duplicate_ids"], 0)
        self.assertTrue(audit["target_audit"]["exists"])
        self.assertFalse(audit["target_audit"]["both_classes_present"])

    def test_full_audit_is_json_serializable(self) -> None:
        audit = run_full_audit(self.sample_df)
        serialized = json.dumps(audit)
        self.assertIsInstance(serialized, str)


if __name__ == "__main__":
    unittest.main()
