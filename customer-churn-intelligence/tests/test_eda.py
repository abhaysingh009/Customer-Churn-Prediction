"""Unit tests for src.visualization.eda using synthetic DataFrames."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.visualization.eda import (
    compute_categorical_churn_rates,
    compute_churn_summary,
    compute_dataset_overview,
    compute_numerical_correlation,
    compute_numerical_summary,
    compute_tenure_group_analysis,
    prepare_eda_dataframe,
    run_full_eda,
)


class TestEDA(unittest.TestCase):
    """Deterministic unit tests for reusable EDA functions."""

    def setUp(self) -> None:
        self.raw_df = pd.DataFrame(
            {
                "customerID": ["C1", "C2", "C3", "C4", "C5", "C6"],
                "gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
                "SeniorCitizen": [0, 1, 0, 0, 1, 0],
                "tenure": [0, 6, 12, 18, 36, 60],
                "Contract": [
                    "Month-to-month",
                    "Month-to-month",
                    "One year",
                    "One year",
                    "Two year",
                    "Two year",
                ],
                "MonthlyCharges": [20.0, 50.0, 40.0, 60.0, 80.0, 100.0],
                "TotalCharges": [" ", "300.0", "480.0", "1080.0", "2880.0", "6000.0"],
                "Churn": ["No", "Yes", "Yes", "No", "No", "Yes"],
            }
        )

    def test_total_charges_whitespace_conversion_does_not_mutate_input(self) -> None:
        original_copy = self.raw_df.copy(deep=True)
        eda_df, notes = prepare_eda_dataframe(self.raw_df)

        # Input DataFrame must remain untouched
        pd.testing.assert_frame_equal(self.raw_df, original_copy)
        self.assertTrue(notes["total_charges_converted_from_string"])
        self.assertEqual(notes["total_charges_whitespace_or_empty_to_nan"], 1)
        self.assertEqual(notes["total_charges_total_missing"], 1)
        self.assertTrue(pd.api.types.is_numeric_dtype(eda_df["TotalCharges"]))
        self.assertTrue(pd.isna(eda_df.loc[0, "TotalCharges"]))

    def test_churn_and_retention_rates(self) -> None:
        eda_df, _ = prepare_eda_dataframe(self.raw_df)
        overview = compute_dataset_overview(eda_df)
        churn = compute_churn_summary(eda_df)

        self.assertEqual(overview["total_customers"], 6)
        self.assertEqual(overview["churned_customers"], 3)
        self.assertEqual(overview["retained_customers"], 3)
        self.assertEqual(overview["churn_rate_pct"], 50.0)
        self.assertEqual(overview["retention_rate_pct"], 50.0)
        self.assertEqual(churn["imbalance_ratio_no_to_yes"], 1.0)

    def test_group_churn_rates_and_unexpected_categories(self) -> None:
        df = self.raw_df.copy()
        df.loc[0, "Contract"] = "UnexpectedPlan"
        eda_df, _ = prepare_eda_dataframe(df)
        contract_df = compute_categorical_churn_rates(eda_df, "Contract")

        self.assertIn("UnexpectedPlan", set(contract_df["category"]))
        two_year = contract_df.loc[contract_df["category"] == "Two year"].iloc[0]
        self.assertEqual(two_year["customer_count"], 2)
        self.assertEqual(two_year["churn_count"], 1)
        self.assertEqual(two_year["churn_rate_pct"], 50.0)

    def test_numerical_summary(self) -> None:
        eda_df, _ = prepare_eda_dataframe(self.raw_df)
        num = compute_numerical_summary(eda_df)

        self.assertIn("MonthlyCharges", num)
        mc_overall = num["MonthlyCharges"]["overall"]
        self.assertEqual(mc_overall["count"], 6)
        self.assertEqual(mc_overall["min"], 20.0)
        self.assertEqual(mc_overall["max"], 100.0)
        self.assertEqual(num["TotalCharges"]["overall"]["missing"], 1)

    def test_tenure_grouping_boundaries(self) -> None:
        eda_df, _ = prepare_eda_dataframe(self.raw_df)
        tenure_df = compute_tenure_group_analysis(eda_df)
        counts = dict(zip(tenure_df["tenure_group"], tenure_df["customer_count"]))

        # tenure 0, 6, 12 -> 0-12 months (3); 18 -> 13-24 (1); 36 -> 25-48 (1); 60 -> 49-72+ (1)
        self.assertEqual(counts["0-12 months"], 3)
        self.assertEqual(counts["13-24 months"], 1)
        self.assertEqual(counts["25-48 months"], 1)
        self.assertEqual(counts["49-72+ months"], 1)

    def test_correlation_excludes_customer_id_and_senior_citizen(self) -> None:
        eda_df, _ = prepare_eda_dataframe(self.raw_df)
        corr = compute_numerical_correlation(eda_df)

        self.assertNotIn("customerID", corr.columns)
        self.assertNotIn("SeniorCitizen", corr.columns)
        self.assertEqual(set(corr.columns), {"tenure", "MonthlyCharges", "TotalCharges"})

    def test_empty_dataset_and_missing_target_handling(self) -> None:
        empty_df = pd.DataFrame(columns=["customerID", "tenure", "MonthlyCharges", "Churn"])
        empty_eda = run_full_eda(empty_df)
        self.assertEqual(empty_eda["dataset_overview"]["total_customers"], 0)
        self.assertIsNone(empty_eda["dataset_overview"]["churn_rate_pct"])

        no_target_df = self.raw_df.drop(columns=["Churn"])
        no_target_overview = compute_dataset_overview(no_target_df)
        self.assertFalse(no_target_overview["target_present"])
        self.assertIsNone(no_target_overview["churn_rate_pct"])

        empty_cat = compute_categorical_churn_rates(no_target_df, "Contract")
        self.assertTrue(empty_cat.empty)


if __name__ == "__main__":
    unittest.main()
