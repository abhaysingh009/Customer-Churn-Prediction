"""Unit tests for Phase 8 & 8.1 Retention Intelligence."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.models.retention import generate_retention_recommendations, summarize_retention_intelligence


def _make_row(**overrides) -> pd.DataFrame:
    base = {
        "customerID": "C-BASE",
        "churn_probability": 0.75,
        "risk_level": "High Risk",
        "Contract": "One year",
        "tenure": 24.0,
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 50.0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


class TestRetentionIntelligence(unittest.TestCase):
    """Test Phase 8.1 retention recommendation engine, edge cases, and summaries."""

    def test_empty_and_missing_columns_raise(self):
        empty = _make_row().iloc[0:0]
        with self.assertRaises(ValueError):
            generate_retention_recommendations(empty)
        with self.assertRaises(ValueError):
            generate_retention_recommendations(pd.DataFrame({"customerID": ["C-1"]}))

    def test_duplicate_customer_id_raises(self):
        df = pd.concat([_make_row(customerID="DUP-1"), _make_row(customerID="DUP-1")], ignore_index=True)
        with self.assertRaises(ValueError):
            generate_retention_recommendations(df)

    def test_negative_monthly_charges_raises(self):
        with self.assertRaises(ValueError):
            generate_retention_recommendations(_make_row(MonthlyCharges=-10.0))

    def test_missing_and_nan_monthly_charges_handled_safely(self):
        df_nan = _make_row(MonthlyCharges=np.nan)
        rec_nan = generate_retention_recommendations(df_nan)
        self.assertEqual(rec_nan.loc[0, "monthly_revenue_at_risk"], 0.0)

        df_missing_col = _make_row().drop(columns=["MonthlyCharges"])
        rec_no_col = generate_retention_recommendations(df_missing_col)
        self.assertEqual(rec_no_col.loc[0, "monthly_revenue_at_risk"], 0.0)

    def test_fiber_with_both_addons_yes_gets_no_addon_recommendation(self):
        df = _make_row(
            InternetService="Fiber optic",
            OnlineSecurity="Yes",
            TechSupport="Yes",
            Contract="One year",
            tenure=24.0,
        )
        rec = generate_retention_recommendations(df)
        acts = rec.loc[0, "recommended_actions"]
        self.assertNotIn("Online Security", acts)
        self.assertNotIn("Tech Support", acts)
        self.assertEqual(rec.loc[0, "primary_action"], "Proactive Account Satisfaction Check-In")

    def test_single_and_both_missing_addons(self):
        only_sec_missing = generate_retention_recommendations(
            _make_row(OnlineSecurity="No", TechSupport="Yes")
        )
        self.assertEqual(only_sec_missing.loc[0, "primary_action"], "Add Online Security Protection")

        only_tech_missing = generate_retention_recommendations(
            _make_row(OnlineSecurity="Yes", TechSupport="No")
        )
        self.assertEqual(only_tech_missing.loc[0, "primary_action"], "Add Tech Support Add-On")

        both_missing = generate_retention_recommendations(
            _make_row(OnlineSecurity="No", TechSupport="No")
        )
        self.assertEqual(both_missing.loc[0, "primary_action"], "Bundle Online Security & Tech Support Add-On")

    def test_no_silent_truncation_by_default_and_explicit_priority_when_capped(self):
        all_five = _make_row(
            risk_level="High Risk",
            Contract="Month-to-month",
            MonthlyCharges=95.0,
            tenure=3.0,
            OnlineSecurity="No",
            TechSupport="No",
            PaymentMethod="Electronic check",
        )
        uncapped = generate_retention_recommendations(all_five, max_actions=None)
        self.assertEqual(uncapped.loc[0, "eligible_action_count"], 5)
        self.assertEqual(uncapped.loc[0, "action_count"], 5)
        self.assertIn("Personalized Plan & Bill-Shock Review", uncapped.loc[0, "recommended_actions"])
        self.assertIn("Incentivize Autopay / Bank Transfer Switch", uncapped.loc[0, "recommended_actions"])

        capped = generate_retention_recommendations(all_five, max_actions=3)
        self.assertEqual(capped.loc[0, "eligible_action_count"], 5)
        self.assertEqual(capped.loc[0, "action_count"], 3)
        self.assertIn("Personalized Plan & Bill-Shock Review", capped.loc[0, "recommended_actions"])

        summary = summarize_retention_intelligence(capped)
        act_df = summary["action_summary_df"].set_index("recommended_action")
        self.assertEqual(int(act_df.loc["Incentivize Autopay / Bank Transfer Switch", "eligible_customers"]), 1)
        self.assertEqual(int(act_df.loc["Incentivize Autopay / Bank Transfer Switch", "suppressed_customers"]), 1)

    def test_exact_boundaries_tenure_12_and_monthly_charges_70(self):
        at_12_and_70 = generate_retention_recommendations(
            _make_row(tenure=12.0, MonthlyCharges=70.0)
        )
        self.assertIn("Early-Tenure Onboarding & 90-Day Check-In", at_12_and_70.loc[0, "recommended_actions"])
        self.assertIn("Personalized Plan & Bill-Shock Review", at_12_and_70.loc[0, "recommended_actions"])

        above_12_below_70 = generate_retention_recommendations(
            _make_row(tenure=13.0, MonthlyCharges=69.99)
        )
        self.assertNotIn("Early-Tenure Onboarding & 90-Day Check-In", above_12_below_70.loc[0, "recommended_actions"])
        self.assertNotIn("Personalized Plan & Bill-Shock Review", above_12_below_70.loc[0, "recommended_actions"])

    def test_low_risk_guard_and_immutability(self):
        low = _make_row(
            risk_level="Low Risk",
            churn_probability=0.10,
            Contract="Month-to-month",
            tenure=2.0,
            MonthlyCharges=99.0,
            OnlineSecurity="No",
            PaymentMethod="Electronic check",
        )
        orig = low.copy(deep=True)
        rec = generate_retention_recommendations(low)
        pd.testing.assert_frame_equal(low, orig)
        self.assertEqual(rec.loc[0, "priority_tier"], "Priority 3 - Standard Loyalty")
        self.assertEqual(rec.loc[0, "primary_action"], "Standard Loyalty Recognition (No Discount Needed)")
        self.assertEqual(rec.loc[0, "monthly_revenue_at_risk"], 0.0)


if __name__ == "__main__":
    unittest.main()
