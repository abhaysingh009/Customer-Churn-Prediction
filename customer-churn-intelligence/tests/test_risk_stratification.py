"""Unit tests for Phase 7 Customer Risk Stratification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.models.risk_stratification import (
    RiskThresholds,
    analyze_risk_distribution,
    assign_risk_levels,
    build_customer_risk_table,
    classify_risk_level,
    score_customer_risk,
)
from src.preprocessing.pipeline import get_feature_lists, separate_features_target_ids

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_telco_df(n: int = 50, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "customerID": [f"SYN-{i:04d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.choice([0, 1], n).astype(int),
            "Partner": rng.choice(["Yes", "No"], n),
            "Dependents": rng.choice(["Yes", "No"], n),
            "tenure": rng.integers(1, 73, n).astype(float),
            "PhoneService": rng.choice(["Yes", "No"], n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                n,
            ),
            "MonthlyCharges": rng.uniform(20.0, 115.0, n).round(2),
            "TotalCharges": rng.uniform(40.0, 7500.0, n).round(2),
            "Churn": rng.choice(["Yes", "No"], n),
        }
    )


def _fit_synthetic_pipeline(df: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    cleaned, _ = clean_telco_data(df)
    eng = add_engineered_features(cleaned)
    X, y, _ = separate_features_target_ids(eng)
    feats = get_feature_lists(X)

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                feats["numerical"],
            ),
            (
                "bin",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                feats["binary"],
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                feats["categorical"],
            ),
        ]
    )
    clf = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42)
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X, y)
    return pipe, cleaned


class TestRiskBoundariesAndClassification(unittest.TestCase):
    """Test exact boundary values, invalid inputs, and vectorized classification."""

    def test_exact_boundary_values(self):
        self.assertEqual(classify_risk_level(0.00), "Low Risk")
        self.assertEqual(classify_risk_level(0.2999), "Low Risk")
        self.assertEqual(classify_risk_level(0.30), "Medium Risk")
        self.assertEqual(classify_risk_level(0.5999), "Medium Risk")
        self.assertEqual(classify_risk_level(0.60), "High Risk")
        self.assertEqual(classify_risk_level(1.00), "High Risk")

    def test_custom_configurable_thresholds(self):
        custom = RiskThresholds(low_max=0.25, high_min=0.70)
        self.assertEqual(classify_risk_level(0.24, custom), "Low Risk")
        self.assertEqual(classify_risk_level(0.25, custom), "Medium Risk")
        self.assertEqual(classify_risk_level(0.69, custom), "Medium Risk")
        self.assertEqual(classify_risk_level(0.70, custom), "High Risk")

    def test_invalid_thresholds_raise(self):
        with self.assertRaises(ValueError):
            RiskThresholds(low_max=0.60, high_min=0.30)
        with self.assertRaises(ValueError):
            RiskThresholds(low_max=0.0, high_min=0.60)
        with self.assertRaises(ValueError):
            RiskThresholds(low_max=0.30, high_min=1.20)

    def test_invalid_probabilities_raise(self):
        for bad in [-0.01, 1.01, float("nan"), float("inf"), "0.5", True]:
            with self.assertRaises(ValueError):
                classify_risk_level(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            assign_risk_levels([0.1, np.nan, 0.8])
        with self.assertRaises(ValueError):
            assign_risk_levels([0.1, 1.5])


class TestRiskScoringAndAnalytics(unittest.TestCase):
    """Test scoring, immutability, aggregations, table formatting, and CSV export."""

    @classmethod
    def setUpClass(cls):
        cls.raw_df = _make_synthetic_telco_df(n=50, seed=42)
        cls.pipeline, cls.cleaned_df = _fit_synthetic_pipeline(cls.raw_df)

    def test_empty_dataframe_raises(self):
        with self.assertRaises(ValueError):
            score_customer_risk(self.pipeline, self.cleaned_df.iloc[0:0])

    def test_missing_required_columns_raises(self):
        bad_df = self.cleaned_df.drop(columns=["Contract"])
        with self.assertRaises(ValueError):
            score_customer_risk(self.pipeline, bad_df)

    def test_id_preservation_immutability_and_reproducibility(self):
        original_copy = self.cleaned_df.copy(deep=True)
        scored_1 = score_customer_risk(self.pipeline, self.cleaned_df)
        scored_2 = score_customer_risk(self.pipeline, self.cleaned_df)

        pd.testing.assert_frame_equal(self.cleaned_df, original_copy)
        pd.testing.assert_frame_equal(scored_1, scored_2)
        self.assertEqual(set(scored_1["customerID"]), set(self.cleaned_df["customerID"]))
        self.assertTrue(((scored_1["churn_probability"] >= 0.0) & (scored_1["churn_probability"] <= 1.0)).all())
        self.assertTrue(scored_1["churn_probability"].is_monotonic_decreasing)

    def test_churn_yes_class_probability_extraction(self):
        # Flip classifier classes_ check: verify probabilities match predict_proba[:, classes.index(1)]
        scored = score_customer_risk(self.pipeline, self.cleaned_df)
        eng = add_engineered_features(self.cleaned_df)
        X, _, ids = separate_features_target_ids(eng)
        pos_idx = list(self.pipeline.named_steps["classifier"].classes_).index(1)
        expected_probs = pd.Series(
            np.round(self.pipeline.predict_proba(X)[:, pos_idx], 6),
            index=ids.astype(str).values,
        )
        for _, row in scored.iterrows():
            self.assertAlmostEqual(row["churn_probability"], expected_probs[row["customerID"]], places=6)

    def test_risk_distribution_counts_percentages_and_averages(self):
        scored = score_customer_risk(self.pipeline, self.cleaned_df)
        analysis = analyze_risk_distribution(scored)
        seg_df = analysis["segment_summary_df"]

        self.assertEqual(analysis["total_customers"], len(self.cleaned_df))
        self.assertEqual(int(seg_df["customer_count"].sum()), len(self.cleaned_df))
        self.assertAlmostEqual(float(seg_df["customer_pct"].sum()), 100.0, delta=0.1)
        self.assertAlmostEqual(
            analysis["overall_avg_churn_probability"],
            round(float(scored["churn_probability"].mean()), 4),
            places=4,
        )
        self.assertTrue(analysis["has_actual_churn"])

    def test_customer_table_and_csv_export_integrity(self):
        scored = score_customer_risk(self.pipeline, self.cleaned_df)
        high_only = build_customer_risk_table(scored, risk_filter=["High Risk"])
        if not high_only.empty:
            self.assertTrue((high_only["Risk Level"] == "High Risk").all())
        # Ensure no one-hot columns leaked
        for col in high_only.columns:
            self.assertFalse(col.startswith("cat__") or col.startswith("num__"))

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "scored.csv"
            scored.to_csv(out_csv, index=False)
            reloaded = pd.read_csv(out_csv)
            self.assertEqual(len(reloaded), len(scored))
            self.assertListEqual(list(reloaded.columns), list(scored.columns))


if __name__ == "__main__":
    unittest.main()
