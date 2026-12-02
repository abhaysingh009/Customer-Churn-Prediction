"""Unit, validation, caching, and 5-profile parity tests for Phase 4 Prediction API."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.model_loader import _load_once
from src.models.risk_stratification import (
    DEFAULT_LOW_RISK_MAX,
    load_risk_model_and_thresholds,
    score_customer_risk,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"

REPRESENTATIVE_PROFILES: list[tuple[str, dict]] = [
    (
        "zero_tenure_month_to_month_fiber",
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 0.0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0,
            "TotalCharges": 0.0,
        },
    ),
    (
        "long_tenure_two_year_dsl",
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 68.0,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 55.0,
            "TotalCharges": 3740.0,
        },
    ),
    (
        "mid_tenure_month_to_month_dsl",
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 15.0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 49.5,
            "TotalCharges": 742.5,
        },
    ),
    (
        "one_year_fiber_with_security_support",
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 30.0,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 95.0,
            "TotalCharges": 2850.0,
        },
    ),
    (
        "high_monthly_charges_senior_fiber",
        {
            "gender": "Female",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 4.0,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "Yes",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 112.0,
            "TotalCharges": 448.0,
        },
    ),
]


class TestPhase4PredictionAPI(unittest.TestCase):
    """Verify /api/predict/single schema, validation, caching, errors, and parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_valid_prediction_response_schema_and_bounds(self) -> None:
        _, payload = REPRESENTATIVE_PROFILES[0]
        resp = self.client.post("/api/predict/single", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        expected_keys = {
            "churn_probability",
            "churn_probability_pct",
            "predicted_churn",
            "decision",
            "risk_tier",
            "threshold_used",
            "interpretation",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertGreaterEqual(data["churn_probability"], 0.0)
        self.assertLessEqual(data["churn_probability"], 1.0)
        self.assertAlmostEqual(data["threshold_used"], 0.60, places=2)
        self.assertIn(data["decision"], {"Churn", "No Churn"})
        self.assertIn(data["risk_tier"], {"Low Risk", "Medium Risk", "High Risk"})
        self.assertIn("uncalibrated", data["interpretation"].lower())

    def test_validation_missing_fields_invalid_category_and_numeric_bounds(self) -> None:
        _, base = REPRESENTATIVE_PROFILES[0]

        missing = dict(base)
        missing.pop("Contract")
        self.assertEqual(self.client.post("/api/predict/single", json=missing).status_code, 422)

        bad_cat = dict(base, Contract="Three year")
        self.assertEqual(self.client.post("/api/predict/single", json=bad_cat).status_code, 422)

        neg_tenure = dict(base, tenure=-1)
        self.assertEqual(self.client.post("/api/predict/single", json=neg_tenure).status_code, 422)

        high_charges = dict(base, MonthlyCharges=300.0)
        self.assertEqual(self.client.post("/api/predict/single", json=high_charges).status_code, 422)

        bad_senior = dict(base, SeniorCitizen=2)
        self.assertEqual(self.client.post("/api/predict/single", json=bad_senior).status_code, 422)

    def test_missing_model_artifact_returns_503_without_path_leak(self) -> None:
        _load_once.cache_clear()
        try:
            with patch(
                "backend.model_loader.AUTHORITATIVE_MODEL_PATH",
                Path("missing_secret_dir/nonexistent.joblib"),
            ):
                _, payload = REPRESENTATIVE_PROFILES[0]
                resp = self.client.post("/api/predict/single", json=payload)
                self.assertEqual(resp.status_code, 503)
                self.assertNotIn("missing_secret_dir", resp.json()["detail"])
        finally:
            _load_once.cache_clear()

    def test_model_loads_only_once_across_requests(self) -> None:
        _load_once.cache_clear()
        pipeline, thresholds = load_risk_model_and_thresholds(
            MODEL_PATH, THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
        )
        with patch(
            "backend.model_loader.load_risk_model_and_thresholds",
            return_value=(pipeline, thresholds),
        ) as mock_loader:
            _, p1 = REPRESENTATIVE_PROFILES[0]
            _, p2 = REPRESENTATIVE_PROFILES[1]
            r1 = self.client.post("/api/predict/single", json=p1)
            r2 = self.client.post("/api/predict/single", json=p2)
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(mock_loader.call_count, 1)
        _load_once.cache_clear()

    def test_parity_with_existing_streamlit_scoring_on_5_profiles(self) -> None:
        pipeline, thresholds = load_risk_model_and_thresholds(
            MODEL_PATH, THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
        )
        for name, payload in REPRESENTATIVE_PROFILES:
            with self.subTest(profile=name):
                api_resp = self.client.post("/api/predict/single", json=payload)
                self.assertEqual(api_resp.status_code, 200)
                api_data = api_resp.json()

                row = dict(payload)
                row["customerID"] = "CUSTOM-INPUT"
                scored = score_customer_risk(pipeline, pd.DataFrame([row]), thresholds=thresholds)
                expected_prob = float(scored.loc[0, "churn_probability"])
                expected_risk = str(scored.loc[0, "risk_level"])
                expected_decision = "Churn" if expected_prob >= thresholds.high_min else "No Churn"

                self.assertAlmostEqual(api_data["churn_probability"], expected_prob, places=6)
                self.assertEqual(api_data["risk_tier"], expected_risk)
                self.assertEqual(api_data["decision"], expected_decision)
                self.assertEqual(api_data["predicted_churn"], expected_prob >= thresholds.high_min)


if __name__ == "__main__":
    unittest.main()
