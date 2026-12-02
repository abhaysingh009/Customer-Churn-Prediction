"""Unit, validation, caching, error-handling, and 3-profile parity tests for Phase 5."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.model_loader import _load_once
from src.features.engineering import add_engineered_features
from src.models.explainability import explain_individual_customer
from src.models.risk_stratification import DEFAULT_LOW_RISK_MAX, load_risk_model_and_thresholds
from tests.test_phase4_prediction_api import REPRESENTATIVE_PROFILES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"


class TestPhase5ExplainabilityAPI(unittest.TestCase):
    """Verify POST /api/predict/explain schema, sorting, direction, errors, caching, and parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_valid_explanation_schema_sorting_and_direction(self) -> None:
        _, payload = REPRESENTATIVE_PROFILES[0]
        resp = self.client.post("/api/predict/explain", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        expected_keys = {
            "churn_probability",
            "churn_probability_pct",
            "predicted_churn",
            "decision",
            "risk_tier",
            "threshold_used",
            "base_value",
            "output_scale",
            "feature_value_type",
            "features",
            "explanation_summary",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertEqual(data["output_scale"], "probability")
        self.assertEqual(data["feature_value_type"], "transformed_model_input")
        self.assertEqual(len(data["features"]), 10)
        self.assertIn("not represent causal proof", data["explanation_summary"].lower())

        # Verify sorted descending by abs_shap and direction matches sign
        abs_vals = [f["abs_shap"] for f in data["features"]]
        self.assertTrue(all(abs_vals[i] >= abs_vals[i + 1] for i in range(len(abs_vals) - 1)))
        for f in data["features"]:
            if f["shap_value"] > 0:
                self.assertEqual(f["impact"], "increases_churn")
            elif f["shap_value"] < 0:
                self.assertEqual(f["impact"], "decreases_churn")
            else:
                self.assertEqual(f["impact"], "neutral")

        # Verify clean JSON round-trip (no NaN/Inf)
        json.dumps(data, allow_nan=False)

    def test_prediction_matches_phase4_for_multiple_profiles(self) -> None:
        for name, payload in REPRESENTATIVE_PROFILES[:3]:
            with self.subTest(profile=name):
                p4 = self.client.post("/api/predict/single", json=payload)
                p5 = self.client.post("/api/predict/explain", json=payload)
                self.assertEqual(p4.status_code, 200)
                self.assertEqual(p5.status_code, 200)
                d4, d5 = p4.json(), p5.json()
                self.assertEqual(d4["churn_probability"], d5["churn_probability"])
                self.assertEqual(d4["predicted_churn"], d5["predicted_churn"])
                self.assertEqual(d4["decision"], d5["decision"])
                self.assertEqual(d4["risk_tier"], d5["risk_tier"])
                self.assertEqual(d4["threshold_used"], d5["threshold_used"])

    def test_3_profile_shap_parity_with_existing_explainability_module(self) -> None:
        pipeline, thresholds = load_risk_model_and_thresholds(
            MODEL_PATH, THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
        )
        for name, payload in REPRESENTATIVE_PROFILES[:3]:
            with self.subTest(profile=name):
                api_data = self.client.post("/api/predict/explain", json=payload).json()
                row = dict(payload, customerID="CUSTOM-INPUT")
                eng = add_engineered_features(pd.DataFrame([row])).drop(columns=["customerID"])
                ref = explain_individual_customer(
                    pipeline, eng, customer_id="CUSTOM-INPUT", threshold=thresholds.high_min, top_k=10
                )
                self.assertAlmostEqual(api_data["base_value"], float(ref["base_value"]), places=4)
                ref_top10 = ref["all_contributions"].head(10)
                self.assertEqual(
                    [f["feature_name"] for f in api_data["features"]],
                    list(ref_top10["feature_label"]),
                )
                for f, (_, r_row) in zip(api_data["features"], ref_top10.iterrows()):
                    self.assertAlmostEqual(f["shap_value"], float(r_row["shap_value"]), places=6)

    def test_invalid_inputs_return_422(self) -> None:
        _, base = REPRESENTATIVE_PROFILES[0]
        bad = dict(base, Contract="InvalidContract")
        self.assertEqual(self.client.post("/api/predict/explain", json=bad).status_code, 422)

    def test_missing_model_returns_503_without_path_leak(self) -> None:
        _load_once.cache_clear()
        try:
            with patch(
                "backend.model_loader.AUTHORITATIVE_MODEL_PATH",
                Path("secret_path/missing.joblib"),
            ):
                _, payload = REPRESENTATIVE_PROFILES[0]
                resp = self.client.post("/api/predict/explain", json=payload)
                self.assertEqual(resp.status_code, 503)
                self.assertNotIn("secret_path", resp.json()["detail"])
        finally:
            _load_once.cache_clear()

    def test_shap_failure_handled_safely_without_stack_trace(self) -> None:
        with patch(
            "backend.routers.prediction.explain_individual_customer",
            side_effect=RuntimeError("internal tree failure C:\\secret\\model"),
        ):
            _, payload = REPRESENTATIVE_PROFILES[0]
            resp = self.client.post("/api/predict/explain", json=payload)
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("C:\\secret", resp.json()["detail"])
            self.assertNotIn("RuntimeError", resp.json()["detail"])

    def test_model_loads_only_once_across_explain_requests(self) -> None:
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
            self.assertEqual(self.client.post("/api/predict/explain", json=p1).status_code, 200)
            self.assertEqual(self.client.post("/api/predict/explain", json=p2).status_code, 200)
            self.assertEqual(mock_loader.call_count, 1)
        _load_once.cache_clear()


if __name__ == "__main__":
    unittest.main()
