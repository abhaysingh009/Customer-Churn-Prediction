"""Phase 8 coverage audit tests: route inventory, all 9 pages, and gap-closing endpoints."""

from __future__ import annotations

import json
import unittest

from fastapi.testclient import TestClient

from backend.main import app
from tests.test_phase4_prediction_api import REPRESENTATIVE_PROFILES

PAGE_TO_API_ROUTES: dict[str, list[str]] = {
    "Dashboard": ["/api/dashboard/overview"],
    "Data Overview": ["/api/data/overview"],
    "Exploratory Data Analysis": [
        "/api/eda/overview",
        "/api/eda/category",
        "/api/eda/numeric",
        "/api/eda/segments",
    ],
    "Model Training & Comparison": ["/api/models/comparison"],
    "Customer Predictions": ["/api/predict/single", "/api/predict/explain", "/api/predict/full"],
    "Churn Insights": ["/api/insights"],
    "Explainability": ["/api/explainability/global", "/api/explainability/test-customer/{customer_index}"],
    "Risk Stratification": ["/api/risk/overview", "/api/risk/customers", "/api/risk/export"],
    "Retention Intelligence": [
        "/api/retention/overview",
        "/api/retention/customers",
        "/api/retention/export",
    ],
}


class TestPhase8CoverageAudit(unittest.TestCase):
    """Verify full 9-page backend coverage and Phase 8 gap-closing endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_all_9_pages_mapped_and_registered_in_openapi(self) -> None:
        self.assertEqual(len(PAGE_TO_API_ROUTES), 9)
        openapi_paths = set(self.client.get("/openapi.json").json().get("paths", {}).keys())
        self.assertIn("/api/health", openapi_paths)
        for page, routes in PAGE_TO_API_ROUTES.items():
            with self.subTest(page=page):
                for route in routes:
                    self.assertIn(route, openapi_paths)

    def test_global_explainability_endpoint(self) -> None:
        resp = self.client.get("/api/explainability/global")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["sample_size"], 500)
        self.assertEqual(data["random_state"], 42)
        self.assertEqual(data["test_set_size"], 1409)
        self.assertEqual(data["output_scale"], "probability")
        self.assertEqual(len(data["top_features"]), 15)
        json.dumps(data, allow_nan=False)

    def test_test_customer_explainability_valid_and_out_of_range(self) -> None:
        r0 = self.client.get("/api/explainability/test-customer/0")
        self.assertEqual(r0.status_code, 200)
        d0 = r0.json()
        self.assertEqual(d0["customer_index"], 0)
        self.assertEqual(d0["customer_id"], "4376-KFVRS")
        self.assertEqual(len(d0["features"]), 12)
        self.assertGreater(len(d0["top_decreasing_factors"]), 0)
        json.dumps(d0, allow_nan=False)

        r5 = self.client.get("/api/explainability/test-customer/5")
        self.assertEqual(r5.status_code, 200)
        self.assertEqual(r5.json()["customer_id"], "4686-UXDML")
        self.assertEqual(r5.json()["decision"], "Churn")

        self.assertEqual(self.client.get("/api/explainability/test-customer/-1").status_code, 400)
        self.assertEqual(self.client.get("/api/explainability/test-customer/1409").status_code, 400)

    def test_predict_full_combines_prediction_shap_and_retention(self) -> None:
        _, payload = REPRESENTATIVE_PROFILES[0]  # High Risk
        resp = self.client.post("/api/predict/full", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # Matches /api/predict/single
        p4 = self.client.post("/api/predict/single", json=payload).json()
        self.assertEqual(data["churn_probability"], p4["churn_probability"])
        self.assertEqual(data["risk_tier"], p4["risk_tier"])
        self.assertEqual(data["decision"], p4["decision"])

        # Includes retention plays and SHAP features
        self.assertEqual(data["priority_tier"], "Priority 1 - Immediate Outreach")
        self.assertGreaterEqual(len(data["recommended_actions"]), 1)
        self.assertEqual(len(data["features"]), 10)
        json.dumps(data, allow_nan=False)

        # Invalid input still returns 422
        bad = dict(payload, Contract="Invalid")
        self.assertEqual(self.client.post("/api/predict/full", json=bad).status_code, 422)


if __name__ == "__main__":
    unittest.main()
