"""Phase 9 Backend Integration & Final QA Test Suite."""

from __future__ import annotations

import csv
import io
import unittest

from fastapi.testclient import TestClient

from backend.main import app
from tests.test_phase4_prediction_api import REPRESENTATIVE_PROFILES


class TestPhase9BackendQA(unittest.TestCase):
    """Comprehensive cross-endpoint integration, contract, cache, export, and CORS QA."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_cross_endpoint_dataset_and_population_consistency(self) -> None:
        dash = self.client.get("/api/dashboard/overview").json()
        data_ov = self.client.get("/api/data/overview").json()
        eda_ov = self.client.get("/api/eda/overview").json()

        # Dataset size and columns agree across Dashboard, Data Overview, and EDA
        self.assertEqual(dash["kpis"]["total_customers"], 7043)
        self.assertEqual(data_ov["summary"]["num_rows"], 7043)
        self.assertEqual(eda_ov["kpis"]["total_customers"], 7043)
        self.assertEqual(dash["kpis"]["total_columns"], 21)
        self.assertEqual(data_ov["summary"]["num_columns"], 21)

        # Churn + retained reconcile to 7,043
        self.assertEqual(
            dash["kpis"]["churned_customers"] + dash["kpis"]["retained_customers"],
            7043,
        )
        self.assertEqual(eda_ov["kpis"]["churned_customers"], dash["kpis"]["churned_customers"])

        # EDA category totals reconcile to 7,043
        for col in ["Contract", "InternetService", "gender"]:
            cats = self.client.get(f"/api/eda/category?column={col}").json()["categories"]
            self.assertEqual(sum(c["customer_count"] for c in cats), 7043)

        # Risk & Retention test populations reconcile to 1,409 and full to 7,043
        risk_test = self.client.get("/api/risk/overview?scope=test").json()
        ret_test = self.client.get("/api/retention/overview?scope=test").json()
        self.assertEqual(risk_test["kpis"]["total_customers"], 1409)
        self.assertEqual(ret_test["kpis"]["total_customers"], 1409)
        self.assertEqual(
            risk_test["kpis"]["counts_by_risk"]["High Risk"],
            ret_test["kpis"]["high_risk_count"],
        )

        risk_full = self.client.get("/api/risk/overview?scope=full").json()
        ret_full = self.client.get("/api/retention/overview?scope=full").json()
        self.assertEqual(risk_full["kpis"]["total_customers"], 7043)
        self.assertEqual(ret_full["kpis"]["total_customers"], 7043)

    def test_prediction_explain_and_full_endpoint_parity(self) -> None:
        for name, payload in REPRESENTATIVE_PROFILES:
            with self.subTest(profile=name):
                r_single = self.client.post("/api/predict/single", json=payload).json()
                r_explain = self.client.post("/api/predict/explain", json=payload).json()
                r_full = self.client.post("/api/predict/full", json=payload).json()

                for field in (
                    "churn_probability",
                    "churn_probability_pct",
                    "predicted_churn",
                    "decision",
                    "risk_tier",
                    "threshold_used",
                ):
                    self.assertEqual(r_single[field], r_explain[field])
                    self.assertEqual(r_single[field], r_full[field])

                self.assertEqual(r_explain["base_value"], r_full["base_value"])
                self.assertEqual(r_explain["features"], r_full["features"])

    def test_explainability_test_customer_bounds_0_and_1408(self) -> None:
        r0 = self.client.get("/api/explainability/test-customer/0")
        r_last = self.client.get("/api/explainability/test-customer/1408")
        self.assertEqual(r0.status_code, 200)
        self.assertEqual(r_last.status_code, 200)
        self.assertEqual(r_last.json()["customer_index"], 1408)
        self.assertEqual(self.client.get("/api/explainability/test-customer/1409").status_code, 400)

    def test_cache_isolation_across_filtered_and_sorted_requests(self) -> None:
        base_ov = self.client.get("/api/risk/overview?scope=test").json()
        # Run filtered & ascending sorted requests
        _ = self.client.get(
            "/api/risk/customers?scope=test&risk_levels=High+Risk&sort_by=tenure&ascending=true&page=1&page_size=25"
        )
        _ = self.client.get(
            "/api/retention/customers?scope=test&priority_tiers=Priority+1+-+Immediate+Outreach&sort_by=MonthlyCharges&ascending=true"
        )
        # Subsequent overview & default customer order must remain identical
        after_ov = self.client.get("/api/risk/overview?scope=test").json()
        self.assertEqual(base_ov["kpis"], after_ov["kpis"])
        c_default = self.client.get("/api/risk/customers?scope=test&page=1&page_size=5").json()["customers"]
        probs = [c["churn_probability"] for c in c_default]
        self.assertTrue(all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1)))

    def test_csv_exports_parse_cleanly_without_index_column(self) -> None:
        for url, expected_rows in [
            ("/api/risk/export?scope=test", 1409),
            ("/api/retention/export?scope=test", 1409),
            ("/api/retention/export?scope=test&priority_tiers=Priority+1+-+Immediate+Outreach", 432),
        ]:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/csv", resp.headers.get("content-type", ""))
            rows = list(csv.reader(io.StringIO(resp.text)))
            header = rows[0]
            self.assertNotIn("", header)
            self.assertNotIn("Unnamed: 0", header)
            self.assertEqual(header[0], "customerID")
            self.assertEqual(len(rows) - 1, expected_rows)

    def test_error_handling_extra_fields_and_invalid_pagination(self) -> None:
        _, payload = REPRESENTATIVE_PROFILES[0]
        extra = dict(payload, unexpected_field="bad")
        self.assertEqual(self.client.post("/api/predict/single", json=extra).status_code, 422)
        self.assertEqual(self.client.post("/api/predict/explain", json=extra).status_code, 422)
        self.assertEqual(self.client.post("/api/predict/full", json=extra).status_code, 422)

        self.assertEqual(self.client.get("/api/risk/customers?page=0").status_code, 422)
        self.assertEqual(self.client.get("/api/risk/customers?page_size=500").status_code, 422)
        self.assertEqual(self.client.get("/api/retention/customers?page=0").status_code, 422)

    def test_cors_preflight_and_docs_reliability(self) -> None:
        pre = self.client.options(
            "/api/predict/single",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        self.assertEqual(pre.status_code, 200)
        self.assertEqual(pre.headers.get("access-control-allow-origin"), "http://localhost:5173")
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)
        self.assertEqual(self.client.get("/docs").status_code, 200)


if __name__ == "__main__":
    unittest.main()
