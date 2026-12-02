"""Unit tests for Phase 3 read-only analytics FastAPI endpoints."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app


class TestPhase3AnalyticsAPIs(unittest.TestCase):
    """Verify Dashboard, Data Overview, EDA, Model Comparison, and Insights endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_dashboard_overview_values_and_structure(self) -> None:
        resp = self.client.get("/api/dashboard/overview")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        kpis = data["kpis"]
        self.assertEqual(kpis["total_customers"], 7043)
        self.assertEqual(kpis["total_columns"], 21)
        self.assertEqual(kpis["churned_customers"], 1869)
        self.assertEqual(kpis["retained_customers"], 5174)
        self.assertAlmostEqual(kpis["historical_churn_rate_pct"], 26.54, places=2)
        self.assertAlmostEqual(kpis["final_model_roc_auc"], 0.8411, places=4)
        self.assertAlmostEqual(kpis["final_model_f1"], 0.6129, places=4)
        self.assertAlmostEqual(kpis["decision_threshold"], 0.60, places=2)
        self.assertEqual(kpis["high_risk_customer_count"], 432)
        self.assertAlmostEqual(kpis["high_risk_billing_exposure_monthly"], 32886.85, places=2)

        self.assertEqual(len(data["charts"]["historical_churn_distribution"]), 2)
        self.assertEqual(len(data["charts"]["held_out_risk_distribution"]), 3)
        self.assertEqual(len(data["tables"]["top_shap_drivers"]), 5)
        self.assertEqual(len(data["tables"]["risk_segment_summary"]), 3)

    def test_data_overview_schema_and_whitespace_audit(self) -> None:
        resp = self.client.get("/api/data/overview")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["summary"]["num_rows"], 7043)
        self.assertEqual(data["summary"]["num_columns"], 21)
        self.assertEqual(data["summary"]["duplicate_rows"], 0)
        self.assertEqual(data["whitespace_findings"].get("TotalCharges"), 11)
        self.assertEqual(len(data["schema_summary"]), 21)
        self.assertEqual(len(data["sample_preview"]), 20)
        # Ensure no local filesystem paths leaked
        self.assertNotIn("C:\\", json.dumps(data))

    def test_eda_overview_category_numeric_and_segments(self) -> None:
        ov_resp = self.client.get("/api/eda/overview")
        self.assertEqual(ov_resp.status_code, 200)
        ov = ov_resp.json()
        self.assertEqual(ov["kpis"]["total_customers"], 7043)
        self.assertEqual(len(ov["tenure_groups"]), 4)
        self.assertEqual(len(ov["numerical_correlation"]), 3)

        for cat_col in ["Contract", "InternetService", "PaymentMethod"]:
            cat_resp = self.client.get(f"/api/eda/category?column={cat_col}")
            self.assertEqual(cat_resp.status_code, 200)
            cat_data = cat_resp.json()
            self.assertEqual(cat_data["column"], cat_col)
            self.assertGreaterEqual(len(cat_data["categories"]), 2)

        for num_col in ["tenure", "MonthlyCharges", "TotalCharges"]:
            num_resp = self.client.get(f"/api/eda/numeric?column={num_col}")
            self.assertEqual(num_resp.status_code, 200)
            num_data = num_resp.json()
            self.assertEqual(num_data["column"], num_col)
            self.assertIn("overall", num_data["summary"])
            self.assertIn("by_churn", num_data["summary"])
            self.assertEqual(len(num_data["histogram"]), 15)

        seg_resp = self.client.get("/api/eda/segments")
        self.assertEqual(seg_resp.status_code, 200)
        self.assertGreater(len(seg_resp.json()["segments"]), 0)

    def test_eda_invalid_columns_return_400(self) -> None:
        bad_cat = self.client.get("/api/eda/category?column=NotAColumn")
        self.assertEqual(bad_cat.status_code, 400)
        bad_num = self.client.get("/api/eda/numeric?column=Contract")
        self.assertEqual(bad_num.status_code, 400)

    def test_model_comparison_valid_and_invalid_phases(self) -> None:
        rev1 = self.client.get("/api/models/comparison?phase=revision_1")
        self.assertEqual(rev1.status_code, 200)
        self.assertEqual(rev1.json()["phase"], "revision_1")
        self.assertAlmostEqual(rev1.json()["metadata"]["selected_threshold"], 0.60, places=2)
        self.assertEqual(len(rev1.json()["test_comparison"]), 4)

        opt = self.client.get("/api/models/comparison?phase=optimization")
        self.assertEqual(opt.status_code, 200)
        self.assertEqual(opt.json()["phase"], "optimization")
        self.assertIn("class_weight_comparison", opt.json())

        base = self.client.get("/api/models/comparison?phase=baseline")
        self.assertEqual(base.status_code, 200)
        self.assertEqual(base.json()["phase"], "baseline")
        self.assertEqual(len(base.json()["test_comparison"]), 4)
        self.assertEqual(len(base.json()["confusion_matrices"]), 4)

        bad_phase = self.client.get("/api/models/comparison?phase=invalid_phase")
        self.assertEqual(bad_phase.status_code, 400)

    def test_churn_insights_endpoint(self) -> None:
        resp = self.client.get("/api/insights")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreater(len(data["eda_segments"]), 0)
        self.assertEqual(len(data["top_shap_drivers"]), 10)
        self.assertEqual(len(data["risk_segment_characteristics"]), 3)
        self.assertGreater(len(data["contract_by_risk"]), 0)

    def test_missing_artifact_returns_503_without_path_leak(self) -> None:
        with patch("backend.utils.RAW_DATASET_PATH", Path("nonexistent/missing.csv")):
            resp = self.client.get("/api/data/overview")
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("nonexistent", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
