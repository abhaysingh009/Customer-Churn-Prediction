"""Unit, filtering, pagination, export, caching, and parity tests for Phase 7 Retention API."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.main import app
from backend.model_loader import _load_once
from backend.services.retention_service import _cached_retention_bundle, clear_retention_cache
from backend.services.risk_service import clear_risk_cache

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_PRIORITY_CSV = PROJECT_ROOT / "reports" / "models" / "retention" / "retention_priority_summary.csv"
SAVED_ACTION_CSV = PROJECT_ROOT / "reports" / "models" / "retention" / "retention_action_summary.csv"
SAVED_TEST_REC_CSV = PROJECT_ROOT / "reports" / "models" / "retention" / "retention_recommendations_test.csv"


class TestPhase7RetentionAPI(unittest.TestCase):
    """Verify /api/retention/overview, /customers, /export, caching, and parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_retention_overview_schema_kpis_and_artifact_parity(self) -> None:
        resp = self.client.get("/api/retention/overview?scope=test")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["scope"], "test")
        self.assertIsNone(data["scope_warning"])
        self.assertIn("not guaranteed churn losses", data["billing_exposure_disclaimer"].lower())

        kpis = data["kpis"]
        self.assertEqual(kpis["total_customers"], 1409)
        self.assertEqual(kpis["at_risk_count"], 780)
        self.assertEqual(kpis["high_risk_count"], 432)
        self.assertAlmostEqual(kpis["high_risk_monthly_revenue"], 32886.85, places=2)
        self.assertAlmostEqual(kpis["total_at_risk_monthly_revenue"], 57073.50, places=2)

        # Priority summary parity
        saved_prio = pd.read_csv(SAVED_PRIORITY_CSV).set_index("priority_tier")
        for item in data["priority_summary"]:
            t = item["priority_tier"]
            self.assertEqual(item["customer_count"], int(saved_prio.loc[t, "customer_count"]))
            self.assertAlmostEqual(
                item["total_monthly_charges"],
                float(saved_prio.loc[t, "total_monthly_charges"]),
                places=2,
            )

        # Action summary parity
        saved_act = pd.read_csv(SAVED_ACTION_CSV).set_index("recommended_action")
        for item in data["action_summary"]:
            a = item["recommended_action"]
            self.assertEqual(item["eligible_customers"], int(saved_act.loc[a, "eligible_customers"]))
            self.assertEqual(
                item["at_risk_customers_targeted"],
                int(saved_act.loc[a, "at_risk_customers_targeted"]),
            )
            self.assertEqual(item["suppressed_customers"], 0)

        json.dumps(data, allow_nan=False)

    def test_full_scope_includes_warning(self) -> None:
        resp = self.client.get("/api/retention/overview?scope=full")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["scope"], "full")
        self.assertIsNotNone(data["scope_warning"])
        self.assertEqual(data["kpis"]["total_customers"], 7043)

    def test_customers_filtering_sorting_pagination_and_parity(self) -> None:
        # Filter Priority 1 (432 customers)
        r_p1 = self.client.get(
            "/api/retention/customers?scope=test&priority_tiers=Priority+1+-+Immediate+Outreach&page=1&page_size=200"
        )
        self.assertEqual(r_p1.status_code, 200)
        d_p1 = r_p1.json()
        self.assertEqual(d_p1["total_filtered"], 432)
        self.assertTrue(all(c["risk_level"] == "High Risk" for c in d_p1["customers"]))

        # Low Risk guard parity: Low Risk customers receive Standard Loyalty Recognition and $0 exposure
        r_low = self.client.get(
            "/api/retention/customers?scope=test&risk_levels=Low+Risk&page=1&page_size=50"
        )
        self.assertEqual(r_low.status_code, 200)
        for c in r_low.json()["customers"]:
            self.assertEqual(c["primary_action"], "Standard Loyalty Recognition (No Discount Needed)")
            self.assertEqual(c["monthly_revenue_at_risk"], 0.0)

        # Pagination disjointness across Priority 2 (348 rows, page_size=200 -> 200 + 148)
        p1 = self.client.get(
            "/api/retention/customers?scope=test&priority_tiers=Priority+2+-+Proactive+Nurture&page=1&page_size=200"
        ).json()
        p2 = self.client.get(
            "/api/retention/customers?scope=test&priority_tiers=Priority+2+-+Proactive+Nurture&page=2&page_size=200"
        ).json()
        self.assertEqual(p1["total_pages"], 2)
        ids_1 = [c["customerID"] for c in p1["customers"]]
        ids_2 = [c["customerID"] for c in p2["customers"]]
        self.assertEqual(len(ids_1) + len(ids_2), 348)
        self.assertEqual(len(set(ids_1) & set(ids_2)), 0)

        # Sort ascending by MonthlyCharges
        r_asc = self.client.get(
            "/api/retention/customers?scope=test&sort_by=MonthlyCharges&ascending=true&page=1&page_size=50"
        )
        self.assertEqual(r_asc.status_code, 200)
        charges = [c["MonthlyCharges"] for c in r_asc.json()["customers"]]
        self.assertTrue(all(charges[i] <= charges[i + 1] for i in range(len(charges) - 1)))

        # Parity against saved Phase 8.1 CSV
        saved_rec = pd.read_csv(SAVED_TEST_REC_CSV).set_index("customerID")
        for c in d_p1["customers"][:5]:
            cid = c["customerID"]
            self.assertEqual(c["primary_action"], str(saved_rec.loc[cid, "primary_action"]))
            self.assertEqual(c["recommended_actions"], str(saved_rec.loc[cid, "recommended_actions"]))
            self.assertAlmostEqual(
                c["churn_probability"], float(saved_rec.loc[cid, "churn_probability"]), places=6
            )

    def test_invalid_query_parameters_return_400(self) -> None:
        self.assertEqual(self.client.get("/api/retention/overview?scope=bad").status_code, 400)
        self.assertEqual(self.client.get("/api/retention/customers?sort_by=invalid").status_code, 400)
        self.assertEqual(self.client.get("/api/retention/customers?priority_tiers=BadTier").status_code, 400)
        self.assertEqual(self.client.get("/api/retention/customers?risk_levels=Extreme").status_code, 400)
        self.assertEqual(self.client.get("/api/retention/customers?primary_actions=FakePlay").status_code, 400)

    def test_export_endpoint_full_and_filtered(self) -> None:
        r_all = self.client.get("/api/retention/export?scope=test")
        self.assertEqual(r_all.status_code, 200)
        self.assertIn("text/csv", r_all.headers.get("content-type", ""))
        self.assertEqual(len(r_all.text.strip().splitlines()), 1410)  # header + 1409 rows

        r_high = self.client.get(
            "/api/retention/export?scope=test&priority_tiers=Priority+1+-+Immediate+Outreach"
        )
        self.assertEqual(r_high.status_code, 200)
        self.assertEqual(len(r_high.text.strip().splitlines()), 433)  # header + 432 rows

    def test_cached_service_avoids_recomputation(self) -> None:
        clear_retention_cache()
        _ = self.client.get("/api/retention/overview?scope=test")
        info_before = _cached_retention_bundle.cache_info()
        _ = self.client.get("/api/retention/customers?scope=test&page=1&page_size=10")
        info_after = _cached_retention_bundle.cache_info()
        self.assertGreater(info_after.hits, info_before.hits)

    def test_missing_model_and_empty_dataset_return_503(self) -> None:
        clear_retention_cache()
        clear_risk_cache()
        _load_once.cache_clear()
        try:
            with patch(
                "backend.model_loader.AUTHORITATIVE_MODEL_PATH",
                Path("missing_dir/missing.joblib"),
            ):
                resp = self.client.get("/api/retention/overview?scope=test")
                self.assertEqual(resp.status_code, 503)
                self.assertNotIn("missing_dir", resp.json()["detail"])
        finally:
            clear_retention_cache()
            clear_risk_cache()
            _load_once.cache_clear()

        clear_retention_cache()
        clear_risk_cache()
        try:
            with patch(
                "backend.services.risk_service.get_raw_dataframe",
                side_effect=HTTPException(status_code=503, detail="Dataset is empty."),
            ):
                resp = self.client.get("/api/retention/overview?scope=test")
                self.assertEqual(resp.status_code, 503)
        finally:
            clear_retention_cache()
            clear_risk_cache()


if __name__ == "__main__":
    unittest.main()
