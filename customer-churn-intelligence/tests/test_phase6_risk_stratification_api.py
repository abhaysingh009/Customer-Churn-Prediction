"""Unit, filtering, pagination, parity, and error tests for Phase 6 Risk Stratification API."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.model_loader import _load_once
from backend.services.risk_service import clear_risk_cache
from src.data.cleaning import clean_telco_data
from src.preprocessing.pipeline import separate_features_target_ids, split_train_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SAVED_SUMMARY_CSV = PROJECT_ROOT / "reports" / "models" / "risk_stratification" / "risk_segment_summary.csv"


class TestPhase6RiskStratificationAPI(unittest.TestCase):
    """Verify /api/risk/overview, /api/risk/customers, /api/risk/export, and parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_risk_overview_schema_counts_percentages_and_thresholds(self) -> None:
        resp = self.client.get("/api/risk/overview?scope=test")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["scope"], "test")
        self.assertIsNone(data["scope_warning"])
        self.assertAlmostEqual(data["thresholds"]["low_max"], 0.30, places=2)
        self.assertAlmostEqual(data["thresholds"]["high_min"], 0.60, places=2)
        self.assertEqual(len(data["thresholds"]["rules"]), 3)
        self.assertIn("not calibrated", data["calibration_caution"].lower())

        kpis = data["kpis"]
        self.assertEqual(kpis["total_customers"], 1409)
        self.assertEqual(kpis["counts_by_risk"]["Low Risk"], 629)
        self.assertEqual(kpis["counts_by_risk"]["Medium Risk"], 348)
        self.assertEqual(kpis["counts_by_risk"]["High Risk"], 432)
        self.assertEqual(sum(kpis["counts_by_risk"].values()), 1409)
        self.assertAlmostEqual(sum(kpis["pcts_by_risk"].values()), 100.0, delta=0.1)

        # Parity with saved Phase 7 summary CSV
        saved = pd.read_csv(SAVED_SUMMARY_CSV).set_index("risk_level")
        for seg in data["segment_summary"]:
            lvl = seg["risk_level"]
            self.assertEqual(seg["customer_count"], int(saved.loc[lvl, "customer_count"]))
            self.assertAlmostEqual(
                seg["avg_churn_probability_pct"],
                float(saved.loc[lvl, "avg_churn_probability_pct"]),
                places=2,
            )

        self.assertEqual(len(data["tenure_quantiles"]), 3)
        self.assertEqual(len(data["monthly_charges_quantiles"]), 3)
        json.dumps(data, allow_nan=False)

    def test_full_scope_includes_warning_and_all_7043_customers(self) -> None:
        resp = self.client.get("/api/risk/overview?scope=full")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["scope"], "full")
        self.assertIsNotNone(data["scope_warning"])
        self.assertEqual(data["kpis"]["total_customers"], 7043)

    def test_customers_filtering_sorting_and_pagination_integrity(self) -> None:
        # Filter High Risk only
        resp_high = self.client.get("/api/risk/customers?scope=test&risk_levels=High+Risk&page=1&page_size=200")
        self.assertEqual(resp_high.status_code, 200)
        high_data = resp_high.json()
        self.assertEqual(high_data["total_filtered"], 432)
        self.assertTrue(all(c["risk_level"] == "High Risk" for c in high_data["customers"]))
        probs = [c["churn_probability"] for c in high_data["customers"]]
        self.assertTrue(all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1)))

        # Sort ascending by tenure
        resp_asc = self.client.get(
            "/api/risk/customers?scope=test&risk_levels=Low+Risk&sort_by=tenure&ascending=true&page=1&page_size=50"
        )
        self.assertEqual(resp_asc.status_code, 200)
        tenures = [c["tenure"] for c in resp_asc.json()["customers"]]
        self.assertTrue(all(tenures[i] <= tenures[i + 1] for i in range(len(tenures) - 1)))

        # Pagination disjointness across Medium Risk (348 rows, page_size=200 -> 200 + 148)
        p1 = self.client.get("/api/risk/customers?scope=test&risk_levels=Medium+Risk&page=1&page_size=200").json()
        p2 = self.client.get("/api/risk/customers?scope=test&risk_levels=Medium+Risk&page=2&page_size=200").json()
        self.assertEqual(p1["total_pages"], 2)
        ids_1 = [c["customerID"] for c in p1["customers"]]
        ids_2 = [c["customerID"] for c in p2["customers"]]
        self.assertEqual(len(ids_1) + len(ids_2), 348)
        self.assertEqual(len(set(ids_1) & set(ids_2)), 0)

    def test_invalid_query_parameters_return_400(self) -> None:
        self.assertEqual(self.client.get("/api/risk/overview?scope=invalid").status_code, 400)
        self.assertEqual(self.client.get("/api/risk/customers?sort_by=bad_col").status_code, 400)
        self.assertEqual(self.client.get("/api/risk/customers?risk_levels=Extreme").status_code, 400)

    def test_batch_scoring_parity_with_single_prediction_endpoint(self) -> None:
        raw_df = pd.read_csv(RAW_CSV)
        cleaned, _ = clean_telco_data(raw_df)
        X, y, ids = separate_features_target_ids(cleaned)
        split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        X_test, ids_test = split["X_test"], split["ids_test"]

        # Fetch all test customers from batch endpoint
        batch_rows: list[dict] = []
        for page in range(1, 9):
            r = self.client.get(f"/api/risk/customers?scope=test&page={page}&page_size=200").json()
            batch_rows.extend(r["customers"])
        batch_by_id = {c["customerID"]: c for c in batch_rows}

        # Compare 3 representative test customers against POST /api/predict/single
        for iloc_idx in [0, 10, 25]:
            cust_id = str(ids_test.iloc[iloc_idx])
            row_payload = X_test.iloc[iloc_idx].to_dict()
            single_resp = self.client.post("/api/predict/single", json=row_payload)
            self.assertEqual(single_resp.status_code, 200)
            single_data = single_resp.json()
            batch_item = batch_by_id[cust_id]
            self.assertAlmostEqual(batch_item["churn_probability"], single_data["churn_probability"], places=6)
            self.assertEqual(batch_item["risk_level"], single_data["risk_tier"])

    def test_csv_export_endpoint(self) -> None:
        resp = self.client.get("/api/risk/export?scope=test")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/csv", resp.headers.get("content-type", ""))
        lines = resp.text.strip().splitlines()
        self.assertEqual(len(lines), 1410)  # header + 1409 rows

    def test_missing_model_and_empty_dataset_return_503(self) -> None:
        clear_risk_cache()
        _load_once.cache_clear()
        try:
            with patch(
                "backend.model_loader.AUTHORITATIVE_MODEL_PATH",
                Path("missing_dir/missing.joblib"),
            ):
                resp = self.client.get("/api/risk/overview?scope=test")
                self.assertEqual(resp.status_code, 503)
                self.assertNotIn("missing_dir", resp.json()["detail"])
        finally:
            clear_risk_cache()
            _load_once.cache_clear()

        clear_risk_cache()
        try:
            from fastapi import HTTPException as FastAPIHTTPException
            with patch(
                "backend.services.risk_service.get_raw_dataframe",
                side_effect=FastAPIHTTPException(status_code=503, detail="Dataset is empty."),
            ):
                resp = self.client.get("/api/risk/overview?scope=test")
                self.assertEqual(resp.status_code, 503)
        finally:
            clear_risk_cache()


if __name__ == "__main__":
    unittest.main()
