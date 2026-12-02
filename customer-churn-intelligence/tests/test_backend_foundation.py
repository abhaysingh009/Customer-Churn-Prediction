"""Unit tests for Phase 2 FastAPI backend foundation."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from backend.config import ALLOWED_ORIGINS, PROJECT_ROOT, SERVICE_NAME
from backend.main import app


class TestBackendFoundation(unittest.TestCase):
    """Verify health endpoint, 404 handling, CORS, Swagger docs, and config paths."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint_returns_200_and_expected_payload(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data, {"status": "healthy", "service": SERVICE_NAME})

    def test_unknown_endpoint_returns_404(self) -> None:
        resp = self.client.get("/api/does-not-exist")
        self.assertEqual(resp.status_code, 404)

    def test_cors_allows_local_vite_origins(self) -> None:
        for origin in ["http://localhost:5173", "http://127.0.0.1:5173"]:
            self.assertIn(origin, ALLOWED_ORIGINS)
            resp = self.client.get("/api/health", headers={"Origin": origin})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("access-control-allow-origin"), origin)

        disallowed = self.client.get("/api/health", headers={"Origin": "http://evil.example.com"})
        self.assertIsNone(disallowed.headers.get("access-control-allow-origin"))

    def test_swagger_docs_and_openapi_available(self) -> None:
        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)
        self.assertIn("Swagger UI", docs_resp.text)

        openapi_resp = self.client.get("/openapi.json")
        self.assertEqual(openapi_resp.status_code, 200)
        self.assertIn("/api/health", openapi_resp.json().get("paths", {}))

    def test_project_root_resolves_reliably(self) -> None:
        self.assertTrue((PROJECT_ROOT / "app.py").exists())
        self.assertTrue((PROJECT_ROOT / "backend" / "main.py").exists())


if __name__ == "__main__":
    unittest.main()
