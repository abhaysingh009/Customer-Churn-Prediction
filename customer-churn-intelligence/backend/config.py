"""Centralized configuration and path resolution for the FastAPI backend."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATASET_PATH: Path = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
AUTHORITATIVE_MODEL_PATH: Path = MODELS_DIR / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
AUTHORITATIVE_THRESHOLD_PATH: Path = MODELS_DIR / "optimized" / "revision_1" / "selected_threshold.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"

SERVICE_NAME: str = "customer-churn-intelligence-api"
API_TITLE: str = "Customer Churn Prediction & Retention Intelligence API"
API_VERSION: str = "0.1.0"
API_DESCRIPTION: str = (
    "FastAPI backend for the Customer Churn Prediction & Retention Intelligence System."
)

ALLOWED_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
