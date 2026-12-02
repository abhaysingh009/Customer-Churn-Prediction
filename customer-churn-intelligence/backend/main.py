"""FastAPI application entry point (Phase 2 Foundation)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import (
    ALLOWED_ORIGINS,
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    SERVICE_NAME,
)
from backend.routers import (
    dashboard,
    data_overview,
    eda,
    explainability,
    insights,
    models,
    prediction,
    retention,
    risk,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage backend startup and shutdown lifecycle."""
    logger.info("Starting %s v%s", SERVICE_NAME, API_VERSION)
    yield
    logger.info("Shutting down %s", SERVICE_NAME)


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/api/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Confirm that the FastAPI server is running."""
    return {
        "status": "healthy",
        "service": SERVICE_NAME,
    }


app.include_router(dashboard.router)
app.include_router(data_overview.router)
app.include_router(eda.router)
app.include_router(models.router)
app.include_router(insights.router)
app.include_router(prediction.router)
app.include_router(risk.router)
app.include_router(retention.router)
app.include_router(explainability.router)
