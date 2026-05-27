"""FastAPI route aggregation.

Phase 1 exposes /health and /regime/current. The full endpoint set lands in phase 3.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.services.regime_service import get_regime_service

api_router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    app_env: str
    data_provider: str
    timestamp: datetime


@api_router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        data_provider=settings.market_data_provider,
        timestamp=datetime.now(timezone.utc),
    )


class KeyDriver(BaseModel):
    feature: str
    z_score: float
    direction: Literal["high", "low"]


class RegimeSnapshotResponse(BaseModel):
    as_of: date
    model: str
    label: str
    posterior: dict[str, float] = Field(..., description="Posterior probability per regime label; sums to 1")
    key_drivers: list[KeyDriver]
    hy_spread_proxy_active: bool


@api_router.get("/regime/current", response_model=RegimeSnapshotResponse)
def regime_current(
    model: Literal["baseline_threshold", "baseline_kmeans"] = Query("baseline_threshold"),
) -> RegimeSnapshotResponse:
    try:
        snap = get_regime_service().current_snapshot(model=model)
    except Exception as exc:  # data fetch / classifier failures
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RegimeSnapshotResponse(
        as_of=snap.as_of,
        model=snap.model,
        label=snap.label,
        posterior=snap.posterior,
        key_drivers=[KeyDriver(**d) for d in snap.key_drivers],
        hy_spread_proxy_active=snap.hy_spread_proxy_active,
    )
