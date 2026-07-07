"""FastAPI routes + Pydantic request/response models for the whole API.

Every endpoint returns a typed Pydantic model (mappings keyed by regime/ticker
use ``dict[str, float]``-style typed dicts — there are no untyped payloads).
Heavy analytics are served from the cached AnalyticsEngine / services so the
endpoints stay thin.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.analytics.data_providers import get_data_provider
from backend.analytics.data_providers.cache import HistoricalDataFetcher
from backend.analytics.data_providers.macro import SERIES, MacroDataFetcher
from backend.analytics.regimes.labels import REGIME_ORDER
from backend.config import get_settings
from backend.services.analytics_engine import get_analytics_engine
from backend.services.backtest_service import get_backtest_service
from backend.services.portfolio_service import get_portfolio_service

logger = logging.getLogger(__name__)
api_router = APIRouter()

RegimeModel = Literal["baseline_threshold", "baseline_kmeans", "hmm"]

# Display universe for the standalone covariance heatmap endpoint.
COVARIANCE_UNIVERSE = ["SPY", "QQQ", "TLT", "GLD", "HYG", "XLF", "XLK", "XLE"]


# --- health / data status ----------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    app_env: str
    data_provider: str
    timestamp: datetime


@api_router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    s = get_settings()
    return HealthResponse(
        status="ok",
        app_env=s.app_env,
        data_provider=s.market_data_provider,
        timestamp=datetime.now(UTC),
    )


class SourceStatus(BaseModel):
    source: str
    kind: str
    last_observation: str | None
    rows: int


class DataStatusResponse(BaseModel):
    sources: list[SourceStatus]


@api_router.get("/data-status", response_model=DataStatusResponse)
def data_status() -> DataStatusResponse:
    """Freshness of each cached data source (last cached observation + row count)."""
    out: list[SourceStatus] = []
    fetcher = HistoricalDataFetcher(get_data_provider())
    for ticker in ["SPY", "TLT", "BND", "HYG", "GLD"]:
        try:
            meta = fetcher.cache_meta(ticker)
            out.append(
                SourceStatus(
                    source=ticker,
                    kind="equity",
                    last_observation=meta.end.isoformat() if meta.end else None,
                    rows=meta.rows,
                )
            )
        except Exception:
            out.append(SourceStatus(source=ticker, kind="equity", last_observation=None, rows=0))
    macro = MacroDataFetcher()
    for series_id in SERIES:
        try:
            s = macro.fetch(series_id, date(2020, 1, 1), date.today())
            last = s.index.max().date().isoformat() if not s.empty else None
            out.append(
                SourceStatus(source=series_id, kind="macro", last_observation=last, rows=len(s))
            )
        except Exception:
            out.append(SourceStatus(source=series_id, kind="macro", last_observation=None, rows=0))
    return DataStatusResponse(sources=out)


# --- regime ------------------------------------------------------------------


class KeyDriver(BaseModel):
    feature: str
    z_score: float
    direction: Literal["high", "low"]


class RegimeSnapshotResponse(BaseModel):
    as_of: date
    model: str
    label: str
    posterior: dict[str, float] = Field(..., description="Posterior per regime; sums to 1")
    key_drivers: list[KeyDriver]
    hy_spread_proxy_active: bool


@api_router.get("/regime/current", response_model=RegimeSnapshotResponse)
def regime_current(model: RegimeModel = Query("hmm")) -> RegimeSnapshotResponse:
    try:
        snap = get_analytics_engine().current_regime(model=model)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RegimeSnapshotResponse(
        as_of=snap["as_of"],
        model=snap["model"],
        label=snap["label"],
        posterior=snap["posterior"],
        key_drivers=[KeyDriver(**d) for d in snap["key_drivers"]],
        hy_spread_proxy_active=snap["hy_spread_proxy_active"],
    )


class RegimeHistoryResponse(BaseModel):
    dates: list[str]
    hmm_posteriors: dict[str, list[float]]
    hmm_viterbi: list[str | None]
    baseline_threshold: list[str | None]
    baseline_kmeans: list[str | None]


@api_router.get("/regime/history", response_model=RegimeHistoryResponse)
def regime_history(lookback: int = Query(252, ge=21, le=5000)) -> RegimeHistoryResponse:
    try:
        return RegimeHistoryResponse(**get_analytics_engine().regime_history(lookback))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class SimilarPeriod(BaseModel):
    date: str
    similarity: float
    regime_hmm: str


@api_router.get("/regime/similar-periods", response_model=list[SimilarPeriod])
def regime_similar_periods(k: int = Query(3, ge=1, le=10)) -> list[SimilarPeriod]:
    try:
        return [SimilarPeriod(**p) for p in get_analytics_engine().similar_periods(k)]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class HMMSummaryResponse(BaseModel):
    transition_matrix: dict[str, dict[str, float]]
    emission_means: dict[str, dict[str, float]]
    stationary_distribution: dict[str, float]
    expected_durations: dict[str, float]
    train_start: str
    train_end: str
    n_train_obs: int


@api_router.get("/regime/hmm-summary", response_model=HMMSummaryResponse)
def regime_hmm_summary() -> HMMSummaryResponse:
    try:
        return HMMSummaryResponse(**get_analytics_engine().hmm_summary())
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# --- covariance --------------------------------------------------------------


class CovarianceResponse(BaseModel):
    regime: str
    assets: list[str]
    correlation: list[list[float]]
    n_obs: int
    fell_back: bool


@api_router.get("/covariance/{regime}", response_model=CovarianceResponse)
def covariance(regime: str) -> CovarianceResponse:
    if regime not in {r.value for r in REGIME_ORDER}:
        raise HTTPException(status_code=404, detail=f"unknown regime: {regime}")
    try:
        rc = get_analytics_engine().regime_covariances(COVARIANCE_UNIVERSE)
        corr = rc.correlations()[regime]
        return CovarianceResponse(
            regime=regime,
            assets=rc.assets,
            correlation=corr.round(4).values.tolist(),
            n_obs=rc.n_obs[regime],
            fell_back=rc.fell_back[regime],
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# --- portfolios --------------------------------------------------------------


class HoldingModel(BaseModel):
    ticker: str
    weight: float
    sector: str | None = None
    asset_class: str | None = None


class PortfolioSummaryModel(BaseModel):
    id: str
    name: str
    description: str
    holdings: list[HoldingModel]


class CreatePortfolioRequest(BaseModel):
    name: str
    description: str = ""
    weights: dict[str, float]


class HoldingsRequest(BaseModel):
    weights: dict[str, float]


@api_router.get("/portfolios", response_model=list[PortfolioSummaryModel])
def list_portfolios() -> list[PortfolioSummaryModel]:
    svc = get_portfolio_service()
    return [
        PortfolioSummaryModel(
            id=p.id,
            name=p.name,
            description=p.description,
            holdings=[
                HoldingModel(
                    ticker=h.ticker, weight=h.weight, sector=h.sector, asset_class=h.asset_class
                )
                for h in p.holdings
            ],
        )
        for p in svc.list_portfolios()
    ]


@api_router.post("/portfolios", response_model=PortfolioSummaryModel)
def create_portfolio(req: CreatePortfolioRequest) -> PortfolioSummaryModel:
    if not req.weights:
        raise HTTPException(status_code=422, detail="weights required")
    p = get_portfolio_service().create(req.name, req.description, req.weights)
    return PortfolioSummaryModel(
        id=p.id,
        name=p.name,
        description=p.description,
        holdings=[
            HoldingModel(
                ticker=h.ticker, weight=h.weight, sector=h.sector, asset_class=h.asset_class
            )
            for h in p.holdings
        ],
    )


class FamaFrenchModel(BaseModel):
    alpha: float
    alpha_tstat: float
    beta: dict[str, float]
    tstat: dict[str, float]
    r_squared: float
    n_observations: int


class PortfolioAnalyticsResponse(BaseModel):
    id: str
    name: str
    description: str
    holdings: list[HoldingModel]
    sector_weights: dict[str, float]
    conditional_vol_annual: float
    unconditional_vol_annual: float
    current_regime_posterior: dict[str, float]
    fama_french: FamaFrenchModel | None


@api_router.get("/portfolios/{portfolio_id}", response_model=PortfolioAnalyticsResponse)
def get_portfolio(portfolio_id: str) -> PortfolioAnalyticsResponse:
    svc = get_portfolio_service()
    try:
        data = svc.analytics(portfolio_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return PortfolioAnalyticsResponse(**data)


@api_router.post("/portfolios/{portfolio_id}/holdings", response_model=PortfolioSummaryModel)
def set_holdings(portfolio_id: str, req: HoldingsRequest) -> PortfolioSummaryModel:
    svc = get_portfolio_service()
    try:
        p = svc.set_holdings(portfolio_id, req.weights)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    return PortfolioSummaryModel(
        id=p.id,
        name=p.name,
        description=p.description,
        holdings=[
            HoldingModel(
                ticker=h.ticker, weight=h.weight, sector=h.sector, asset_class=h.asset_class
            )
            for h in p.holdings
        ],
    )


class ConcentrationModel(BaseModel):
    hhi: float
    effective_n: float
    top_1: float
    top_3: float
    top_5: float


class RiskResponse(BaseModel):
    id: str
    var_95_hist: float
    cvar_95_hist: float
    var_99_hist: float
    cvar_99_hist: float
    vol_annual_unconditional: float
    vol_annual_conditional: float
    vol_annual_by_regime: dict[str, float]
    max_drawdown: float
    time_under_water: float
    concentration: ConcentrationModel
    regime_obs: dict[str, int]


@api_router.get("/portfolios/{portfolio_id}/risk", response_model=RiskResponse)
def portfolio_risk(portfolio_id: str) -> RiskResponse:
    svc = get_portfolio_service()
    try:
        data = svc.risk(portfolio_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    data["concentration"] = ConcentrationModel(**data["concentration"])
    return RiskResponse(**data)


class CorrelationResponse(BaseModel):
    assets: list[str]
    unconditional: list[list[float]]
    by_regime: dict[str, list[list[float]]]


@api_router.get("/portfolios/{portfolio_id}/correlations", response_model=CorrelationResponse)
def portfolio_correlations(portfolio_id: str) -> CorrelationResponse:
    svc = get_portfolio_service()
    try:
        return CorrelationResponse(**svc.correlations(portfolio_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class OptimizeRequest(BaseModel):
    portfolio_id: str
    objective: Literal["min_variance", "min_cvar"] = "min_variance"
    risk_preference: Literal["conservative", "balanced", "aggressive"] = "balanced"


class ScenarioModel(BaseModel):
    weights: dict[str, float]
    expected_return_annual: float
    expected_vol_annual: float
    cvar_95_daily: float
    risk_contributions: dict[str, float]
    status: str


class RecommendationModel(BaseModel):
    ticker: str
    direction: str
    from_weight: float
    to_weight: float
    magnitude: float
    rationale: str


class OptimizeResponse(BaseModel):
    id: str
    objective: str
    risk_preference: str
    current_weights: dict[str, float]
    scenarios: dict[str, ScenarioModel]
    recommendations: list[RecommendationModel]


@api_router.post("/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest) -> OptimizeResponse:
    svc = get_portfolio_service()
    try:
        data = svc.optimize(req.portfolio_id, req.objective, req.risk_preference)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    data["scenarios"] = {k: ScenarioModel(**v) for k, v in data["scenarios"].items()}
    data["recommendations"] = [RecommendationModel(**r) for r in data["recommendations"]]
    return OptimizeResponse(**data)


class AlertModel(BaseModel):
    timestamp: str
    condition: str
    regime: str
    detail: str
    severity: str


@api_router.get("/portfolios/{portfolio_id}/rebalancing-alerts", response_model=list[AlertModel])
def rebalancing_alerts(portfolio_id: str) -> list[AlertModel]:
    svc = get_portfolio_service()
    try:
        events = svc.rebalancing_alerts(portfolio_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return [
        AlertModel(
            timestamp=str(e.timestamp),
            condition=e.condition,
            regime=e.regime,
            detail=e.detail,
            severity=e.severity,
        )
        for e in events
    ]


class StrategyBacktestModel(BaseModel):
    metrics: dict[str, float]
    regime_conditional_sharpe: dict[str, float]
    equity_curve: list[float]


class BacktestResponse(BaseModel):
    dates: list[str]
    strategies: dict[str, StrategyBacktestModel]
    regime_overlay: list[str | None]
    notes: list[str]


@api_router.get("/portfolios/{portfolio_id}/backtest", response_model=BacktestResponse)
def portfolio_backtest(portfolio_id: str) -> BacktestResponse:
    # The backtest compares the three reference strategies on a fixed universe;
    # it is the same comparison for any portfolio id (validated to exist).
    try:
        get_portfolio_service().get(portfolio_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="portfolio not found") from exc
    try:
        data = get_backtest_service().result()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    data = dict(data)
    data["strategies"] = {k: StrategyBacktestModel(**v) for k, v in data["strategies"].items()}
    return BacktestResponse(**data)
