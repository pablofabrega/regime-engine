"""PortfolioService — portfolio CRUD plus regime-aware analytics, risk, and
optimization, all wired to the shared :class:`AnalyticsEngine`.

Persistence note: for a friction-free demo this store is in-memory and seeded
with the four preset portfolios, so the app runs with no database. The
SQLAlchemy models and the Alembic migration under ``backend/models`` are the
production persistence path (Postgres via docker-compose); swapping this
dict-backed store for a DB-backed repository is a drop-in change behind the same
method surface.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.analytics.allocation.optimizer import OptimizerConstraints, PortfolioOptimizer
from backend.analytics.allocation.rebalancing import (
    RebalancingMonitor,
    TriggerEvent,
    build_recommendations,
)
from backend.analytics.portfolio.fama_french import fit_fama_french
from backend.analytics.portfolio.loader import STATIC_TAGS
from backend.analytics.portfolio.presets import PRESETS
from backend.analytics.regimes.labels import REGIME_ORDER, Regime
from backend.analytics.risk.concentration import concentration_ratio
from backend.analytics.risk.covariance import annualized_vol, cov_to_corr
from backend.analytics.risk.var_cvar import historical_cvar, historical_var
from backend.services.analytics_engine import AnalyticsEngine, get_analytics_engine

logger = logging.getLogger(__name__)


@dataclass
class PortfolioHolding:
    ticker: str
    weight: float
    sector: str | None = None
    asset_class: str | None = None


@dataclass
class Portfolio:
    id: str
    name: str
    description: str
    holdings: list[PortfolioHolding] = field(default_factory=list)

    @property
    def weights(self) -> dict[str, float]:
        return {h.ticker: h.weight for h in self.holdings}


# Candidate diversifiers the optimizer may ADD to a portfolio (with 0% current
# weight) to reduce risk — long Treasuries, gold, aggregate bonds. Including them
# in the optimization universe is what lets the engine recommend "add GLD" or
# "increase TLT", and it keeps the sector cap feasible for concentrated single-
# sector portfolios that otherwise could not satisfy the 50%-per-sector limit.
OPTIMIZER_DIVERSIFIERS = ["TLT", "GLD", "BND"]


def _tag(ticker: str) -> tuple[str, str]:
    sector, asset_class = STATIC_TAGS.get(ticker, ("Unknown", "Unknown"))
    return sector, asset_class


class PortfolioService:
    def __init__(self, engine: AnalyticsEngine | None = None) -> None:
        self._engine = engine or get_analytics_engine()
        self._store: dict[str, Portfolio] = {}
        self._seed_presets()

    # --- CRUD ---------------------------------------------------------------

    def _seed_presets(self) -> None:
        for preset in PRESETS:
            holdings = [
                PortfolioHolding(ticker=t, weight=w, sector=_tag(t)[0], asset_class=_tag(t)[1])
                for t, w in preset.weights.items()
            ]
            self._store[preset.key] = Portfolio(
                id=preset.key, name=preset.name, description=preset.description, holdings=holdings
            )

    def list_portfolios(self) -> list[Portfolio]:
        return list(self._store.values())

    def get(self, portfolio_id: str) -> Portfolio:
        if portfolio_id not in self._store:
            raise KeyError(portfolio_id)
        return self._store[portfolio_id]

    def create(self, name: str, description: str, weights: dict[str, float]) -> Portfolio:
        total = sum(weights.values()) or 1.0
        holdings = [
            PortfolioHolding(
                ticker=t.upper(),
                weight=w / total,
                sector=_tag(t.upper())[0],
                asset_class=_tag(t.upper())[1],
            )
            for t, w in weights.items()
        ]
        pid = uuid.uuid4().hex[:12]
        p = Portfolio(id=pid, name=name, description=description, holdings=holdings)
        self._store[pid] = p
        return p

    def set_holdings(self, portfolio_id: str, weights: dict[str, float]) -> Portfolio:
        p = self.get(portfolio_id)
        total = sum(weights.values()) or 1.0
        p.holdings = [
            PortfolioHolding(
                ticker=t.upper(),
                weight=w / total,
                sector=_tag(t.upper())[0],
                asset_class=_tag(t.upper())[1],
            )
            for t, w in weights.items()
        ]
        return p

    # --- shared helpers -----------------------------------------------------

    def _portfolio_returns(self, p: Portfolio) -> pd.Series:
        """Daily return series of the portfolio held at fixed current weights."""
        tickers = [h.ticker for h in p.holdings]
        returns = self._engine.asset_returns(tickers)
        w = pd.Series(p.weights).reindex(returns.columns).fillna(0.0)
        w = w / w.sum() if w.sum() else w
        return (returns * w).sum(axis=1).rename("portfolio_return")

    def _weight_vector(self, p: Portfolio, assets: list[str]) -> np.ndarray:
        w = pd.Series(p.weights).reindex(assets).fillna(0.0)
        return (w / w.sum()).values if w.sum() else w.values

    # --- analytics ----------------------------------------------------------

    def analytics(self, portfolio_id: str) -> dict:
        p = self.get(portfolio_id)
        sector_weights: dict[str, float] = {}
        for h in p.holdings:
            sec = h.sector or "Unknown"
            sector_weights[sec] = sector_weights.get(sec, 0.0) + h.weight

        rc = self._engine.regime_covariances([h.ticker for h in p.holdings])
        assets = rc.assets
        w = self._weight_vector(p, assets)
        posterior = self._engine.current_posterior("hmm")
        from backend.analytics.risk.covariance import blend_covariance

        blended = blend_covariance(rc.by_regime, posterior)
        cond_vol = annualized_vol(w, blended)
        uncond_vol = annualized_vol(w, rc.unconditional)

        # Fama-French factor exposures on the portfolio return series.
        ff = None
        try:
            ff = fit_fama_french(self._portfolio_returns(p).dropna())
        except Exception as exc:
            logger.warning("FF regression failed for %s: %s", portfolio_id, exc)

        return {
            "id": p.id,
            "name": p.name,
            "description": p.description,
            "holdings": [
                {
                    "ticker": h.ticker,
                    "weight": h.weight,
                    "sector": h.sector,
                    "asset_class": h.asset_class,
                }
                for h in p.holdings
            ],
            "sector_weights": sector_weights,
            "conditional_vol_annual": cond_vol,
            "unconditional_vol_annual": uncond_vol,
            "current_regime_posterior": posterior,
            "fama_french": None
            if ff is None
            else {
                "alpha": ff.alpha,
                "alpha_tstat": ff.alpha_tstat,
                "beta": ff.beta,
                "tstat": ff.tstat,
                "r_squared": ff.r_squared,
                "n_observations": ff.n_observations,
            },
        }

    # --- risk ---------------------------------------------------------------

    def risk(self, portfolio_id: str) -> dict:
        p = self.get(portfolio_id)
        rets = self._portfolio_returns(p).dropna()
        rc = self._engine.regime_covariances([h.ticker for h in p.holdings])
        assets = rc.assets
        w = self._weight_vector(p, assets)
        posterior = self._engine.current_posterior("hmm")
        from backend.analytics.risk.covariance import blend_covariance

        blended = blend_covariance(rc.by_regime, posterior)
        conc = concentration_ratio(np.array([h.weight for h in p.holdings]))
        # drawdown of the buy-and-hold equity curve at fixed weights
        equity = (1.0 + rets).cumprod()
        from backend.analytics.risk.drawdown import max_drawdown, time_under_water

        return {
            "id": p.id,
            "var_95_hist": historical_var(rets, 0.95),
            "cvar_95_hist": historical_cvar(rets, 0.95),
            "var_99_hist": historical_var(rets, 0.99),
            "cvar_99_hist": historical_cvar(rets, 0.99),
            "vol_annual_unconditional": annualized_vol(w, rc.unconditional),
            "vol_annual_conditional": annualized_vol(w, blended),
            "vol_annual_by_regime": {
                r.value: annualized_vol(w, rc.by_regime[r.value]) for r in REGIME_ORDER
            },
            "max_drawdown": max_drawdown(equity),
            "time_under_water": time_under_water(equity),
            "concentration": conc,
            "regime_obs": rc.n_obs,
        }

    # --- covariance / correlation for UI ------------------------------------

    def correlations(self, portfolio_id: str) -> dict:
        p = self.get(portfolio_id)
        rc = self._engine.regime_covariances([h.ticker for h in p.holdings])
        corrs = rc.correlations()
        return {
            "assets": rc.assets,
            "unconditional": cov_to_corr(rc.unconditional).round(4).values.tolist(),
            "by_regime": {r.value: corrs[r.value].round(4).values.tolist() for r in REGIME_ORDER},
        }

    # --- optimization + recommendations -------------------------------------

    def optimize(self, portfolio_id: str, objective: str, risk_preference: str) -> dict:
        p = self.get(portfolio_id)
        # Optimize over the holdings PLUS candidate diversifiers, so the engine
        # can recommend adding defensive positions and the sector cap is feasible.
        universe = sorted({h.ticker for h in p.holdings} | set(OPTIMIZER_DIVERSIFIERS))
        rc = self._engine.regime_covariances(universe)
        assets = rc.assets
        sectors = {t: _tag(t)[0] for t in assets}
        # max single-asset cap must be feasible for small universes.
        cap = max(0.30, 1.0 / max(len(assets) - 1, 1))
        opt = PortfolioOptimizer(
            assets, sectors=sectors, constraints=OptimizerConstraints(max_weight=cap)
        )
        returns = self._engine.asset_returns(assets)
        posterior = self._engine.current_posterior("hmm")
        from backend.analytics.risk.covariance import blend_covariance

        scenarios = {
            "risk_on": rc.by_regime[Regime.RISK_ON.value],
            "crisis": rc.by_regime[Regime.CRISIS.value],
            "blended": blend_covariance(rc.by_regime, posterior),
        }
        results = {}
        for scen_name, cov in scenarios.items():
            if objective == "min_cvar":
                # CVaR uses scenario returns; for pure regimes, slice by Viterbi.
                scen_returns = self._regime_scenarios(returns, scen_name)
                res = opt.optimize(
                    "min_cvar", scenarios=scen_returns, cov=cov, risk_preference=risk_preference
                )
            else:
                res = opt.optimize("min_variance", cov=cov, risk_preference=risk_preference)
            results[scen_name] = res

        current = {h.ticker: h.weight for h in p.holdings}
        # Recommendations are anchored on the BLENDED (current-regime) solution.
        blended_res = results["blended"]
        corr_blended = cov_to_corr(scenarios["blended"])
        current_snap = self._engine.current_regime("hmm")
        feature_z = {d["feature"]: d["z_score"] for d in current_snap["key_drivers"]}
        current_label = current_snap["label"]
        recs = build_recommendations(
            current,
            blended_res.weights,
            regime=current_label,
            risk_contributions=blended_res.risk_contributions,
            feature_z=feature_z,
            correlations=corr_blended,
        )
        return {
            "id": p.id,
            "objective": objective,
            "risk_preference": risk_preference,
            "current_weights": current,
            "scenarios": {
                name: {
                    "weights": res.weights,
                    "expected_return_annual": res.expected_return_annual,
                    "expected_vol_annual": res.expected_vol_annual,
                    "cvar_95_daily": res.cvar_95_daily,
                    "risk_contributions": res.risk_contributions,
                    "status": res.status,
                }
                for name, res in results.items()
            },
            "recommendations": [
                {
                    "ticker": r.ticker,
                    "direction": r.direction,
                    "from_weight": r.from_weight,
                    "to_weight": r.to_weight,
                    "magnitude": r.magnitude,
                    "rationale": r.rationale,
                }
                for r in recs
            ],
        }

    def _regime_scenarios(self, returns: pd.DataFrame, scen_name: str) -> pd.DataFrame:
        if scen_name == "blended":
            return returns.dropna(how="any")
        b = self._engine.bundle()
        label = "risk_on" if scen_name == "risk_on" else "crisis"
        mask = (b.hmm_viterbi.reindex(returns.index) == label).values
        sub = returns.loc[mask].dropna(how="any")
        return sub if len(sub) > 30 else returns.dropna(how="any")

    # --- rebalancing alerts -------------------------------------------------

    def rebalancing_alerts(self, portfolio_id: str, cvar_limit: float = 0.03) -> list[TriggerEvent]:
        p = self.get(portfolio_id)
        rets = self._portfolio_returns(p).dropna()
        asset_returns = self._engine.asset_returns([h.ticker for h in p.holdings])
        b = self._engine.bundle()
        post_now = self._engine.current_posterior("hmm")
        # prior-month posterior for the transition check
        filt = b.hmm_filtered.dropna()
        prev_idx = filt.index[-21] if len(filt) > 21 else filt.index[0]
        post_prev = {r.value: float(filt.loc[prev_idx, r.value]) for r in REGIME_ORDER}
        label = self._engine.current_regime("hmm")["label"]
        ts = filt.index[-1]
        monitor = RebalancingMonitor(cvar_limit=cvar_limit)
        return monitor.evaluate(
            ts,
            label,
            posterior_prev=post_prev,
            posterior_now=post_now,
            portfolio_returns=rets,
            asset_returns=asset_returns,
        )


_service: PortfolioService | None = None


def get_portfolio_service() -> PortfolioService:
    global _service
    if _service is None:
        _service = PortfolioService()
    return _service
