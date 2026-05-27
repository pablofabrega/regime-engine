"""PortfolioAnalytics — per-portfolio metrics.

Phase 1 scope:
  - market value, weights, sector weights
  - portfolio daily return series
  - Fama-French 3-factor decomposition

Regime-conditional vol lands at phase 2, after Module 4's covariance estimator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from backend.analytics.data_providers.cache import HistoricalDataFetcher
from backend.analytics.data_providers.returns import simple_returns
from backend.analytics.portfolio.fama_french import FactorFitResult, fit_fama_french
from backend.analytics.portfolio.loader import Holding

logger = logging.getLogger(__name__)


@dataclass
class HoldingWithPrice:
    holding: Holding
    last_price: float
    market_value: float
    weight: float


@dataclass
class PortfolioSnapshot:
    as_of: date
    total_value: float
    holdings: list[HoldingWithPrice]
    sector_weights: dict[str, float]
    asset_class_weights: dict[str, float]


class PortfolioAnalytics:
    def __init__(self, fetcher: HistoricalDataFetcher) -> None:
        self._fetcher = fetcher

    # --- instantaneous snapshot ---

    def snapshot(self, holdings: list[Holding], as_of: date) -> PortfolioSnapshot:
        start = date(as_of.year - 1, as_of.month, as_of.day)
        priced: list[HoldingWithPrice] = []
        total = 0.0
        for h in holdings:
            df = self._fetcher.fetch(h.ticker, start, as_of)
            if df.empty:
                logger.warning("no price for holding, skipping", extra={"ticker": h.ticker})
                continue
            last = float(df["adj_close"].iloc[-1])
            mv = last * h.quantity
            total += mv
            priced.append(HoldingWithPrice(holding=h, last_price=last, market_value=mv, weight=0.0))

        if total == 0:
            weights = [0.0] * len(priced)
        else:
            weights = [p.market_value / total for p in priced]

        for p, w in zip(priced, weights, strict=True):
            p.weight = w

        sector_weights: dict[str, float] = {}
        ac_weights: dict[str, float] = {}
        for p in priced:
            sec = p.holding.sector or "Unknown"
            ac = p.holding.asset_class or "Unknown"
            sector_weights[sec] = sector_weights.get(sec, 0.0) + p.weight
            ac_weights[ac] = ac_weights.get(ac, 0.0) + p.weight

        return PortfolioSnapshot(
            as_of=as_of,
            total_value=total,
            holdings=priced,
            sector_weights=sector_weights,
            asset_class_weights=ac_weights,
        )

    # --- return history ---

    def daily_returns(
        self, holdings: list[Holding], start: date, end: date
    ) -> pd.Series:
        """Portfolio-level daily simple returns.

        Weights are recomputed at each date as (quantity * price) / total_value,
        which matches how a buy-and-hold portfolio actually evolves. Holdings
        with no price on a given date are excluded for that date (the portfolio
        weight is renormalized over holdings with prices).
        """
        frames: list[pd.Series] = []
        quantities: dict[str, float] = {}
        for h in holdings:
            df = self._fetcher.fetch(h.ticker, start, end)
            if df.empty:
                continue
            frames.append(df["adj_close"].rename(h.ticker))
            quantities[h.ticker] = h.quantity

        if not frames:
            return pd.Series(dtype=float, name="portfolio_return")

        prices = pd.concat(frames, axis=1).sort_index()
        mv = prices.multiply(pd.Series(quantities), axis=1)
        weights = mv.div(mv.sum(axis=1), axis=0).fillna(0.0)

        asset_returns = simple_returns(prices)
        # At each date, portfolio return = sum(w_i * r_i). Use prior-day weights so
        # today's return reflects yesterday's portfolio composition (no lookahead).
        port = (asset_returns * weights.shift(1)).sum(axis=1)
        return port.rename("portfolio_return")

    # --- Fama-French ---

    def fama_french(
        self, holdings: list[Holding], start: date, end: date
    ) -> FactorFitResult:
        """Run the Fama-French 3-factor regression on the portfolio's daily returns."""
        r = self.daily_returns(holdings, start, end).dropna()
        if r.empty:
            raise RuntimeError("no portfolio return history — cannot run regression")
        return fit_fama_french(r)
