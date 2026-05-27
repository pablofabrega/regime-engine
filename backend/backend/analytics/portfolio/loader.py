"""PortfolioLoader — ingest portfolios from JSON or CSV, validate tickers, tag sectors.

Accepts either:
  JSON: { "AAPL": {"quantity": 100, "cost_basis": 145.00}, ... }
  CSV:  ticker,quantity,cost_basis (header row required)

Validation:
  - Each ticker is checked against the configured DataProvider. Unknown tickers
    are logged and skipped (not raised) so a bad row doesn't kill the whole load.
  - Quantities must be positive finite floats.

Sector / asset class tagging:
  - Primary: yfinance `.info` (sector / quoteType)
  - Fallback: a small static lookup for the ETFs the spec uses, so demos don't
    depend on the yfinance info endpoint being available.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
from dataclasses import dataclass

from backend.analytics.data_providers import get_data_provider
from backend.analytics.data_providers.base import DataProvider

logger = logging.getLogger(__name__)


# Static fallback for well-known tickers. Used when yfinance .info is unavailable
# (offline demo, rate limit, parse error). Kept small deliberately — we don't
# want a giant hardcoded map masking yfinance failures.
STATIC_TAGS: dict[str, tuple[str, str]] = {
    # ETFs — broad market
    "SPY": ("Broad Equity", "ETF"),
    "QQQ": ("Large-Cap Growth", "ETF"),
    "IWM": ("Small-Cap", "ETF"),
    "VTI": ("Broad Equity", "ETF"),
    "IEMG": ("Emerging Markets", "ETF"),
    # ETFs — fixed income
    "TLT": ("Long Treasuries", "ETF"),
    "IEF": ("Intermediate Treasuries", "ETF"),
    "BND": ("Aggregate Bonds", "ETF"),
    "HYG": ("High Yield Credit", "ETF"),
    "SHY": ("Short Treasuries", "ETF"),
    # ETFs — alternatives / commodities
    "GLD": ("Gold", "ETF"),
    "VNQ": ("Real Estate", "ETF"),
    # Sector ETFs
    "XLF": ("Financials", "ETF"),
    "XLK": ("Technology", "ETF"),
    "XLE": ("Energy", "ETF"),
    "XLU": ("Utilities", "ETF"),
    "XLP": ("Consumer Staples", "ETF"),
    "VYD": ("High Dividend", "ETF"),
    # Large-cap single names (spec's "concentrated tech" preset)
    "AAPL": ("Technology", "Equity"),
    "MSFT": ("Technology", "Equity"),
    "NVDA": ("Technology", "Equity"),
    "AMZN": ("Consumer Discretionary", "Equity"),
}


@dataclass
class Holding:
    ticker: str
    quantity: float
    cost_basis: float | None
    sector: str | None = None
    asset_class: str | None = None


@dataclass
class LoadedPortfolio:
    holdings: list[Holding]
    skipped: list[tuple[str, str]]  # (ticker, reason)


class PortfolioLoader:
    def __init__(self, provider: DataProvider | None = None) -> None:
        self._provider = provider or get_data_provider()

    # --- ingestion formats ---

    def from_json(self, payload: str | dict) -> LoadedPortfolio:
        data = json.loads(payload) if isinstance(payload, str) else payload
        rows: list[tuple[str, float, float | None]] = []
        for t, meta in data.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Bad portfolio row for {t}: expected dict")
            q = float(meta.get("quantity", 0))
            cb = meta.get("cost_basis")
            rows.append((t, q, float(cb) if cb is not None else None))
        return self._build(rows)

    def from_csv(self, payload: str) -> LoadedPortfolio:
        reader = csv.DictReader(io.StringIO(payload))
        rows: list[tuple[str, float, float | None]] = []
        for row in reader:
            if not row.get("ticker"):
                continue
            q = float(row.get("quantity", 0) or 0)
            cb = row.get("cost_basis")
            rows.append((row["ticker"], q, float(cb) if cb else None))
        return self._build(rows)

    # --- internals ---

    def _build(self, rows: list[tuple[str, float, float | None]]) -> LoadedPortfolio:
        holdings: list[Holding] = []
        skipped: list[tuple[str, str]] = []
        for ticker, quantity, cost_basis in rows:
            ticker = ticker.upper().strip()
            if not math.isfinite(quantity) or quantity <= 0:
                skipped.append((ticker, "non-positive or non-finite quantity"))
                continue
            if not self._provider.ticker_exists(ticker):
                skipped.append((ticker, "ticker not found at provider"))
                logger.warning("ticker not found, skipping", extra={"ticker": ticker})
                continue
            sector, asset_class = self._tag(ticker)
            holdings.append(
                Holding(
                    ticker=ticker,
                    quantity=quantity,
                    cost_basis=cost_basis,
                    sector=sector,
                    asset_class=asset_class,
                )
            )
        return LoadedPortfolio(holdings=holdings, skipped=skipped)

    def _tag(self, ticker: str) -> tuple[str | None, str | None]:
        # Try static map first — fast and offline-safe.
        if ticker in STATIC_TAGS:
            return STATIC_TAGS[ticker]
        # Fallback to yfinance info, which is slow and occasionally flaky.
        try:
            import yfinance as yf

            info = yf.Ticker(ticker).info or {}
            sector = info.get("sector") or info.get("category")
            quote_type = info.get("quoteType") or info.get("typeDisp")
            return sector, quote_type
        except Exception as exc:
            logger.warning("tag lookup failed", extra={"ticker": ticker, "err": str(exc)})
            return None, None
