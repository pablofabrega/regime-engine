"""DataProvider interface — the contract every equity/ETF backend must implement.

Callers depend only on this interface. The factory in `factory.py` resolves the
concrete implementation from the MARKET_DATA_PROVIDER env variable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class PriceBar:
    """Single OHLCV bar. Used by providers that stream raw rows before
    DataFrame assembly. Analytics consumers should work on the DataFrame."""

    ticker: str
    ts: date
    open: float
    high: float
    low: float
    close: float
    volume: float


class DataProvider(ABC):
    """Abstract equity/ETF price data provider.

    Implementations:
      - yfinance (dev fallback, free, rate-limited)
      - Polygon.io (primary, paid)
      - Alpaca (alternative primary)

    The provider is responsible only for fetching raw OHLCV. Caching is handled
    one layer up by HistoricalDataFetcher so every implementation gets it free.
    """

    name: str

    @abstractmethod
    def fetch_ohlcv(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Return a daily OHLCV frame indexed by date (tz-naive).

        Columns: open, high, low, close, adj_close, volume.
        Raises:
          TickerNotFoundError — if the provider can confirm the ticker doesn't exist.
          DataProviderError    — transient failures (network, rate limit, parse).
        """

    @abstractmethod
    def ticker_exists(self, ticker: str) -> bool:
        """Lightweight existence check for validation at portfolio load time."""


class DataProviderError(Exception):
    """Base class for all DataProvider failures."""


class TickerNotFoundError(DataProviderError):
    """Raised when the provider confirms the ticker is unknown."""
