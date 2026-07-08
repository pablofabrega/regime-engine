"""Alpaca market data implementation of the DataProvider interface.

Uses the data.alpaca.markets v2 REST API (no SDK). Activated when
MARKET_DATA_PROVIDER=alpaca with both ALPACA_API_KEY and ALPACA_API_SECRET.
"""

from __future__ import annotations

import logging
from datetime import date

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.analytics.data_providers.base import (
    DataProvider,
    DataProviderError,
    TickerNotFoundError,
)
from backend.config import get_settings

logger = logging.getLogger(__name__)

_BASE = "https://data.alpaca.markets/v2"


class AlpacaProvider(DataProvider):
    name = "alpaca"

    def __init__(self) -> None:
        s = get_settings()
        if not s.alpaca_api_key or not s.alpaca_api_secret:
            raise RuntimeError("ALPACA_API_KEY / ALPACA_API_SECRET not set")
        self._headers = {
            "APCA-API-KEY-ID": s.alpaca_api_key,
            "APCA-API-SECRET-KEY": s.alpaca_api_secret,
        }

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(DataProviderError),
    )
    def fetch_ohlcv(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        url = f"{_BASE}/stocks/{ticker}/bars"
        params: dict[str, str | int] = {
            "timeframe": "1Day",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "adjustment": "all",
            "limit": 10000,
        }
        try:
            resp = httpx.get(url, params=params, headers=self._headers, timeout=30.0)
        except httpx.HTTPError as exc:
            raise DataProviderError(f"alpaca HTTP error for {ticker}: {exc}") from exc

        if resp.status_code == 404:
            raise TickerNotFoundError(ticker)
        if resp.status_code == 429:
            raise DataProviderError("alpaca rate limited")
        if not resp.is_success:
            raise DataProviderError(f"alpaca {resp.status_code}: {resp.text[:200]}")

        bars = resp.json().get("bars") or []
        if not bars:
            return pd.DataFrame(columns=["open", "high", "low", "close", "adj_close", "volume"])

        df = pd.DataFrame(bars).rename(
            columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "t": "ts"}
        )
        df["date"] = pd.to_datetime(df["ts"]).dt.tz_convert(None).dt.normalize()
        df = df.set_index("date").sort_index()
        df["adj_close"] = df["close"]  # adjustment=all applied server-side
        return df[["open", "high", "low", "close", "adj_close", "volume"]]

    def ticker_exists(self, ticker: str) -> bool:
        url = f"{_BASE}/stocks/{ticker}/bars/latest"
        try:
            resp = httpx.get(url, headers=self._headers, timeout=10.0)
        except httpx.HTTPError:
            return False
        return resp.status_code == 200
