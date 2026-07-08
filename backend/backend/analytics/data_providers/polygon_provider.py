"""Polygon.io implementation of the DataProvider interface.

Minimal REST client (no SDK dependency). Activated when MARKET_DATA_PROVIDER=polygon
and POLYGON_API_KEY is set.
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

_BASE = "https://api.polygon.io"


class PolygonProvider(DataProvider):
    name = "polygon"

    def __init__(self) -> None:
        self._key = get_settings().polygon_api_key
        if not self._key:
            raise RuntimeError("POLYGON_API_KEY is not set")

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(DataProviderError),
    )
    def fetch_ohlcv(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        url = f"{_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start.isoformat()}/{end.isoformat()}"
        params: dict[str, str | int | None] = {
            "adjusted": "true",
            "sort": "asc",
            "limit": 50000,
            "apiKey": self._key,
        }
        try:
            resp = httpx.get(url, params=params, timeout=30.0)
        except httpx.HTTPError as exc:
            raise DataProviderError(f"polygon HTTP error for {ticker}: {exc}") from exc

        if resp.status_code == 404:
            raise TickerNotFoundError(ticker)
        if resp.status_code == 429:
            raise DataProviderError("polygon rate limited")
        if not resp.is_success:
            raise DataProviderError(f"polygon {resp.status_code}: {resp.text[:200]}")

        payload = resp.json()
        results = payload.get("results") or []
        if not results:
            return pd.DataFrame(columns=["open", "high", "low", "close", "adj_close", "volume"])

        df = pd.DataFrame(results).rename(
            columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "t": "ts"}
        )
        df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.normalize()
        df = df.set_index("date").sort_index()
        df["adj_close"] = df["close"]  # polygon aggs are split/dividend adjusted when adjusted=true
        return df[["open", "high", "low", "close", "adj_close", "volume"]]

    def ticker_exists(self, ticker: str) -> bool:
        url = f"{_BASE}/v3/reference/tickers/{ticker}"
        try:
            resp = httpx.get(url, params={"apiKey": self._key}, timeout=10.0)
        except httpx.HTTPError:
            return False
        return resp.status_code == 200
