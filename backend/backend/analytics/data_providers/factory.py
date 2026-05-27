"""Resolve a DataProvider implementation from config.

Kept deliberately thin: config → class → instance, memoized.
"""

from __future__ import annotations

from functools import lru_cache

from backend.analytics.data_providers.base import DataProvider
from backend.config import get_settings


@lru_cache(maxsize=1)
def get_data_provider() -> DataProvider:
    name = get_settings().market_data_provider
    if name == "yfinance":
        from backend.analytics.data_providers.yfinance_provider import YFinanceProvider

        return YFinanceProvider()
    if name == "polygon":
        from backend.analytics.data_providers.polygon_provider import PolygonProvider

        return PolygonProvider()
    if name == "alpaca":
        from backend.analytics.data_providers.alpaca_provider import AlpacaProvider

        return AlpacaProvider()
    raise ValueError(f"Unknown MARKET_DATA_PROVIDER: {name}")
