"""yfinance implementation of the DataProvider interface.

Dev-friendly and free. Rate-limited, occasionally flaky — we retry transient
failures with exponential backoff via tenacity.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.analytics.data_providers.base import (
    DataProvider,
    DataProviderError,
    TickerNotFoundError,
)

logger = logging.getLogger(__name__)


class YFinanceProvider(DataProvider):
    name = "yfinance"

    def __init__(self) -> None:
        # Imported lazily so the module still imports when yfinance isn't installed
        # (e.g. in a Polygon-only deploy).
        import yfinance as yf  # noqa: F401

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(DataProviderError),
    )
    def fetch_ohlcv(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        import yfinance as yf

        logger.info(
            "yfinance fetch", extra={"ticker": ticker, "start": str(start), "end": str(end)}
        )
        try:
            raw = yf.download(
                ticker,
                start=start.isoformat(),
                end=end.isoformat(),
                progress=False,
                auto_adjust=False,
                actions=False,
                threads=False,
            )
        except Exception as exc:  # network, parse, whatever
            raise DataProviderError(f"yfinance download failed for {ticker}: {exc}") from exc

        if raw is None or raw.empty:
            # yfinance doesn't reliably distinguish "bad ticker" from "no data in window".
            # We check ticker existence separately; here we surface empty as NotFound.
            if not self.ticker_exists(ticker):
                raise TickerNotFoundError(ticker)
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "adj_close", "volume"]
            )

        # yfinance can return a MultiIndex on columns when multiple tickers are fetched
        # (even with a single ticker in some versions). Flatten defensively.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.index.name = "date"
        keep = ["open", "high", "low", "close", "adj_close", "volume"]
        return df[[c for c in keep if c in df.columns]].sort_index()

    def ticker_exists(self, ticker: str) -> bool:
        import yfinance as yf

        try:
            info = yf.Ticker(ticker).fast_info
            # fast_info exposes attributes, not dict-style keys, in current yfinance.
            return bool(getattr(info, "last_price", None) is not None)
        except Exception:
            return False
