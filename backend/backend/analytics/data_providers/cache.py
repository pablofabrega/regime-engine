"""Parquet cache for historical OHLCV.

Keyed by (provider, ticker). Each ticker is stored in a single parquet file
indexed by date, paired with a sidecar `.meta.json` that tracks the union of
*requested* windows (not just the dates where data exists — weekends and
holidays sit between trading days, and we don't want to re-fetch every time
a caller asks for a Saturday).

Cache hit: the requested window is inside the previously-requested window →
read a slice of the parquet and return.
Cache miss: fetch only the missing tails, append, update meta.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from backend.analytics.data_providers.base import DataProvider, TickerNotFoundError
from backend.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class CacheMeta:
    ticker: str
    start: date | None
    end: date | None
    rows: int


class HistoricalDataFetcher:
    """Cache-aware fetcher for daily OHLCV.

    Cache hit: read a slice of the parquet and return.
    Cache miss: fetch the missing window, append to parquet, return slice.
    Ticker not found: log a warning, return an empty frame, surface to caller.
    """

    def __init__(self, provider: DataProvider, cache_dir: Path | None = None) -> None:
        self._provider = provider
        self._cache_dir = cache_dir or get_settings().data_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    # --- public API ---

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Return OHLCV for [start, end]. End is inclusive (pandas-style slice)."""
        ticker = ticker.upper()
        path = self._path(ticker)
        meta_path = self._meta_path(ticker)
        cached = self._read(path)
        requested = self._read_meta(meta_path)

        missing_windows = self._missing_windows(requested, start, end)
        for fetch_start, fetch_end in missing_windows:
            try:
                fresh = self._provider.fetch_ohlcv(ticker, fetch_start, fetch_end)
            except TickerNotFoundError:
                logger.warning("ticker not found, skipping", extra={"ticker": ticker})
                return pd.DataFrame(
                    columns=["open", "high", "low", "close", "adj_close", "volume"]
                )
            if not fresh.empty:
                cached = self._merge(cached, fresh)
                self._write(path, cached)
            requested = self._extend_requested(requested, fetch_start, fetch_end)
            self._write_meta(meta_path, requested)

        if cached is None or cached.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "adj_close", "volume"])

        mask = (cached.index >= pd.Timestamp(start)) & (cached.index <= pd.Timestamp(end))
        out = cached.loc[mask].copy()
        out.index.freq = None  # ensure deterministic metadata across cache round-trips
        return out

    def fetch_many(
        self, tickers: list[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        return {t: self.fetch(t, start, end) for t in tickers}

    def cache_meta(self, ticker: str) -> CacheMeta:
        ticker = ticker.upper()
        df = self._read(self._path(ticker))
        if df is None or df.empty:
            return CacheMeta(ticker=ticker, start=None, end=None, rows=0)
        return CacheMeta(
            ticker=ticker,
            start=df.index.min().date(),
            end=df.index.max().date(),
            rows=len(df),
        )

    # --- internals ---

    def _path(self, ticker: str) -> Path:
        return self._cache_dir / f"{self._provider.name}__{ticker}.parquet"

    def _meta_path(self, ticker: str) -> Path:
        return self._cache_dir / f"{self._provider.name}__{ticker}.meta.json"

    def _read(self, path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            df.index.freq = None
            return df.sort_index()
        except Exception as exc:
            logger.warning(
                "cache read failed, ignoring", extra={"path": str(path), "err": str(exc)}
            )
            return None

    def _write(self, path: Path, df: pd.DataFrame) -> None:
        df.to_parquet(path)

    def _read_meta(self, path: Path) -> tuple[date, date] | None:
        if not path.exists():
            return None
        try:
            blob = json.loads(path.read_text())
            return date.fromisoformat(blob["start"]), date.fromisoformat(blob["end"])
        except Exception:
            return None

    def _write_meta(self, path: Path, window: tuple[date, date] | None) -> None:
        if window is None:
            return
        path.write_text(json.dumps({"start": window[0].isoformat(), "end": window[1].isoformat()}))

    def _extend_requested(
        self, requested: tuple[date, date] | None, start: date, end: date
    ) -> tuple[date, date]:
        if requested is None:
            return start, end
        return min(requested[0], start), max(requested[1], end)

    def _merge(self, cached: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
        if cached is None or cached.empty:
            return fresh.sort_index()
        combined = pd.concat([cached, fresh])
        # Keep the later write on conflict (fresh is preferred because it reflects the latest
        # split/dividend adjustments from the provider).
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined.sort_index()

    def _missing_windows(
        self, requested: tuple[date, date] | None, start: date, end: date
    ) -> list[tuple[date, date]]:
        """Compute the windows we still need to fetch, given prior requests.

        We track *requested* windows (not merely the dates where data exists)
        so that weekend/holiday boundaries don't trigger spurious re-fetches.
        If we've already asked the provider about [r0, r1], we trust that
        nothing new will appear within that window on a later call.
        """
        if requested is None:
            return [(start, end)]
        r0, r1 = requested
        windows: list[tuple[date, date]] = []
        if start < r0:
            windows.append((start, r0 - timedelta(days=1)))
        if end > r1:
            windows.append((r1 + timedelta(days=1), end))
        return windows
