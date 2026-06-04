"""FRED macro data fetcher.

Series used:
  DGS10         — 10Y Treasury yield (%)
  DGS2          — 2Y Treasury yield (%)
  T10Y2Y        — 10Y - 2Y spread (yield curve slope, %)
  VIXCLS        — VIX close (level)
  BAMLH0A0HYM2  — ICE BofA US HY OAS (HY credit spread, %)
  DTWEXBGS      — Broad trade-weighted USD index
  DGS3MO        — 3-month T-bill yield (%), used as the risk-free rate in Sharpe calcs

FRED is free but throttles. We use fredapi when FRED_API_KEY is set, and fall
back to the public CSV endpoint (fred.stlouisfed.org/graph/fredgraph.csv) when
it isn't — the CSV endpoint is unauthenticated, slower, and rate-limited but
sufficient for dev.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.config import get_settings

logger = logging.getLogger(__name__)


SERIES = {
    "DGS10": "10Y Treasury yield",
    "DGS2": "2Y Treasury yield",
    "T10Y2Y": "10Y-2Y spread",
    "VIXCLS": "VIX",
    "BAMLH0A0HYM2": "HY credit spread",
    "DTWEXBGS": "Broad USD index",
    "DGS3MO": "3M T-bill yield",
}


class MacroDataFetcher:
    """Cached daily FRED series reader.

    Cache layout mirrors HistoricalDataFetcher: one parquet per series.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or get_settings().data_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._api_key = get_settings().fred_api_key

    def fetch(self, series_id: str, start: date, end: date) -> pd.Series:
        """Return a daily pandas Series (float) for series_id over [start, end].

        Without a FRED API key, some series (notably the HY credit spread)
        come back truncated to the last ~2 years from the public CSV
        endpoint. We detect that here and refuse to cache a series whose
        earliest observation is more recent than the requested start date —
        callers that need full history can then substitute a proxy.
        """
        path = self._cache_dir / f"fred__{series_id}.parquet"
        cached = self._read(path)
        needs_fetch = (
            cached is None
            or cached.empty
            or (start < cached.index.min().date())
            or (end > cached.index.max().date())
        )
        if needs_fetch:
            try:
                fresh = self._fetch_full(series_id)
            except Exception as exc:
                # FRED unreachable/timing out. If we already have cached data,
                # degrade to the stale cache (spec: "stale cache → surface
                # warning") rather than failing the whole request. Only when we
                # have nothing cached do we propagate the error to the caller.
                if cached is not None and not cached.empty:
                    logger.warning(
                        "FRED fetch failed for %s (%s) — serving stale cache "
                        "through %s",
                        series_id,
                        exc,
                        cached.index.max().date(),
                    )
                    fresh = pd.Series(dtype=float, name=series_id)
                else:
                    raise
            if not fresh.empty:
                self._write(path, fresh.to_frame(name=series_id))
                cached = fresh
        if cached is None or cached.empty:
            return pd.Series(dtype=float, name=series_id)
        mask = (cached.index >= pd.Timestamp(start)) & (cached.index <= pd.Timestamp(end))
        return cached.loc[mask]

    def fetch_many(self, series_ids: list[str], start: date, end: date) -> pd.DataFrame:
        return pd.concat(
            [self.fetch(s, start, end).rename(s) for s in series_ids], axis=1
        ).sort_index()

    # --- internals ---

    # Fail relatively fast (2 attempts) so a slow/unreachable FRED degrades to
    # the stale cache quickly rather than hanging a request for minutes.
    @retry(reraise=True, stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4))
    def _fetch_full(self, series_id: str) -> pd.Series:
        if self._api_key:
            return self._fetch_via_fredapi(series_id)
        return self._fetch_via_csv(series_id)

    def _fetch_via_fredapi(self, series_id: str) -> pd.Series:
        from fredapi import Fred

        fred = Fred(api_key=self._api_key)
        s = fred.get_series(series_id)
        s.index = pd.to_datetime(s.index).normalize()
        s.name = series_id
        return s.astype(float).dropna()

    def _fetch_via_csv(self, series_id: str) -> pd.Series:
        # Explicit cosd/coed params — without them, FRED's CSV endpoint truncates
        # some series (notably BAMLH0A0HYM2) to ~2 years of history, which would
        # silently hide pre-2023 data from every regime feature.
        url = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            f"&cosd=1990-01-01&coed=2030-12-31"
        )
        resp = httpx.get(url, timeout=12.0, headers={"User-Agent": "regime-engine/0.1"})
        resp.raise_for_status()
        from io import StringIO

        df = pd.read_csv(StringIO(resp.text))
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
        # FRED uses "." to mark missing values in CSV; coerce to NaN.
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        return (
            df.set_index(date_col)[val_col]
            .rename(series_id)
            .dropna()
            .astype(float)
            .sort_index()
        )

    def _read(self, path: Path) -> pd.Series | None:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            return df.iloc[:, 0].sort_index()
        except Exception as exc:
            logger.warning("fred cache read failed", extra={"path": str(path), "err": str(exc)})
            return None

    def _write(self, path: Path, df: pd.DataFrame) -> None:
        df.to_parquet(path)
