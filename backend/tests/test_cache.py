"""Tests for HistoricalDataFetcher cache behavior."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from backend.analytics.data_providers.cache import HistoricalDataFetcher


def test_cache_miss_then_hit(fake_provider, cache_dir: Path) -> None:
    fetcher = HistoricalDataFetcher(provider=fake_provider, cache_dir=cache_dir)

    start, end = date(2020, 2, 1), date(2020, 6, 1)
    df1 = fetcher.fetch("SPY", start, end)
    assert not df1.empty
    assert len(fake_provider.calls) == 1

    # Second call with same window: no new provider call.
    df2 = fetcher.fetch("SPY", start, end)
    pd.testing.assert_frame_equal(df1, df2)
    assert len(fake_provider.calls) == 1


def test_cache_extension_only_fetches_missing_tail(fake_provider, cache_dir: Path) -> None:
    fetcher = HistoricalDataFetcher(provider=fake_provider, cache_dir=cache_dir)
    fetcher.fetch("SPY", date(2020, 2, 1), date(2020, 4, 1))
    assert len(fake_provider.calls) == 1

    # Extend forward — must NOT refetch the whole window.
    fetcher.fetch("SPY", date(2020, 2, 1), date(2020, 6, 1))
    assert len(fake_provider.calls) == 2
    last_start, last_end = fake_provider.calls[-1][1], fake_provider.calls[-1][2]
    # Only the tail should be requested.
    assert last_start > date(2020, 4, 1)
    assert last_end == date(2020, 6, 1)


def test_unknown_ticker_returns_empty(fake_provider, cache_dir: Path) -> None:
    fetcher = HistoricalDataFetcher(provider=fake_provider, cache_dir=cache_dir)
    df = fetcher.fetch("DOESNOTEXIST", date(2020, 1, 1), date(2020, 2, 1))
    assert df.empty
    # But the call still ran; subsequent calls will still attempt because the cache
    # was never populated. That's intentional for now — we don't cache negative lookups.


def test_cache_meta(fake_provider, cache_dir: Path) -> None:
    fetcher = HistoricalDataFetcher(provider=fake_provider, cache_dir=cache_dir)
    fetcher.fetch("SPY", date(2020, 2, 1), date(2020, 3, 1))
    meta = fetcher.cache_meta("SPY")
    assert meta.rows > 0
    assert meta.start is not None
    assert meta.end is not None
