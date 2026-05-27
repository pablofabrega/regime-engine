"""Shared pytest fixtures."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.analytics.data_providers.base import DataProvider, TickerNotFoundError


class FakeProvider(DataProvider):
    """In-memory DataProvider for unit tests. Deterministic, no network."""

    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame] | None = None) -> None:
        self.frames = frames or {}
        self.calls: list[tuple[str, date, date]] = []

    def fetch_ohlcv(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((ticker, start, end))
        if ticker not in self.frames:
            raise TickerNotFoundError(ticker)
        df = self.frames[ticker]
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        return df.loc[mask].copy()

    def ticker_exists(self, ticker: str) -> bool:
        return ticker in self.frames


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    return d


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Build a 300-day synthetic OHLCV series for one ticker.

    This is test scaffolding, NOT production data — used only to verify that
    our vectorized return and vol computations behave as documented. The
    project's CLAUDE.md ban on synthetic data applies to the product surface
    (regime detection, backtests). Unit tests legitimately need fixtures.
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start="2020-01-01", periods=300)
    returns = rng.normal(loc=0.0005, scale=0.012, size=300)
    close = 100.0 * np.exp(np.cumsum(returns))
    df = pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.001, 300)),
            "high": close * (1 + np.abs(rng.normal(0, 0.003, 300))),
            "low": close * (1 - np.abs(rng.normal(0, 0.003, 300))),
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1_000_000, 5_000_000, 300).astype(float),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


@pytest.fixture
def fake_provider(sample_ohlcv: pd.DataFrame) -> FakeProvider:
    return FakeProvider(frames={"SPY": sample_ohlcv})
