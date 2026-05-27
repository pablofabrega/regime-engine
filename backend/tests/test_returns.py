"""Tests for ReturnsCalculator (vectorized return / vol / drawdown)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.analytics.data_providers.returns import (
    TRADING_DAYS,
    log_returns,
    max_drawdown,
    rolling_correlation,
    rolling_max_drawdown,
    rolling_realized_vol,
    simple_returns,
)


def test_simple_returns_matches_pct_change(sample_ohlcv: pd.DataFrame) -> None:
    r = simple_returns(sample_ohlcv["close"])
    assert pd.isna(r.iloc[0])  # first row has no prior price
    manual = sample_ohlcv["close"].iloc[1] / sample_ohlcv["close"].iloc[0] - 1
    assert r.iloc[1] == pytest.approx(manual, rel=1e-12)


def test_log_returns_are_consistent_with_simple(sample_ohlcv: pd.DataFrame) -> None:
    """For small moves, log(1+r) ≈ r."""
    r_simple = simple_returns(sample_ohlcv["close"]).dropna()
    r_log = log_returns(sample_ohlcv["close"]).dropna()
    # Both series align on the same index.
    pd.testing.assert_index_equal(r_simple.index, r_log.index)
    # log(1+x) and x agree to first order for small x — max abs diff should be tiny.
    assert (r_log - np.log1p(r_simple)).abs().max() < 1e-12


def test_rolling_realized_vol_annualized(sample_ohlcv: pd.DataFrame) -> None:
    r = log_returns(sample_ohlcv["close"])
    vol = rolling_realized_vol(r, window=20, annualize=True)
    # First 19 rows must be NaN; 20th is the first valid row.
    assert vol.iloc[:19].isna().all()
    assert not np.isnan(vol.iloc[20])

    # Compare the annualization factor explicitly.
    vol_raw = rolling_realized_vol(r, window=20, annualize=False)
    ratio = (vol / vol_raw).dropna()
    assert np.allclose(ratio, np.sqrt(TRADING_DAYS))


def test_rolling_correlation_bounded(sample_ohlcv: pd.DataFrame) -> None:
    r = log_returns(sample_ohlcv["close"])
    corr_self = rolling_correlation(r, r, window=20).dropna()
    # Correlation of a series with itself is identically 1.
    assert np.allclose(corr_self, 1.0, atol=1e-10)


def test_max_drawdown_is_non_positive(sample_ohlcv: pd.DataFrame) -> None:
    mdd = max_drawdown(sample_ohlcv["close"])
    assert mdd <= 0.0
    assert mdd >= -1.0


def test_max_drawdown_known_values() -> None:
    """Hand-computed drawdown on a tiny series."""
    prices = pd.Series([100, 110, 90, 95, 80, 120], name="p")
    # Running max: 100, 110, 110, 110, 110, 120
    # Drawdowns: 0, 0, -18.18%, -13.64%, -27.27%, 0
    assert abs(max_drawdown(prices) - (80 / 110 - 1)) < 1e-12


def test_rolling_max_drawdown_monotone_recovery() -> None:
    prices = pd.Series([100, 90, 80, 120, 130])
    dd = rolling_max_drawdown(prices, window=5)
    assert dd.iloc[2] <= dd.iloc[0]  # trough makes drawdown worse
    assert dd.iloc[-1] <= 0
