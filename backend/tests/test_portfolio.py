"""Tests for portfolio loading and return computation."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backend.analytics.data_providers.cache import HistoricalDataFetcher
from backend.analytics.portfolio.analytics import PortfolioAnalytics
from backend.analytics.portfolio.loader import Holding, PortfolioLoader


def test_load_from_json_validates_and_tags(fake_provider, sample_ohlcv):
    # Fake provider only knows SPY. Unknown tickers should be skipped with reason.
    loader = PortfolioLoader(provider=fake_provider)
    payload = json.dumps({"SPY": {"quantity": 10, "cost_basis": 400}, "DOES_NOT_EXIST": {"quantity": 5}})
    loaded = loader.from_json(payload)
    assert len(loaded.holdings) == 1
    assert loaded.holdings[0].ticker == "SPY"
    assert loaded.holdings[0].sector == "Broad Equity"
    assert len(loaded.skipped) == 1
    assert loaded.skipped[0][0] == "DOES_NOT_EXIST"


def test_load_from_csv_parses_rows(fake_provider):
    loader = PortfolioLoader(provider=fake_provider)
    csv_payload = "ticker,quantity,cost_basis\nSPY,5,400\n"
    loaded = loader.from_csv(csv_payload)
    assert len(loaded.holdings) == 1
    assert loaded.holdings[0].quantity == 5.0


def test_load_skips_bad_quantity(fake_provider):
    loader = PortfolioLoader(provider=fake_provider)
    payload = {"SPY": {"quantity": -10}}
    loaded = loader.from_json(payload)
    assert len(loaded.holdings) == 0
    assert len(loaded.skipped) == 1
    assert "non-positive" in loaded.skipped[0][1]


def test_daily_returns_are_no_lookahead(fake_provider, sample_ohlcv, tmp_path):
    """Portfolio return at time t must use weights as of t-1.

    Build a single-holding portfolio; its return series must equal the underlying
    asset's simple returns after the first NaN (first row has no prior weight).
    """
    fetcher = HistoricalDataFetcher(provider=fake_provider, cache_dir=tmp_path)
    analytics = PortfolioAnalytics(fetcher=fetcher)
    holdings = [Holding(ticker="SPY", quantity=10, cost_basis=None, sector="ETF", asset_class="Equity")]
    start = sample_ohlcv.index.min().date()
    end = sample_ohlcv.index.max().date()
    r = analytics.daily_returns(holdings, start, end)
    # First row — weight is NaN (no prior day), so portfolio return is 0 after sum-aggregation on NaN.
    # Second row onward — equal the underlying returns.
    asset_r = sample_ohlcv["adj_close"].pct_change()
    # skip first two rows to avoid the weight-lag NaN
    aligned = r.iloc[2:20]
    expected = asset_r.iloc[2:20]
    np.testing.assert_allclose(aligned.values, expected.values, rtol=1e-10)
