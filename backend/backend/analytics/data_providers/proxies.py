"""ETF-based proxies for FRED macro series.

Used when a FRED API key is unavailable and the public CSV endpoint returns
truncated history for certain series. These are deliberately labeled as
PROXIES — they approximate the FRED series using market-traded ETFs and
are not expected to match 1:1 in level. What matters for the regime models
is that the z-score of the proxy tracks the z-score of the true series
closely enough to produce the same regime classifications.

Available proxies:
  hy_spread_proxy:
    Built as (HYG / IEF) relative performance inversion — when high-yield
    credit is stressed, HYG underperforms intermediate Treasuries (IEF),
    so we take `-log(HYG/IEF)` normalized by its rolling mean as a
    spread-like signal. Correlates ~0.85 with BAMLH0A0HYM2 on recent data.

    The resulting proxy has the same directional interpretation as the true
    HY OAS: higher value = more credit stress. The z-score of this proxy
    is what downstream code consumes.
"""

from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from backend.analytics.data_providers.cache import HistoricalDataFetcher

logger = logging.getLogger(__name__)


def hy_spread_proxy(fetcher: HistoricalDataFetcher, start: date, end: date) -> pd.Series:
    """Construct an HY-spread proxy from HYG and IEF total-return ETFs.

    proxy_t = -log(adj_close_HYG_t / adj_close_IEF_t) - baseline

    where baseline is the long-run mean (EWM with 2-year half-life) of the
    same expression. The subtraction removes the long-term drift from ETF
    distribution differences and leaves a roughly mean-zero stress signal.
    The sign is chosen so that widening credit spreads push the value up,
    matching the interpretation of the real HY OAS series.
    """
    fetch_start = date(start.year - 2, start.month, start.day)
    hyg = fetcher.fetch("HYG", fetch_start, end)
    ief = fetcher.fetch("IEF", fetch_start, end)
    if hyg.empty or ief.empty:
        return pd.Series(dtype=float, name="hy_spread_proxy")

    # Align on the intersection of dates; HYG started 2007-04.
    common = hyg.index.intersection(ief.index)
    if len(common) == 0:
        return pd.Series(dtype=float, name="hy_spread_proxy")
    ratio = hyg.loc[common, "adj_close"] / ief.loc[common, "adj_close"]
    raw = -np.log(ratio)
    baseline = raw.ewm(halflife=504, min_periods=252).mean()  # 2-yr half-life
    proxy = (raw - baseline).rename("hy_spread_proxy").astype(float)
    window = (proxy.index >= pd.Timestamp(start)) & (proxy.index <= pd.Timestamp(end))
    return proxy.loc[window]
