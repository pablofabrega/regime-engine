"""Feature engineering pipeline for regime detection.

Every feature in this module satisfies two requirements:
  1. No lookahead — each value at time t uses only data available at time t.
     Rolling windows with `min_periods == window` enforce this. Expanding
     z-scores would leak future information and are explicitly forbidden.
  2. Z-score normalized on a 252-day rolling window (one trading year) so the
     regime model sees stationary-ish inputs instead of raw levels that drift
     with market structure.

Features produced (columns on the output DataFrame):
  vol_20d_z           SPY 20-day realized volatility (annualized) z-score
  vix_z               VIX level z-score (FRED VIXCLS)
  momentum_20d_z      SPY 20-day momentum (price / 20d SMA - 1) z-score
  yield_curve_z       10Y-2Y spread z-score (FRED T10Y2Y)
  hy_spread_z         HY credit spread z-score (FRED BAMLH0A0HYM2)
  spy_tlt_corr_z      20-day rolling SPY/TLT correlation z-score
  drawdown_63d_z      SPY 63-day max drawdown z-score
  vix_level_z         Sentiment proxy (VIX z-score, used when VXV unavailable)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from backend.analytics.data_providers.cache import HistoricalDataFetcher
from backend.analytics.data_providers.macro import MacroDataFetcher
from backend.analytics.data_providers.returns import (
    log_returns,
    rolling_correlation,
    rolling_max_drawdown,
    rolling_realized_vol,
)

logger = logging.getLogger(__name__)

ZSCORE_WINDOW = 252  # one trading year, no lookahead
FEATURE_COLUMNS = [
    "vol_20d_z",
    "vix_z",
    "momentum_20d_z",
    "yield_curve_z",
    "hy_spread_z",
    "spy_tlt_corr_z",
    "drawdown_63d_z",
    "vix_level_z",
]


@dataclass
class FeatureInputs:
    """Raw series the pipeline needs. Assembled by the FeatureBuilder from
    the data provider and FRED — kept explicit so tests can inject fixtures."""

    spy_close: pd.Series  # adjusted close
    tlt_close: pd.Series  # adjusted close
    vix: pd.Series  # FRED VIXCLS
    t10y2y: pd.Series  # FRED T10Y2Y (10Y-2Y spread, %)
    hy_spread: pd.Series  # FRED BAMLH0A0HYM2 (HY OAS, %)


def rolling_zscore(s: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
    """Rolling z-score: (x_t - mean_w(x)) / std_w(x), using only past `window` points.

    We set min_periods = window to avoid partial-window leakage (an expanding
    mean would use the entire history available, effectively leaking future
    information relative to what the model would have seen in real time during
    the early burn-in period).
    """
    mean = s.rolling(window=window, min_periods=window).mean()
    std = s.rolling(window=window, min_periods=window).std(ddof=1)
    z = (s - mean) / std
    return z.replace([np.inf, -np.inf], np.nan)


# --- individual feature builders (each with an economic docstring) -----------


def feature_vol_20d(spy_close: pd.Series) -> pd.Series:
    """SPY 20-day annualized realized volatility.

    Economic meaning: how volatile SPY has been over the last month. Rises in
    stress regimes (2008, 2020, 2022 bear) and declines in trending risk-on
    markets. Critical input because vol clusters — high vol today is the
    single best same-day predictor of high vol tomorrow."""
    r = log_returns(spy_close)
    return rolling_realized_vol(r, window=20, annualize=True)


def feature_vix(vix: pd.Series) -> pd.Series:
    """VIX close (FRED VIXCLS).

    Economic meaning: market-implied 30-day SPX volatility. A forward-looking
    complement to realized vol — when VIX spikes above realized vol, dealers
    are demanding a premium for risk, which historically precedes regime
    transitions."""
    return vix


def feature_momentum_20d(spy_close: pd.Series) -> pd.Series:
    """SPY 20-day momentum: price / 20-day SMA - 1.

    Economic meaning: recent trend strength. Positive = price above its
    1-month average (risk-on tailwind), negative = below (distribution /
    selloff). Orthogonal to vol — you can have calm uptrends or calm
    downtrends."""
    sma = spy_close.rolling(window=20, min_periods=20).mean()
    return spy_close / sma - 1.0


def feature_yield_curve(t10y2y: pd.Series) -> pd.Series:
    """10Y-2Y Treasury spread (FRED T10Y2Y).

    Economic meaning: the shape of the front of the Treasury curve. Inverted
    (negative) spreads have preceded every US recession since 1970; flattening
    signals late-cycle conditions even before equity markets react."""
    return t10y2y


def feature_hy_spread(hy: pd.Series) -> pd.Series:
    """High-yield credit spread (FRED BAMLH0A0HYM2).

    Economic meaning: compensation demanded over Treasuries for sub-IG credit.
    Credit markets tend to crack before equities — widening HY spreads while
    SPX is still up is a classic late-cycle warning."""
    return hy


def feature_spy_tlt_correlation(spy_close: pd.Series, tlt_close: pd.Series) -> pd.Series:
    """20-day rolling correlation between SPY and TLT returns.

    Economic meaning: the equity-bond relationship. Typically negative
    (diversifying) in deflationary risk-off regimes where investors flee
    stocks for Treasuries; flips positive in inflation-driven selloffs (2022)
    when both asset classes sell off together. Regime-revealing on its own."""
    spy_r = log_returns(spy_close)
    tlt_r = log_returns(tlt_close)
    common = spy_r.index.intersection(tlt_r.index)
    return rolling_correlation(spy_r.loc[common], tlt_r.loc[common], window=20)


def feature_drawdown_63d(spy_close: pd.Series) -> pd.Series:
    """SPY 63-day (one quarter) max drawdown.

    Economic meaning: how bad has the recent peak-to-trough been. Orthogonal
    to vol — a steady grind down can produce a 10% drawdown with only modest
    daily vol, and our threshold baseline uses drawdown as a necessary
    (alongside vol) condition for crisis classification."""
    return rolling_max_drawdown(spy_close, window=63)


# --- pipeline orchestration -------------------------------------------------


def build_features(inputs: FeatureInputs) -> pd.DataFrame:
    """Compute raw features, z-score them, and return the assembled matrix.

    Raw features are joined on a daily business-day index. Missing values in
    FRED series (some series don't update on Fed holidays, yields publish at
    different times) are forward-filled within a short window — capped at 5
    business days so a long data outage surfaces as NaN instead of being
    silently patched.
    """
    raw = pd.DataFrame(
        {
            "vol_20d": feature_vol_20d(inputs.spy_close),
            "vix": feature_vix(inputs.vix),
            "momentum_20d": feature_momentum_20d(inputs.spy_close),
            "yield_curve": feature_yield_curve(inputs.t10y2y),
            "hy_spread": feature_hy_spread(inputs.hy_spread),
            "spy_tlt_corr": feature_spy_tlt_correlation(inputs.spy_close, inputs.tlt_close),
            "drawdown_63d": feature_drawdown_63d(inputs.spy_close),
        }
    ).sort_index()

    # Align on SPY's trading calendar; ffill short macro gaps only.
    raw = raw.ffill(limit=5)

    z = pd.DataFrame(
        {
            "vol_20d_z": rolling_zscore(raw["vol_20d"]),
            "vix_z": rolling_zscore(raw["vix"]),
            "momentum_20d_z": rolling_zscore(raw["momentum_20d"]),
            "yield_curve_z": rolling_zscore(raw["yield_curve"]),
            "hy_spread_z": rolling_zscore(raw["hy_spread"]),
            "spy_tlt_corr_z": rolling_zscore(raw["spy_tlt_corr"]),
            "drawdown_63d_z": rolling_zscore(raw["drawdown_63d"]),
            # VXV proxy: we just surface VIX z-score again under a separate name
            # so downstream code can reference a dedicated sentiment feature.
            "vix_level_z": rolling_zscore(raw["vix"]),
        }
    )

    # Also return the raw (un-normalized) features for UI tooltips and debugging.
    raw_renamed = raw.add_suffix("_raw")
    return z.join(raw_renamed, how="left")


class FeatureBuilder:
    """Convenience wrapper that wires the data fetchers into build_features.

    Usage:
        fb = FeatureBuilder()
        features = fb.build(start=date(2000, 1, 1), end=date.today())
    """

    def __init__(
        self,
        prices: HistoricalDataFetcher | None = None,
        macro: MacroDataFetcher | None = None,
    ) -> None:
        # Lazy import to avoid circular deps on test collection.
        from backend.analytics.data_providers import get_data_provider

        self._prices = prices or HistoricalDataFetcher(get_data_provider())
        self._macro = macro or MacroDataFetcher()

    def build(self, start: date, end: date) -> pd.DataFrame:
        # We need extra history pre-start to warm up the 252-day z-score window.
        fetch_start = date(start.year - 2, start.month, start.day)
        spy = self._prices.fetch("SPY", fetch_start, end)
        tlt = self._prices.fetch("TLT", fetch_start, end)
        if spy.empty or tlt.empty:
            raise RuntimeError("SPY or TLT history unavailable — cannot build features")

        macro = self._macro.fetch_many(["VIXCLS", "T10Y2Y", "BAMLH0A0HYM2"], fetch_start, end)

        hy = macro["BAMLH0A0HYM2"]
        # Detect the FRED-CSV truncation case: if FRED's response starts later
        # than we need, fall back to the ETF-derived proxy so features remain
        # populated on pre-2023 dates. We log loudly so the UI can surface this.
        hy_nonnan = hy.dropna()
        needs_proxy = hy_nonnan.empty or (
            hy_nonnan.index.min() > pd.Timestamp(fetch_start) + pd.Timedelta(days=90)
        )
        if needs_proxy:
            from backend.analytics.data_providers.proxies import hy_spread_proxy

            logger.warning(
                "FRED HY spread series truncated or missing — substituting ETF-based proxy. "
                "Set FRED_API_KEY for full history."
            )
            proxy = hy_spread_proxy(self._prices, fetch_start, end)
            # Overlay proxy on any real FRED values where both exist; proxy elsewhere.
            hy = proxy.combine_first(hy).rename("BAMLH0A0HYM2")

        inputs = FeatureInputs(
            spy_close=spy["adj_close"],
            tlt_close=tlt["adj_close"],
            vix=macro["VIXCLS"],
            t10y2y=macro["T10Y2Y"],
            hy_spread=hy,
        )
        features = build_features(inputs)
        window = (features.index >= pd.Timestamp(start)) & (features.index <= pd.Timestamp(end))
        return features.loc[window]
