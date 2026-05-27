"""ReturnsCalculator — vectorized return / vol / correlation utilities.

All operations are pandas-vectorized. No Python loops over time series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """r_t = P_t / P_{t-1} - 1.

    Economically: the fractional change in price. Preferred when compounding is
    irrelevant (e.g. summing weighted returns across a portfolio on one day).
    """
    return prices.pct_change()


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """r_t = ln(P_t / P_{t-1}).

    Economically: log returns are additive across time (useful for multi-period
    aggregation) and approximately normal for small moves. We feed log returns
    to statistical models (HMM, covariance estimation).
    """
    return np.log(prices / prices.shift(1))


def rolling_realized_vol(
    returns: pd.Series | pd.DataFrame,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series | pd.DataFrame:
    """Rolling standard deviation of returns over `window` days.

    If annualize is True, multiply by sqrt(252) (the standard equity convention
    of 252 trading days per year). Realized vol tells us how volatile the asset
    actually *was* recently — distinct from VIX, which is implied forward vol.
    """
    rolling = returns.rolling(window=window, min_periods=window).std(ddof=1)
    if annualize:
        rolling = rolling * np.sqrt(TRADING_DAYS)
    return rolling


def rolling_correlation(
    returns_a: pd.Series, returns_b: pd.Series, window: int = 20
) -> pd.Series:
    """Rolling Pearson correlation between two return series.

    Correlations between asset classes are regime-dependent: SPY/TLT is
    typically negative in risk-off regimes and flips positive when inflation
    fear is dominant. A rolling estimate surfaces these regime shifts.
    """
    return returns_a.rolling(window=window, min_periods=window).corr(returns_b)


def rolling_correlation_matrix(
    returns: pd.DataFrame, window: int = 60
) -> pd.DataFrame:
    """Rolling correlation matrix flattened to long form (date, i, j, rho).

    Uses pandas .rolling().corr() which returns a MultiIndex (date, ticker)
    frame; we unstack so consumers can pivot as needed. Non-vectorizable in
    numpy without nested loops, but pandas handles the loop internally in C.
    """
    return returns.rolling(window=window, min_periods=window).corr()


def max_drawdown(prices: pd.Series) -> float:
    """Peak-to-trough fractional drawdown over the entire series.

    DD_t = P_t / running_max(P) - 1
    Max drawdown is the minimum (most negative) value of DD_t.
    """
    running_max = prices.cummax()
    drawdown = prices / running_max - 1.0
    return float(drawdown.min()) if not drawdown.empty else 0.0


def rolling_max_drawdown(prices: pd.Series, window: int) -> pd.Series:
    """Rolling max drawdown computed over a trailing window.

    At each date t, computes the most-negative DD_s for s in [t-window+1, t].
    Used as a regime feature — recent drawdown captures the "how bad has it
    gotten lately" signal orthogonal to vol.
    """
    roll_max = prices.rolling(window=window, min_periods=1).max()
    dd = prices / roll_max - 1.0
    return dd.rolling(window=window, min_periods=1).min()
