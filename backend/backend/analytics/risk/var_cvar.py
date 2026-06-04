"""Value-at-Risk and Conditional VaR (expected shortfall) estimators.

All functions operate on a pandas Series of PERIODIC (daily) simple returns
unless noted otherwise.

SIGN CONVENTION (read carefully — used consistently everywhere in this module):
    VaR and CVaR are returned as POSITIVE loss magnitudes at a given confidence
    level. A return of -0.03 is a 3% loss and is reported as VaR = 0.03.

    So ``historical_var(returns, 0.95) == 0.03`` reads as:
        "On the worst 5% of days, the loss meets or exceeds 3%."

    Losses are clipped at 0 — if even the tail of the distribution is positive
    (a portfolio that only ever gained), VaR/CVaR are reported as 0, never
    negative.

Confidence vs. alpha: ``alpha = 1 - confidence`` is the tail probability. At
95% confidence, alpha = 0.05 and we look at the worst 5% of outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical (empirical) Value-at-Risk as a positive loss magnitude.

    FORMULA:
        alpha = 1 - confidence
        VaR   = max(0, -quantile(returns, alpha))

    The alpha-quantile of the return distribution is the return level that only
    the worst alpha fraction of days fall below. Negating it converts that
    (typically negative) return into a positive loss.

    ECONOMICALLY: a distribution-free loss threshold — "with `confidence`
    probability, the one-day loss will not exceed this." It makes no parametric
    assumption, so it captures fat tails and skew actually present in history,
    but it is noisy in the tail when the sample is small.
    """
    r = returns.dropna()
    if r.empty:
        return 0.0
    alpha = 1.0 - confidence
    q = float(np.quantile(r.to_numpy(), alpha))
    return max(0.0, -q)


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Conditional VaR (expected shortfall) as a positive loss.

    FORMULA:
        alpha = 1 - confidence
        cutoff = quantile(returns, alpha)
        CVaR   = max(0, -mean(returns[returns <= cutoff]))

    CVaR averages the returns in the loss tail beyond (at or below) the VaR
    cutoff, then negates to a positive loss.

    ECONOMICALLY: the *average* loss given that we are already in the worst
    alpha fraction of days. Unlike VaR it answers "how bad is bad" — it is a
    coherent risk measure (sub-additive) and rewards diversification, which is
    why we minimize it in the optimizer.
    """
    r = returns.dropna()
    if r.empty:
        return 0.0
    alpha = 1.0 - confidence
    arr = r.to_numpy()
    cutoff = float(np.quantile(arr, alpha))
    tail = arr[arr <= cutoff]
    if tail.size == 0:
        # Degenerate case: no observation at/below the cutoff. Fall back to VaR.
        return max(0.0, -cutoff)
    return max(0.0, -float(tail.mean()))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Gaussian (parametric) Value-at-Risk as a positive loss magnitude.

    FORMULA:
        z_alpha = norm.ppf(1 - confidence)          # negative, e.g. -1.645 at 95%
        VaR     = max(0, -(mu + z_alpha * sigma))
    where mu and sigma are the sample mean and standard deviation of returns.

    ECONOMICALLY: assumes returns are normally distributed and reads the loss
    quantile straight off that fitted bell curve. Cheap and smooth, but it
    UNDERSTATES tail risk for the fat-tailed, left-skewed returns typical of
    equities — real crashes live further out than a normal distribution allows.
    """
    r = returns.dropna()
    if r.empty:
        return 0.0
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    z_alpha = float(norm.ppf(1.0 - confidence))
    return max(0.0, -(mu + z_alpha * sigma))


def parametric_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Gaussian (parametric) Conditional VaR / expected shortfall, positive loss.

    FORMULA:
        alpha   = 1 - confidence
        z_alpha = norm.ppf(alpha)                       # negative at high conf
        ES       = -(mu - sigma * pdf(z_alpha) / alpha)
        CVaR     = max(0, ES)
    where pdf is the standard-normal density. The term pdf(z_alpha)/alpha is the
    mean of the standard normal conditioned on being below z_alpha.

    ECONOMICALLY: the expected loss in the tail under the normality assumption.
    Like parametric VaR, it inherits the thin-tail bias of the Gaussian model
    and so tends to be optimistic in genuine crises versus the historical CVaR.
    """
    r = returns.dropna()
    if r.empty:
        return 0.0
    alpha = 1.0 - confidence
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    z_alpha = float(norm.ppf(alpha))
    es = -(mu - sigma * float(norm.pdf(z_alpha)) / alpha)
    return max(0.0, es)


def rolling_historical_var(
    returns: pd.Series, window: int = 252, confidence: float = 0.95
) -> pd.Series:
    """Rolling historical VaR over a trailing `window` of returns.

    Uses ``min_periods == window`` so the estimate is NaN until a full window of
    observations is available — this prevents lookahead/short-window bias. Each
    point uses only data up to and including that date.

    ECONOMICALLY: tracks how the empirical tail-loss threshold evolves through
    time, rising in stressed regimes and easing in calm ones.
    """
    alpha = 1.0 - confidence

    def _var(window_vals: np.ndarray) -> float:
        q = float(np.quantile(window_vals, alpha))
        return max(0.0, -q)

    return returns.rolling(window=window, min_periods=window).apply(_var, raw=True)


def rolling_historical_cvar(
    returns: pd.Series, window: int = 252, confidence: float = 0.95
) -> pd.Series:
    """Rolling historical CVaR (expected shortfall) over a trailing `window`.

    Uses ``min_periods == window`` (no lookahead). At each date, averages the
    returns at or below the alpha-quantile of the trailing window and negates to
    a positive loss.

    ECONOMICALLY: the time series of "average loss on a bad day", which widens
    sharply entering crisis regimes — a more tail-sensitive companion to rolling
    VaR.
    """
    alpha = 1.0 - confidence

    def _cvar(window_vals: np.ndarray) -> float:
        cutoff = float(np.quantile(window_vals, alpha))
        tail = window_vals[window_vals <= cutoff]
        if tail.size == 0:
            return max(0.0, -cutoff)
        return max(0.0, -float(tail.mean()))

    return returns.rolling(window=window, min_periods=window).apply(_cvar, raw=True)


def portfolio_var_parametric(
    weights: np.ndarray,
    cov: np.ndarray,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> float:
    """Parametric portfolio VaR from a (daily) covariance matrix, positive loss.

    FORMULA:
        sigma_p = sqrt(w' Σ w)                  # one-day portfolio volatility
        sigma_h = sigma_p * sqrt(horizon_days)   # sqrt-time scaling to horizon
        z_alpha = norm.ppf(1 - confidence)       # negative, e.g. -1.645 at 95%
        VaR     = max(0, -z_alpha * sigma_h) = |z_alpha| * sigma_h

    The portfolio mean return over the horizon is ASSUMED ZERO (a standard
    short-horizon convention; over one day the drift is negligible relative to
    volatility). Σ is a daily covariance matrix; sqrt-time scaling assumes
    i.i.d. returns.

    ECONOMICALLY: links portfolio construction (weights) to a forward loss
    estimate. Feeding it the regime-blended covariance from Module 4 yields a
    regime-conditional VaR that rises automatically as crisis posterior climbs.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    sigma = np.asarray(cov, dtype=float)
    variance = float(w @ sigma @ w)
    variance = max(0.0, variance)  # guard tiny negative from numerical error
    sigma_p = np.sqrt(variance) * np.sqrt(horizon_days)
    z_alpha = float(norm.ppf(1.0 - confidence))
    return max(0.0, -z_alpha * sigma_p)


@dataclass(frozen=True)
class RiskSnapshot:
    """Immutable bundle of headline tail-risk metrics (positive loss magnitudes).

    Fields are one-day historical VaR/CVaR at the 95% and 99% confidence levels.
    """

    var_95: float
    cvar_95: float
    var_99: float
    cvar_99: float


def risk_snapshot(returns: pd.Series) -> RiskSnapshot:
    """Compute a :class:`RiskSnapshot` of historical VaR/CVaR at 95% and 99%.

    Convenience wrapper that runs the empirical estimators once each so callers
    (e.g. the /risk endpoint) get a single typed object instead of loose floats.
    """
    return RiskSnapshot(
        var_95=historical_var(returns, 0.95),
        cvar_95=historical_cvar(returns, 0.95),
        var_99=historical_var(returns, 0.99),
        cvar_99=historical_cvar(returns, 0.99),
    )
