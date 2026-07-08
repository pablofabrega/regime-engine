"""Statistical significance and cost adjustments for the backtest (Module 7).

A single out-of-sample equity curve is one draw from a distribution. Reporting
that the regime-aware strategy has a lower Sharpe than static 60/40 is only
meaningful if that gap is larger than sampling noise, and only actionable if it
survives trading costs. This module supplies both checks so the backtest page
can state them honestly rather than presenting point estimates as fact.

Three tools
-----------
1. Sharpe-difference test (Jobson-Korkie 1981, Memmel 2003 correction):
   an asymptotic z-test for H0: Sharpe_a - Sharpe_b = 0 on two return series
   over the same period, accounting for the correlation between them.

2. Circular block bootstrap (Politis-Romano 1992) confidence interval for a
   strategy's annualized Sharpe: resamples contiguous blocks so serial
   dependence (volatility clustering) is preserved, unlike an i.i.d. bootstrap
   that would understate the interval.

3. A linear transaction-cost adjustment and the break-even cost between two
   strategies, so a reader can see how much of any edge survives turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


@dataclass
class SharpeDiffResult:
    """Result of a Jobson-Korkie-Memmel Sharpe-difference test.

    Sharpe values are annualized for display; the z-statistic and p-value come
    from the per-period test. ``p_value`` is two-sided.
    """

    sharpe_a: float
    sharpe_b: float
    diff_annualized: float
    z_stat: float
    p_value: float
    n_obs: int


def _excess_frame(ret_a: pd.Series, ret_b: pd.Series, rf_daily: pd.Series) -> pd.DataFrame:
    """Align two return series and a daily risk-free rate; return excess returns.

    Rows with any missing value are dropped so the two series are compared over
    an identical, fully-populated window.
    """
    df = pd.concat({"a": ret_a, "b": ret_b, "rf": rf_daily.reindex(ret_a.index)}, axis=1)
    df["rf"] = df["rf"].ffill().fillna(0.0)
    df = df.dropna(subset=["a", "b"])
    return pd.DataFrame({"a": df["a"] - df["rf"], "b": df["b"] - df["rf"]})


def sharpe_difference_test(
    ret_a: pd.Series, ret_b: pd.Series, rf_daily: pd.Series
) -> SharpeDiffResult:
    """Test whether two strategies' Sharpe ratios differ beyond sampling noise.

    Uses the Jobson-Korkie (1981) statistic with the Memmel (2003) variance
    correction. For per-period Sharpe ratios Sh_a, Sh_b with correlation rho
    over n observations, the asymptotic variance of the difference is

        Var(Sh_a - Sh_b) = (1/n) * [ 2(1 - rho)
                                     + 0.5 * (Sh_a^2 + Sh_b^2 - 2 Sh_a Sh_b rho^2) ]

    and z = (Sh_a - Sh_b) / sqrt(Var) is asymptotically standard normal under
    the null. Sharpe here uses excess returns (mean / std). The reported
    Sharpe values and difference are annualized by sqrt(252); the test itself
    is scale-free in that factor.
    """
    ex = _excess_frame(ret_a, ret_b, rf_daily)
    n = len(ex)
    if n < 30:
        raise ValueError(f"need >= 30 aligned observations for the test, got {n}")
    ea, eb = ex["a"], ex["b"]
    sd_a, sd_b = ea.std(ddof=1), eb.std(ddof=1)
    if sd_a <= 0 or sd_b <= 0:
        raise ValueError("a return series has zero variance; Sharpe is undefined")
    sh_a = float(ea.mean() / sd_a)
    sh_b = float(eb.mean() / sd_b)
    rho = float(np.corrcoef(ea.values, eb.values)[0, 1])
    var = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sh_a**2 + sh_b**2 - 2.0 * sh_a * sh_b * rho**2))
    ann = np.sqrt(TRADING_DAYS)
    if var <= 0:
        # Degenerate only when the two series are effectively identical
        # (correlation 1, equal Sharpe): report no evidence of a difference.
        z, p = (0.0, 1.0) if abs(sh_a - sh_b) < 1e-12 else (float("nan"), float("nan"))
        return SharpeDiffResult(sh_a * ann, sh_b * ann, (sh_a - sh_b) * ann, z, p, n)
    z = (sh_a - sh_b) / np.sqrt(var)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return SharpeDiffResult(
        sharpe_a=sh_a * ann,
        sharpe_b=sh_b * ann,
        diff_annualized=(sh_a - sh_b) * ann,
        z_stat=float(z),
        p_value=p,
        n_obs=n,
    )


@dataclass
class SharpeCI:
    """Bootstrap confidence interval for an annualized Sharpe ratio."""

    point: float
    low: float
    high: float
    conf: float
    n_boot: int


def block_bootstrap_sharpe_ci(
    returns: pd.Series,
    rf_daily: pd.Series,
    block_size: int = 21,
    n_boot: int = 2000,
    seed: int = 7,
    conf: float = 0.95,
) -> SharpeCI:
    """Circular-block-bootstrap CI for a strategy's annualized Sharpe.

    Resamples contiguous blocks of ``block_size`` days (wrapping around the end
    of the sample, per Politis-Romano) and recomputes the annualized Sharpe on
    each synthetic path. Blocks preserve the short-horizon autocorrelation of
    returns, so the interval is not artificially tight the way an i.i.d.
    bootstrap would be. The default 21-day block is roughly one trading month.
    """
    rf = rf_daily.reindex(returns.index).ffill().fillna(0.0)
    e = (returns - rf).dropna().values
    n = e.size
    if n < block_size * 2:
        raise ValueError(f"series too short ({n}) for block size {block_size}")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    # (n_boot, n_blocks) random block starts, expanded to contiguous indices.
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, n_blocks * block_size)[:, :n]
    samples = e[idx]
    means = samples.mean(axis=1)
    sds = samples.std(axis=1, ddof=1)
    ann = np.sqrt(TRADING_DAYS)
    sharpes = np.where(sds > 0, means / sds * ann, np.nan)
    sharpes = sharpes[np.isfinite(sharpes)]
    alpha = (1.0 - conf) / 2.0
    lo, hi = np.percentile(sharpes, [100 * alpha, 100 * (1.0 - alpha)])
    point_sd = e.std(ddof=1)
    point = float(e.mean() / point_sd * ann) if point_sd > 0 else float("nan")
    return SharpeCI(point=point, low=float(lo), high=float(hi), conf=conf, n_boot=int(sharpes.size))


def net_annualized_return(
    gross_ann_return: float, annualized_turnover: float, cost_bps: float
) -> float:
    """Gross annualized return minus a linear turnover cost.

    ``annualized_turnover`` is the sum of absolute weight changes per year (both
    buy and sell legs, as produced by the simulator). ``cost_bps`` is charged on
    each unit of that turnover, so the annual drag is
    ``cost_bps / 10000 * annualized_turnover``. This is the standard first-order
    cost model; it ignores market impact and the compounding of the drag.
    """
    return gross_ann_return - (cost_bps / 1e4) * annualized_turnover


def breakeven_cost_bps(
    gross_ann_return_a: float,
    gross_ann_return_b: float,
    annualized_turnover_a: float,
    annualized_turnover_b: float,
) -> float:
    """Cost (bps per unit turnover) at which A's net return equals B's.

    Solving ``net_a(cost) == net_b(cost)`` for cost gives

        cost_bps = (gross_a - gross_b) / (turnover_a - turnover_b) * 10000.

    Returns NaN when A does not trade more than B (the break-even is then
    undefined or favours A at every cost).
    """
    dturn = annualized_turnover_a - annualized_turnover_b
    if dturn <= 0:
        return float("nan")
    return (gross_ann_return_a - gross_ann_return_b) / dturn * 1e4
