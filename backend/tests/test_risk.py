"""Tests for Module 12 risk analytics: VaR/CVaR, drawdown, concentration.

Known-value, hand-computed checks where possible; property checks (CVaR >= VaR,
drawdowns <= 0, time-under-water in [0, 1]) otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from backend.analytics.risk.concentration import (
    concentration_ratio,
    effective_number_of_holdings,
    herfindahl_index,
    top_n_weight,
)
from backend.analytics.risk.drawdown import (
    drawdown_series,
    drawdown_table,
    max_drawdown,
    max_drawdown_recovery_days,
    time_under_water,
)
from backend.analytics.risk.var_cvar import (
    RiskSnapshot,
    historical_cvar,
    historical_var,
    parametric_cvar,
    parametric_var,
    portfolio_var_parametric,
    risk_snapshot,
    rolling_historical_cvar,
    rolling_historical_var,
)

# ---------------------------------------------------------------------------
# var_cvar.py
# ---------------------------------------------------------------------------


def _explicit_returns() -> pd.Series:
    """20 explicit daily returns: ten -1%..-10% losses and ten +1%..+10% gains."""
    losses = [-0.10, -0.09, -0.08, -0.07, -0.06, -0.05, -0.04, -0.03, -0.02, -0.01]
    gains = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    return pd.Series(losses + gains, name="r")


def test_historical_var_hand_computed() -> None:
    """95% VaR on a 20-element series.

    alpha = 0.05. numpy's default (linear) quantile of the sorted returns at
    p=0.05 over indices 0..19 lands at position 0.05*19 = 0.95, i.e. between the
    sorted values -0.10 (idx 0) and -0.09 (idx 1):
        q = -0.10 + 0.95 * (-0.09 - -0.10) = -0.0905
    VaR = -q = 0.0905.
    """
    r = _explicit_returns()
    expected_q = -0.10 + 0.95 * (-0.09 - (-0.10))
    assert historical_var(r, 0.95) == pytest.approx(-expected_q, rel=1e-12)


def test_historical_cvar_hand_computed() -> None:
    """95% CVaR: mean of returns at or below the alpha-quantile cutoff.

    cutoff = quantile(r, 0.05) = -0.0905. Only -0.10 is <= -0.0905, so the tail
    mean is -0.10 and CVaR = 0.10.
    """
    r = _explicit_returns()
    assert historical_cvar(r, 0.95) == pytest.approx(0.10, rel=1e-12)


def test_cvar_at_least_var() -> None:
    """CVaR (tail mean) is always >= VaR (tail cutoff) — same sign convention."""
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0003, 0.012, 1000))
    for conf in (0.90, 0.95, 0.99):
        assert historical_cvar(r, conf) >= historical_var(r, conf) - 1e-12


def test_parametric_var_normal_approx() -> None:
    """For N(0, sigma) returns, parametric 95% VaR ≈ 1.645 * sigma."""
    sigma = 0.02
    rng = np.random.default_rng(123)
    r = pd.Series(rng.normal(0.0, sigma, 200_000))
    z = abs(float(norm.ppf(0.05)))  # ≈ 1.645
    assert parametric_var(r, 0.95) == pytest.approx(z * sigma, rel=0.02)


def test_parametric_cvar_at_least_var() -> None:
    """Gaussian expected shortfall >= Gaussian VaR for the same distribution."""
    rng = np.random.default_rng(99)
    r = pd.Series(rng.normal(0.0005, 0.015, 50_000))
    assert parametric_cvar(r, 0.95) >= parametric_var(r, 0.95)


def test_var_clipped_at_zero_for_all_gains() -> None:
    """A return series with no losses reports zero VaR/CVaR, never negative."""
    r = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05])
    assert historical_var(r, 0.95) == 0.0
    assert historical_cvar(r, 0.95) == 0.0


def test_empty_returns_are_zero() -> None:
    empty = pd.Series([], dtype=float)
    assert historical_var(empty) == 0.0
    assert historical_cvar(empty) == 0.0
    assert parametric_var(empty) == 0.0
    assert parametric_cvar(empty) == 0.0


def test_rolling_var_no_lookahead() -> None:
    """min_periods == window: first window-1 entries are NaN, then valid."""
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0, 0.01, 500))
    window = 252
    rv = rolling_historical_var(r, window=window, confidence=0.95)
    rc = rolling_historical_cvar(r, window=window, confidence=0.95)
    assert rv.iloc[: window - 1].isna().all()
    assert not np.isnan(rv.iloc[window - 1])
    assert rc.iloc[: window - 1].isna().all()
    assert not np.isnan(rc.iloc[window - 1])
    # Rolling value at the final point matches the windowed batch computation.
    tail = r.iloc[-window:]
    assert rv.iloc[-1] == pytest.approx(historical_var(tail, 0.95), rel=1e-9)
    assert rc.iloc[-1] == pytest.approx(historical_cvar(tail, 0.95), rel=1e-9)


def test_portfolio_var_parametric_diagonal() -> None:
    """Two uncorrelated assets, equal weight, equal daily vol sigma.

    sigma_p = sqrt(0.5^2 * sigma^2 + 0.5^2 * sigma^2) = sigma / sqrt(2).
    VaR(95%) = 1.645 * sigma_p.
    """
    sigma = 0.02
    cov = np.array([[sigma**2, 0.0], [0.0, sigma**2]])
    w = np.array([0.5, 0.5])
    sigma_p = sigma / np.sqrt(2)
    z = abs(float(norm.ppf(0.05)))
    assert portfolio_var_parametric(w, cov, 0.95) == pytest.approx(z * sigma_p, rel=1e-9)


def test_portfolio_var_parametric_horizon_scaling() -> None:
    """sqrt-time scaling: 4-day VaR is exactly 2x the 1-day VaR."""
    cov = np.array([[0.0004, 0.0001], [0.0001, 0.0009]])
    w = np.array([0.6, 0.4])
    one_day = portfolio_var_parametric(w, cov, 0.95, horizon_days=1)
    four_day = portfolio_var_parametric(w, cov, 0.95, horizon_days=4)
    assert four_day == pytest.approx(2.0 * one_day, rel=1e-9)


def test_risk_snapshot_bundle() -> None:
    r = _explicit_returns()
    snap = risk_snapshot(r)
    assert isinstance(snap, RiskSnapshot)
    # 99% is at least as extreme as 95% (further in the tail).
    assert snap.var_99 >= snap.var_95 - 1e-12
    assert snap.cvar_99 >= snap.cvar_95 - 1e-12
    assert snap.cvar_95 >= snap.var_95 - 1e-12


# ---------------------------------------------------------------------------
# drawdown.py
# ---------------------------------------------------------------------------

HAND_PRICES = pd.Series(
    [100, 110, 90, 95, 80, 120],
    index=pd.bdate_range("2021-01-01", periods=6),
    name="equity",
)


def test_drawdown_series_non_positive(sample_ohlcv: pd.DataFrame) -> None:
    dd = drawdown_series(sample_ohlcv["close"])
    assert (dd <= 1e-12).all()


def test_max_drawdown_known_value() -> None:
    """Deepest point of [100,110,90,95,80,120] is 80 vs peak 110."""
    assert max_drawdown(HAND_PRICES) == pytest.approx(80 / 110 - 1, rel=1e-12)


def test_drawdown_table_recovers_known_episode() -> None:
    """One episode: peak at 110, trough at 80, recovery when 120 reclaims 110."""
    table = drawdown_table(HAND_PRICES)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["peak_date"] == HAND_PRICES.index[1]  # 110
    assert row["trough_date"] == HAND_PRICES.index[4]  # 80
    assert row["recovery_date"] == HAND_PRICES.index[5]  # 120 reclaims peak
    assert row["depth"] == pytest.approx(80 / 110 - 1, rel=1e-12)
    assert row["drawdown_length"] == 3  # peak(idx1) -> trough(idx4)
    assert row["recovery_length"] == 1  # trough(idx4) -> recovery(idx5)


def test_drawdown_table_unrecovered_final_episode() -> None:
    """A still-underwater tail episode has NaT recovery and NA recovery length."""
    prices = pd.Series(
        [100, 120, 90, 95],
        index=pd.bdate_range("2022-01-01", periods=4),
    )
    table = drawdown_table(prices)
    assert len(table) == 1
    row = table.iloc[0]
    assert pd.isna(row["recovery_date"])
    assert pd.isna(row["recovery_length"])
    assert row["trough_date"] == prices.index[2]  # 90


def test_max_drawdown_recovery_days_known() -> None:
    assert max_drawdown_recovery_days(HAND_PRICES) == 1


def test_max_drawdown_recovery_days_none_if_unrecovered() -> None:
    prices = pd.Series([100, 120, 90, 95])
    assert max_drawdown_recovery_days(prices) is None


def test_time_under_water_bounds_and_value() -> None:
    """[100,110,90,95,80,120]: indices 2,3,4 are below peak -> 3/6 = 0.5."""
    tuw = time_under_water(HAND_PRICES)
    assert 0.0 <= tuw <= 1.0
    assert tuw == pytest.approx(3 / 6, rel=1e-12)


# ---------------------------------------------------------------------------
# concentration.py
# ---------------------------------------------------------------------------


def test_hhi_equal_weights() -> None:
    """HHI of n equal weights is 1/n."""
    for n in (2, 4, 10):
        w = np.full(n, 1.0 / n)
        assert herfindahl_index(w) == pytest.approx(1.0 / n, rel=1e-12)


def test_hhi_single_holding() -> None:
    assert herfindahl_index(np.array([1.0])) == pytest.approx(1.0, rel=1e-12)
    assert herfindahl_index(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0, rel=1e-12)


def test_effective_number_of_holdings_equal_weights() -> None:
    for n in (2, 5, 20):
        w = np.full(n, 1.0 / n)
        assert effective_number_of_holdings(w) == pytest.approx(n, rel=1e-12)


def test_top_n_weight_basic() -> None:
    w = pd.Series([0.4, 0.25, 0.20, 0.15])
    assert top_n_weight(w, 1) == pytest.approx(0.40, rel=1e-12)
    assert top_n_weight(w, 2) == pytest.approx(0.65, rel=1e-12)
    assert top_n_weight(w, 3) == pytest.approx(0.85, rel=1e-12)
    # n exceeding holdings clamps to the full sum.
    assert top_n_weight(w, 10) == pytest.approx(1.00, rel=1e-12)


def test_concentration_ratio_bundle() -> None:
    w = np.array([0.4, 0.25, 0.20, 0.15])
    cr = concentration_ratio(w)
    assert cr["hhi"] == pytest.approx(0.4**2 + 0.25**2 + 0.20**2 + 0.15**2, rel=1e-12)
    assert cr["effective_n"] == pytest.approx(1.0 / cr["hhi"], rel=1e-12)
    assert cr["top_1"] == pytest.approx(0.40, rel=1e-12)
    assert cr["top_3"] == pytest.approx(0.85, rel=1e-12)
    # Only 4 holdings -> top_5 clamps to the full weight (1.0).
    assert cr["top_5"] == pytest.approx(1.00, rel=1e-12)
