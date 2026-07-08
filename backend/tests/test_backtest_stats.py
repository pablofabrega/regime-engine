"""Tests for backtest significance/cost statistics (Module 7).

Synthetic returns only — no network, no HMM. The tests pin the math against
known properties: identical series are indistinguishable, a clearly better
series is flagged significant, the bootstrap CI brackets the point Sharpe, and
the cost/break-even algebra is exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.backtest.backtester import Backtester, StrategyResult, simulate
from backend.analytics.backtest.statistics import (
    block_bootstrap_sharpe_ci,
    breakeven_cost_bps,
    net_annualized_return,
    sharpe_difference_test,
)


def _series(mu: float, sigma: float, n: int = 756, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    return pd.Series(rng.normal(mu, sigma, size=n), index=idx)


def _zero_rf(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(0.0, index=index)


def test_identical_series_not_significant() -> None:
    a = _series(0.0005, 0.01, seed=1)
    res = sharpe_difference_test(a, a.copy(), _zero_rf(a.index))
    assert abs(res.diff_annualized) < 1e-9
    assert abs(res.z_stat) < 1e-6
    assert res.p_value > 0.99


def test_clearly_better_series_is_significant() -> None:
    # Same noise stream, but A has a much higher mean → large, real Sharpe gap.
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2019-01-01", periods=1500)
    noise = rng.normal(0.0, 0.01, size=1500)
    a = pd.Series(0.0010 + noise, index=idx)
    b = pd.Series(0.0000 + noise, index=idx)
    res = sharpe_difference_test(a, b, _zero_rf(idx))
    assert res.sharpe_a > res.sharpe_b
    assert res.diff_annualized > 0
    assert res.p_value < 0.05


def test_sharpe_diff_requires_minimum_obs() -> None:
    a = _series(0.0005, 0.01, n=20, seed=2)
    b = _series(0.0004, 0.01, n=20, seed=3)
    try:
        sharpe_difference_test(a, b, _zero_rf(a.index))
    except ValueError as exc:
        assert ">= 30" in str(exc)
    else:  # pragma: no cover - guard
        raise AssertionError("expected ValueError for too few observations")


def test_bootstrap_ci_brackets_point_and_orders() -> None:
    a = _series(0.0006, 0.01, seed=11)
    ci = block_bootstrap_sharpe_ci(a, _zero_rf(a.index), n_boot=500, seed=3)
    assert ci.low < ci.point < ci.high
    assert 0.0 < ci.conf < 1.0


def test_bootstrap_ci_rejects_short_series() -> None:
    a = _series(0.0005, 0.01, n=30, seed=4)
    try:
        block_bootstrap_sharpe_ci(a, _zero_rf(a.index), block_size=21)
    except ValueError:
        pass
    else:  # pragma: no cover - guard
        raise AssertionError("expected ValueError for too-short series")


def test_net_return_subtracts_linear_cost() -> None:
    # 12% gross, 4.0x annual turnover, 10 bps → drag = 0.001 * 4 = 0.004.
    assert abs(net_annualized_return(0.12, 4.0, 10.0) - (0.12 - 0.004)) < 1e-12


def test_breakeven_cost_algebra_and_guard() -> None:
    # A returns 2% more gross but trades 4.0x more per year:
    # break-even = 0.02 / 4.0 * 1e4 = 50 bps.
    assert abs(breakeven_cost_bps(0.10, 0.08, 5.0, 1.0) - 50.0) < 1e-9
    # A does not trade more than B → undefined.
    assert np.isnan(breakeven_cost_bps(0.10, 0.08, 1.0, 1.0))


def _fake_strategy(name: str, mu: float, turnover_ann: float) -> StrategyResult:
    a = _series(mu, 0.01, seed=hash(name) % 1000)
    equity, rets, weights, _ = simulate(pd.DataFrame({"X": a}), {a.index[0]: {"X": 1.0}}, name)
    return StrategyResult(
        name=name,
        equity=equity,
        returns=rets,
        weights=weights,
        metrics={"annualized_return": mu * 252, "annualized_turnover": turnover_ann},
        regime_conditional_sharpe={},
    )


def test_statistical_notes_wiring_produces_all_three() -> None:
    results = {
        "regime_aware": _fake_strategy("regime_aware", 0.0002, 7.0),
        "static_60_40": _fake_strategy("static_60_40", 0.0006, 0.4),
    }
    rf = _zero_rf(results["regime_aware"].returns.index)
    notes = Backtester._statistical_notes(results, rf)
    assert len(notes) == 3
    assert any("Jobson-Korkie-Memmel" in n for n in notes)
    assert any("block-bootstrap CI" in n for n in notes)
    assert any("break-even trading cost" in n for n in notes)
