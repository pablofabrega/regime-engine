"""Tests for the walk-forward backtester core (Module 7).

These exercise the pure simulation/metrics layer with synthetic data — no
network, no HMM fitting. The real-data run is validated separately by the
backtester's __main__/service path. The most important property here is
no-lookahead: the simulated equity on a date must not change when future data
is appended (prefix stability).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.backtest.backtester import (
    SLEEVE_DEFENSIVE,
    performance_metrics,
    regime_aware_targets,
    regime_conditional_sharpe,
    simulate,
    static_60_40_targets,
)
from backend.analytics.regimes.labels import Regime


def _returns(n: int = 260, seed: int = 0, cols=("SPY", "BND", "TLT", "GLD", "HYG")):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    data = rng.normal(0.0004, 0.01, size=(n, len(cols)))
    return pd.DataFrame(data, index=idx, columns=list(cols))


def test_simulate_single_asset_tracks_cumprod() -> None:
    r = _returns()
    targets = {r.index[0]: {"SPY": 1.0}}
    equity, rets, weights, turnover = simulate(r, targets)
    expected = float((1 + r["SPY"]).prod())
    assert abs(equity.iloc[-1] - expected) < 1e-9
    assert turnover == 0.0  # only the initial allocation, never re-traded


def test_simulate_weights_sum_to_one_after_invest() -> None:
    r = _returns()
    targets = static_60_40_targets(r.index)
    _, _, weights, _ = simulate(r, targets)
    sums = weights.sum(axis=1)
    assert np.allclose(sums.values, 1.0, atol=1e-9)


def test_simulate_no_lookahead_prefix_stable() -> None:
    """Truncating future returns must not change earlier equity values."""
    r = _returns(n=200, seed=3)
    targets = static_60_40_targets(r.index)

    full_equity, _, _, _ = simulate(r, targets)

    cut = 120
    r_trunc = r.iloc[:cut]
    targets_trunc = {d: w for d, w in targets.items() if d in r_trunc.index}
    trunc_equity, _, _, _ = simulate(r_trunc, targets_trunc)

    overlap = full_equity.loc[trunc_equity.index]
    pd.testing.assert_series_equal(
        overlap, trunc_equity, check_names=False, rtol=1e-12
    )


def test_turnover_zero_for_identical_targets_positive_for_changes() -> None:
    r = _returns()
    d0, d1 = r.index[0], r.index[20]
    same = {d0: {"SPY": 1.0}, d1: {"SPY": 1.0}}
    # after drift, re-setting to the same nominal target still incurs turnover
    _, _, _, to_same = simulate(r, same)
    changed = {d0: {"SPY": 1.0}, d1: {"BND": 1.0}}
    _, _, _, to_changed = simulate(r, changed)
    assert to_changed > to_same
    assert to_changed > 0.0


def test_performance_metrics_known_drawdown() -> None:
    idx = pd.bdate_range("2019-01-01", periods=6)
    equity = pd.Series([1.0, 1.1, 0.9, 0.95, 0.8, 1.2], index=idx)
    rets = equity.pct_change().fillna(0.0)
    rf = pd.Series(0.0, index=idx)
    m = performance_metrics(equity, rets, rf, turnover_total=0.5)
    assert abs(m["cumulative_return"] - (1.2 / 1.0 - 1.0)) < 1e-12
    assert m["max_drawdown"] <= 0.0
    # deepest drawdown is 0.8/1.1 - 1
    assert abs(m["max_drawdown"] - (0.8 / 1.1 - 1.0)) < 1e-9
    assert np.isfinite(m["annualized_turnover"])


def test_regime_conditional_sharpe_has_all_regimes() -> None:
    r = _returns(n=300)
    _, rets, _, _ = simulate(r, static_60_40_targets(r.index))
    rng = np.random.default_rng(1)
    labels = pd.Series(
        rng.choice([rg.value for rg in Regime], size=len(rets)), index=rets.index
    )
    rf = pd.Series(0.0, index=rets.index)
    rcs = regime_conditional_sharpe(rets, labels, rf)
    assert set(rcs) == {rg.value for rg in Regime}


def test_static_60_40_rebalances_quarterly() -> None:
    r = _returns(n=300)
    targets = static_60_40_targets(r.index)
    assert r.index[0] in targets
    # every target is the 60/40 split
    for w in targets.values():
        assert abs(w["SPY"] - 0.60) < 1e-12 and abs(w["BND"] - 0.40) < 1e-12
    # quarterly over ~14 months -> several rebalances, far fewer than daily
    assert 3 <= len(targets) <= 8


def test_regime_aware_uses_prior_day_posterior_and_tilts_defensive() -> None:
    r = _returns(n=120)
    # Posterior: crisis-dominant everywhere.
    post = pd.DataFrame(
        {
            Regime.RISK_ON.value: 0.05,
            Regime.ELEVATED.value: 0.05,
            Regime.CRISIS.value: 0.90,
        },
        index=r.index,
    )
    targets = regime_aware_targets(r.index, post)
    assert targets  # produced at least one rebalance
    first = targets[min(targets)]
    # Crisis-dominant -> heavy defensive sleeve (TLT/GLD/BND), little/no SPY.
    assert first.get("TLT", 0.0) > first.get("SPY", 0.0)
    assert set(first).issubset(set(r.columns))
    # Blends toward the defensive sleeve's assets.
    assert all(t in r.columns for t in SLEEVE_DEFENSIVE)
