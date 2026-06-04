"""Tests for the cvxpy portfolio optimizer (Module 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.allocation.optimizer import (
    OptimizerConstraints,
    PortfolioOptimizer,
)


def _cov_and_scenarios(seed: int = 0, n: int = 600):
    """Five assets with distinct vols and mild correlations."""
    rng = np.random.default_rng(seed)
    assets = ["A", "B", "C", "D", "E"]
    vols = np.array([0.008, 0.010, 0.012, 0.018, 0.025])
    drifts = np.array([0.0002, 0.0003, 0.0004, 0.0006, 0.0009])
    z = rng.normal(size=(n, len(assets)))
    rets = drifts + z * vols
    idx = pd.bdate_range("2015-01-01", periods=n)
    scen = pd.DataFrame(rets, index=idx, columns=assets)
    cov = scen.cov()
    return assets, cov, scen


def test_min_variance_respects_budget_and_bounds() -> None:
    assets, cov, _ = _cov_and_scenarios()
    opt = PortfolioOptimizer(assets)
    res = opt.optimize("min_variance", cov=cov, risk_preference="conservative")
    w = np.array([res.weights[a] for a in assets])
    assert abs(w.sum() - 1.0) < 1e-4
    assert (w >= -1e-6).all()
    assert (w <= 0.30 + 1e-4).all()
    assert res.status in ("optimal", "optimal_inaccurate")


def test_min_variance_beats_equal_weight() -> None:
    assets, cov, _ = _cov_and_scenarios(seed=1)
    opt = PortfolioOptimizer(assets)
    res = opt.optimize("min_variance", cov=cov, risk_preference="conservative")
    w = np.array([res.weights[a] for a in assets])
    eq = np.full(len(assets), 1.0 / len(assets))
    var_opt = w @ cov.values @ w
    var_eq = eq @ cov.values @ eq
    assert var_opt <= var_eq + 1e-12


def test_max_weight_cap_binds_on_low_vol_asset() -> None:
    # Diagonal cov: asset A has tiny variance, so min-var wants to pile in -> cap.
    assets = ["A", "B", "C", "D"]
    cov = pd.DataFrame(np.diag([1e-6, 1e-3, 1e-3, 1e-3]), index=assets, columns=assets)
    opt = PortfolioOptimizer(assets, constraints=OptimizerConstraints(max_weight=0.30))
    res = opt.optimize("min_variance", cov=cov, risk_preference="conservative")
    assert res.weights["A"] <= 0.30 + 1e-4
    assert res.weights["A"] > 0.29  # cap binds


def test_sector_cap_enforced() -> None:
    assets, cov, _ = _cov_and_scenarios(seed=2)
    sectors = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Bonds", "E": "Gold"}
    opt = PortfolioOptimizer(
        assets, sectors=sectors, constraints=OptimizerConstraints(max_weight=0.30)
    )
    res = opt.optimize("min_variance", cov=cov, risk_preference="aggressive")
    tech = res.weights["A"] + res.weights["B"] + res.weights["C"]
    assert tech <= 0.50 + 1e-4


def test_min_cash_reserves_cash() -> None:
    assets, cov, _ = _cov_and_scenarios(seed=3)
    opt = PortfolioOptimizer(assets, constraints=OptimizerConstraints(min_cash=0.20))
    res = opt.optimize("min_variance", cov=cov)
    w = np.array([res.weights[a] for a in assets])
    assert abs(w.sum() - 0.80) < 1e-4
    assert abs(res.cash - 0.20) < 1e-12


def test_risk_preference_orders_expected_return() -> None:
    assets, cov, scen = _cov_and_scenarios(seed=4)
    mu = scen.mean()
    opt = PortfolioOptimizer(assets)
    cons = opt.optimize("min_variance", cov=cov, mu=mu, risk_preference="conservative")
    bal = opt.optimize("min_variance", cov=cov, mu=mu, risk_preference="balanced")
    agg = opt.optimize("min_variance", cov=cov, mu=mu, risk_preference="aggressive")
    assert cons.expected_return_annual <= bal.expected_return_annual + 1e-9
    assert bal.expected_return_annual <= agg.expected_return_annual + 1e-9


def test_min_cvar_produces_valid_weights() -> None:
    assets, _, scen = _cov_and_scenarios(seed=5)
    opt = PortfolioOptimizer(assets)
    res = opt.optimize("min_cvar", scenarios=scen, risk_preference="balanced")
    w = np.array([res.weights[a] for a in assets])
    assert abs(w.sum() - 1.0) < 1e-3
    assert (w >= -1e-6).all()
    assert res.status in ("optimal", "optimal_inaccurate")
    assert np.isfinite(res.cvar_95_daily)


def test_variance_contributions_sum_to_one() -> None:
    assets, cov, _ = _cov_and_scenarios(seed=6)
    opt = PortfolioOptimizer(assets)
    res = opt.optimize("min_variance", cov=cov, risk_preference="balanced")
    assert abs(sum(res.risk_contributions.values()) - 1.0) < 1e-6


def test_cvar_contributions_sum_to_one() -> None:
    assets, _, scen = _cov_and_scenarios(seed=7)
    opt = PortfolioOptimizer(assets)
    res = opt.optimize("min_cvar", scenarios=scen, risk_preference="balanced")
    assert abs(sum(res.risk_contributions.values()) - 1.0) < 1e-6
