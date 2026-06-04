"""Tests for the rebalancing trigger + rationale engine (Module 6).

Deterministic and offline: all return series are constructed in-process, no
network or data-provider access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.allocation.rebalancing import (
    CONDITION_CORRELATION_CLUSTER,
    CONDITION_CVAR_BREACH,
    CONDITION_REGIME_TRANSITION,
    CONDITION_WEIGHT_DRIFT,
    RebalancingMonitor,
    Recommendation,
    build_recommendations,
    check_correlation_cluster,
    check_cvar_breach,
    check_regime_transition,
    check_weight_drift,
)
from backend.analytics.regimes.labels import Regime

TS = pd.Timestamp("2022-06-15")


# --- Part A: regime transition -----------------------------------------------


def test_regime_transition_fires_when_state_moves_past_threshold() -> None:
    prev = {"risk_on": 0.70, "elevated": 0.20, "crisis": 0.10}
    now = {"risk_on": 0.30, "elevated": 0.20, "crisis": 0.50}  # crisis +0.40
    events = check_regime_transition(prev, now, Regime.CRISIS, TS, threshold=0.3)
    assert len(events) >= 1
    assert all(e.condition == CONDITION_REGIME_TRANSITION for e in events)
    # The crisis jump should be flagged and named.
    crisis_events = [e for e in events if "crisis" in e.detail]
    assert crisis_events
    assert crisis_events[0].severity == "critical"


def test_regime_transition_silent_when_all_moves_within_threshold() -> None:
    prev = {"risk_on": 0.50, "elevated": 0.30, "crisis": 0.20}
    now = {"risk_on": 0.45, "elevated": 0.35, "crisis": 0.20}  # max move 0.05
    events = check_regime_transition(prev, now, Regime.RISK_ON, TS, threshold=0.3)
    assert events == []


# --- Part A: weight drift ----------------------------------------------------


def test_weight_drift_fires_and_names_holding() -> None:
    current = {"AAPL": 0.40, "MSFT": 0.30, "TLT": 0.30}
    target = {"AAPL": 0.30, "MSFT": 0.30, "TLT": 0.40}  # AAPL +0.10, TLT -0.10
    events = check_weight_drift(current, target, Regime.ELEVATED, TS, threshold=0.05)
    assert len(events) == 2
    flagged = {t for e in events for t in ("AAPL", "TLT") if t in e.detail}
    assert flagged == {"AAPL", "TLT"}
    assert all(e.condition == CONDITION_WEIGHT_DRIFT for e in events)


def test_weight_drift_silent_within_tolerance() -> None:
    current = {"AAPL": 0.31, "MSFT": 0.34, "TLT": 0.35}
    target = {"AAPL": 0.30, "MSFT": 0.35, "TLT": 0.35}  # max drift 0.01
    events = check_weight_drift(current, target, Regime.RISK_ON, TS, threshold=0.05)
    assert events == []


# --- Part A: CVaR breach -----------------------------------------------------


def _known_cvar_series() -> tuple[pd.Series, float]:
    """20 returns: nineteen at -0.01 and one at -0.20.

    At 95% confidence alpha = 0.05, so the worst 1 of 20 days defines the tail
    -> CVaR = 0.20 (positive loss). Returns the series and its known CVaR.
    """
    rets = [-0.01] * 19 + [-0.20]
    idx = pd.bdate_range("2022-01-03", periods=len(rets))
    return pd.Series(rets, index=idx), 0.20


def test_cvar_breach_fires_when_over_limit() -> None:
    series, cvar = _known_cvar_series()
    events = check_cvar_breach(series, Regime.CRISIS, TS, cvar_limit=0.05)
    assert len(events) == 1
    assert events[0].condition == CONDITION_CVAR_BREACH
    assert events[0].severity == "critical"
    assert f"{cvar:.2%}" in events[0].detail


def test_cvar_breach_silent_under_high_limit() -> None:
    series, _ = _known_cvar_series()
    events = check_cvar_breach(series, Regime.CRISIS, TS, cvar_limit=0.50)
    assert events == []


# --- Part A: correlation cluster ---------------------------------------------


def test_correlation_cluster_fires_for_near_identical_series() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, size=120)
    idx = pd.bdate_range("2022-01-03", periods=120)
    # B is A plus tiny noise -> correlation ~ 1; C is independent.
    df = pd.DataFrame(
        {
            "A": base,
            "B": base + rng.normal(0, 1e-5, size=120),
            "C": rng.normal(0, 0.01, size=120),
        },
        index=idx,
    )
    events = check_correlation_cluster(df, Regime.CRISIS, TS, threshold=0.85, window=60)
    assert len(events) == 1
    assert events[0].condition == CONDITION_CORRELATION_CLUSTER
    assert "A" in events[0].detail and "B" in events[0].detail


def test_correlation_cluster_silent_for_uncorrelated_series() -> None:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=120)
    df = pd.DataFrame(
        {
            "A": rng.normal(0, 0.01, size=120),
            "B": rng.normal(0, 0.01, size=120),
            "C": rng.normal(0, 0.01, size=120),
        },
        index=idx,
    )
    events = check_correlation_cluster(df, Regime.RISK_ON, TS, threshold=0.85, window=60)
    assert events == []


# --- Part A: monitor bundling ------------------------------------------------


def test_monitor_runs_applicable_checks_and_sorts() -> None:
    monitor = RebalancingMonitor(cvar_limit=0.05)
    series, _ = _known_cvar_series()
    events = monitor.evaluate(
        TS,
        Regime.CRISIS,
        posterior_prev={"risk_on": 0.7, "elevated": 0.2, "crisis": 0.1},
        posterior_now={"risk_on": 0.2, "elevated": 0.2, "crisis": 0.6},
        current_weights={"AAPL": 0.5, "TLT": 0.5},
        target_weights={"AAPL": 0.3, "TLT": 0.7},
        portfolio_returns=series,
    )
    conditions = {e.condition for e in events}
    assert CONDITION_REGIME_TRANSITION in conditions
    assert CONDITION_WEIGHT_DRIFT in conditions
    assert CONDITION_CVAR_BREACH in conditions
    # Sorted by (timestamp, condition).
    assert events == sorted(events, key=lambda e: (e.timestamp, e.condition))


# --- Part B: rationale engine ------------------------------------------------


def test_reduce_references_risk_contribution() -> None:
    recs = build_recommendations(
        {"NVDA": 0.25, "TLT": 0.0},
        {"NVDA": 0.14, "TLT": 0.11},
        regime=Regime.CRISIS,
        risk_contributions={"NVDA": 0.58, "TLT": 0.05},
    )
    by_ticker = {r.ticker: r for r in recs}
    nvda = by_ticker["NVDA"]
    assert nvda.direction == "reduce"
    assert "58%" in nvda.rationale
    assert "crisis" in nvda.rationale


def test_add_defensive_references_regime_stress() -> None:
    recs = build_recommendations(
        {"SPY": 1.0},
        {"SPY": 0.85, "GLD": 0.15},
        regime=Regime.ELEVATED,
        feature_z={"hy_spread_z": 1.8},
    )
    by_ticker = {r.ticker: r for r in recs}
    gld = by_ticker["GLD"]
    assert gld.direction == "add"
    assert "credit stress" in gld.rationale
    assert "1.8" in gld.rationale


def test_add_references_negative_correlation_when_available() -> None:
    corr = pd.DataFrame(
        [[1.0, -0.4], [-0.4, 1.0]],
        index=["SPY", "TLT"],
        columns=["SPY", "TLT"],
    )
    recs = build_recommendations(
        {"SPY": 1.0},
        {"SPY": 0.88, "TLT": 0.12},
        regime=Regime.CRISIS,
        correlations=corr,
    )
    tlt = {r.ticker: r for r in recs}["TLT"]
    assert tlt.direction == "add"
    assert "SPY" in tlt.rationale
    assert "negative" in tlt.rationale


def test_recommendations_sorted_by_magnitude_desc() -> None:
    recs = build_recommendations(
        {"A": 0.50, "B": 0.30, "C": 0.20},
        {"A": 0.20, "B": 0.35, "C": 0.45},  # |Δ|: A 0.30, C 0.25, B 0.05
        regime=Regime.ELEVATED,
    )
    mags = [r.magnitude for r in recs]
    assert mags == sorted(mags, reverse=True)
    assert recs[0].ticker == "A"


def test_holds_excluded_from_output() -> None:
    recs = build_recommendations(
        {"A": 0.50, "B": 0.50},
        {"A": 0.505, "B": 0.30, "C": 0.195},  # A moves 0.005 (< min_change)
        regime=Regime.RISK_ON,
        min_change=0.01,
    )
    tickers = {r.ticker for r in recs}
    assert "A" not in tickers  # tiny change -> hold -> excluded
    assert {"B", "C"} <= tickers


def test_no_changes_returns_single_hold() -> None:
    recs = build_recommendations(
        {"A": 0.50, "B": 0.50},
        {"A": 0.50, "B": 0.50},
        regime=Regime.RISK_ON,
    )
    assert len(recs) == 1
    assert recs[0].direction == "hold"


def test_recommendation_fields_internally_consistent() -> None:
    recs = build_recommendations(
        {"NVDA": 0.25, "GLD": 0.0, "MSFT": 0.20},
        {"NVDA": 0.14, "GLD": 0.10, "MSFT": 0.30},
        regime=Regime.ELEVATED,
    )
    for r in recs:
        assert isinstance(r, Recommendation)
        assert abs(r.magnitude - abs(r.to_weight - r.from_weight)) < 1e-12
        if r.direction == "add":
            assert r.from_weight == 0.0 and r.to_weight > 0.0
        if r.direction == "increase":
            assert r.to_weight > r.from_weight
        if r.direction == "reduce":
            assert r.to_weight < r.from_weight
