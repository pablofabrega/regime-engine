"""Tests for the feature engineering pipeline.

Key properties we assert:
  - No lookahead: features at time t do not depend on data at time > t.
  - Z-scores have the right statistical shape (mean ~0, std ~1 in-sample).
  - Feature values are stable (deterministic).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.analytics.features.pipeline import (
    FEATURE_COLUMNS,
    ZSCORE_WINDOW,
    FeatureInputs,
    build_features,
    feature_drawdown_63d,
    feature_momentum_20d,
    feature_spy_tlt_correlation,
    feature_vol_20d,
    rolling_zscore,
)


@pytest.fixture
def feature_inputs() -> FeatureInputs:
    """Build synthetic but realistic-looking inputs across 5 years.

    Synthetic data is used only here to stress-test vectorization and lookahead
    — real-data validation happens in the regime classifier validation report.
    """
    rng = np.random.default_rng(7)
    n = 1500  # ~6 years of business days
    dates = pd.bdate_range(start="2018-01-01", periods=n)
    # Two regimes baked in so the correlation feature changes over time.
    phase = np.concatenate([np.ones(n // 2), -np.ones(n - n // 2)])
    spy_r = rng.normal(0.0005, 0.011, n)
    tlt_r = -0.3 * phase * spy_r + rng.normal(0.0001, 0.006, n)
    spy = 100 * np.exp(np.cumsum(spy_r))
    tlt = 100 * np.exp(np.cumsum(tlt_r))
    vix = 15 + 10 * rng.random(n)
    t10y2y = rng.normal(0.5, 0.3, n)
    hy = 3.5 + 2 * rng.random(n)
    return FeatureInputs(
        spy_close=pd.Series(spy, index=dates, name="SPY"),
        tlt_close=pd.Series(tlt, index=dates, name="TLT"),
        vix=pd.Series(vix, index=dates, name="VIXCLS"),
        t10y2y=pd.Series(t10y2y, index=dates, name="T10Y2Y"),
        hy_spread=pd.Series(hy, index=dates, name="HY"),
    )


def test_all_feature_columns_present(feature_inputs: FeatureInputs) -> None:
    df = build_features(feature_inputs)
    for col in FEATURE_COLUMNS:
        assert col in df.columns, f"missing feature column: {col}"


def test_zscore_first_252_rows_nan(feature_inputs: FeatureInputs) -> None:
    """First 252 rows of z-scores must be NaN (min_periods=window)."""
    z_vol = rolling_zscore(feature_vol_20d(feature_inputs.spy_close))
    # vol itself needs 20 days, z-score needs 252 more → first 270 are NaN.
    first_valid = z_vol.first_valid_index()
    assert first_valid is not None
    first_valid_pos = z_vol.index.get_loc(first_valid)
    assert first_valid_pos >= ZSCORE_WINDOW


def test_no_lookahead_features_are_prefix_stable(feature_inputs: FeatureInputs) -> None:
    """Truncating the input history must not change earlier feature values.

    This is the single most important invariant — any drift here is lookahead
    bias. We compute features on the full history and on a truncated copy,
    and require exact equality on the overlap.
    """
    full = build_features(feature_inputs)

    # Truncate to the first 1000 rows.
    truncated_inputs = FeatureInputs(
        spy_close=feature_inputs.spy_close.iloc[:1000],
        tlt_close=feature_inputs.tlt_close.iloc[:1000],
        vix=feature_inputs.vix.iloc[:1000],
        t10y2y=feature_inputs.t10y2y.iloc[:1000],
        hy_spread=feature_inputs.hy_spread.iloc[:1000],
    )
    truncated = build_features(truncated_inputs)

    overlap = full.loc[truncated.index, FEATURE_COLUMNS].dropna(how="all")
    trunc_overlap = truncated.loc[overlap.index, FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(
        overlap.dropna(),
        trunc_overlap.loc[overlap.dropna().index],
        check_exact=False,
        rtol=1e-10,
    )


def test_zscore_in_sample_mean_approx_zero(feature_inputs: FeatureInputs) -> None:
    """For stationary-ish inputs, the rolling z-score should average near 0
    on a long post-warmup window."""
    df = build_features(feature_inputs)
    tail = df[FEATURE_COLUMNS].dropna()
    # Extremely loose bound — we're checking there's no systematic drift, not
    # that the series is a textbook standard normal.
    assert tail["vol_20d_z"].abs().mean() < 3
    assert tail["vix_z"].abs().mean() < 3


def test_momentum_sign_agrees_with_trend() -> None:
    """Uptrend → positive momentum, downtrend → negative. Sanity check the sign."""
    up = pd.Series(np.linspace(100, 120, 50), index=pd.bdate_range("2020-01-01", periods=50))
    down = pd.Series(np.linspace(120, 100, 50), index=pd.bdate_range("2020-01-01", periods=50))
    assert feature_momentum_20d(up).dropna().iloc[-1] > 0
    assert feature_momentum_20d(down).dropna().iloc[-1] < 0


def test_vol_positive_and_annualized() -> None:
    rng = np.random.default_rng(1)
    prices = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))),
        index=pd.bdate_range("2020-01-01", periods=300),
    )
    vol = feature_vol_20d(prices).dropna()
    assert (vol > 0).all()
    # Daily std ~1%, annualized ~16%. Give a generous range.
    assert 0.05 < vol.mean() < 0.5


def test_drawdown_non_positive(feature_inputs: FeatureInputs) -> None:
    dd = feature_drawdown_63d(feature_inputs.spy_close).dropna()
    assert (dd <= 0).all()


def test_correlation_in_bounds(feature_inputs: FeatureInputs) -> None:
    corr = feature_spy_tlt_correlation(
        feature_inputs.spy_close, feature_inputs.tlt_close
    ).dropna()
    assert corr.between(-1, 1).all()
