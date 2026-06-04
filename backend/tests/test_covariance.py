"""Tests for regime-conditional covariance estimation (Module 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.regimes.labels import Regime
from backend.analytics.risk.covariance import (
    MIN_REGIME_OBS,
    annualized_vol,
    blend_covariance,
    correlation_diff_mask,
    cov_to_corr,
    estimate_regime_covariances,
    ledoit_wolf_cov,
)


def _panel(n: int, seed: int = 0, cols=("SPY", "TLT", "GLD")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    data = rng.normal(0.0003, 0.01, size=(n, len(cols)))
    return pd.DataFrame(data, index=idx, columns=list(cols))


def test_ledoit_wolf_psd_and_symmetric() -> None:
    cov, delta = ledoit_wolf_cov(_panel(500))
    assert 0.0 <= delta <= 1.0
    m = cov.values
    assert np.allclose(m, m.T, atol=1e-12)  # symmetric
    eig = np.linalg.eigvalsh(m)
    assert (eig > 0).all()  # positive definite (shrinkage guarantees this)


def test_cov_to_corr_diagonal_unit_and_bounded() -> None:
    corr = cov_to_corr(ledoit_wolf_cov(_panel(400))[0])
    assert np.allclose(np.diag(corr.values), 1.0)
    off = corr.values[~np.eye(len(corr), dtype=bool)]
    assert (off >= -1.0).all() and (off <= 1.0).all()


def test_cov_to_corr_known_value() -> None:
    cov = pd.DataFrame([[4.0, 2.0], [2.0, 9.0]], index=["A", "B"], columns=["A", "B"])
    corr = cov_to_corr(cov)
    # rho = 2 / sqrt(4*9) = 2/6 = 0.3333
    assert abs(corr.loc["A", "B"] - (2.0 / 6.0)) < 1e-12


def test_estimate_regime_covariances_small_regime_falls_back() -> None:
    returns = _panel(600)
    # Mostly risk_on, a tiny crisis block (< MIN_REGIME_OBS) and a real elevated block.
    labels = pd.Series(Regime.RISK_ON.value, index=returns.index, dtype=object)
    labels.iloc[100:300] = Regime.ELEVATED.value
    labels.iloc[300 : 300 + (MIN_REGIME_OBS - 5)] = Regime.CRISIS.value
    rc = estimate_regime_covariances(returns, labels)

    assert set(rc.by_regime) == {r.value for r in Regime}
    assert rc.fell_back[Regime.CRISIS.value] is True  # too few crisis obs
    assert rc.fell_back[Regime.RISK_ON.value] is False
    # fallback crisis cov equals the unconditional
    pd.testing.assert_frame_equal(
        rc.by_regime[Regime.CRISIS.value], rc.unconditional
    )


def test_blend_covariance_pure_posterior_recovers_regime() -> None:
    returns = _panel(600)
    labels = pd.Series(Regime.RISK_ON.value, index=returns.index, dtype=object)
    labels.iloc[200:400] = Regime.ELEVATED.value
    labels.iloc[400:600] = Regime.CRISIS.value
    rc = estimate_regime_covariances(returns, labels)

    pure = {Regime.RISK_ON.value: 1.0, Regime.ELEVATED.value: 0.0, Regime.CRISIS.value: 0.0}
    blended = blend_covariance(rc.by_regime, pure)
    pd.testing.assert_frame_equal(blended, rc.by_regime[Regime.RISK_ON.value])


def test_blend_covariance_is_convex_combo() -> None:
    returns = _panel(600)
    labels = pd.Series(Regime.RISK_ON.value, index=returns.index, dtype=object)
    labels.iloc[200:400] = Regime.ELEVATED.value
    labels.iloc[400:600] = Regime.CRISIS.value
    rc = estimate_regime_covariances(returns, labels)

    post = {Regime.RISK_ON.value: 0.5, Regime.ELEVATED.value: 0.3, Regime.CRISIS.value: 0.2}
    blended = blend_covariance(rc.by_regime, post)
    expected = (
        0.5 * rc.by_regime[Regime.RISK_ON.value]
        + 0.3 * rc.by_regime[Regime.ELEVATED.value]
        + 0.2 * rc.by_regime[Regime.CRISIS.value]
    )
    pd.testing.assert_frame_equal(blended, expected)
    # convex combo of PSD matrices is PSD
    assert (np.linalg.eigvalsh(blended.values) > -1e-10).all()


def test_blend_covariance_renormalizes_posterior_drift() -> None:
    returns = _panel(400)
    labels = pd.Series(Regime.RISK_ON.value, index=returns.index, dtype=object)
    labels.iloc[150:300] = Regime.ELEVATED.value
    labels.iloc[300:400] = Regime.CRISIS.value
    rc = estimate_regime_covariances(returns, labels)
    # posterior sums to 0.99 — should be renormalized, not rejected
    post = {Regime.RISK_ON.value: 0.49, Regime.ELEVATED.value: 0.3, Regime.CRISIS.value: 0.2}
    blended = blend_covariance(rc.by_regime, post)
    assert np.isfinite(blended.values).all()


def test_correlation_diff_mask_flags_shift() -> None:
    a = pd.DataFrame([[1.0, -0.4], [-0.4, 1.0]], index=["SPY", "TLT"], columns=["SPY", "TLT"])
    b = pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=["SPY", "TLT"], columns=["SPY", "TLT"])
    mask = correlation_diff_mask(a, b, threshold=0.25)
    assert mask.loc["SPY", "TLT"]  # |−0.4 − 0.3| = 0.7 > 0.25
    assert not mask.loc["SPY", "SPY"]  # diagonal unchanged


def test_annualized_vol_known_value() -> None:
    cov = pd.DataFrame(
        [[0.0001, 0.0], [0.0, 0.0004]], index=["A", "B"], columns=["A", "B"]
    )
    w = np.array([1.0, 0.0])
    # daily var 0.0001 -> daily vol 0.01 -> annual 0.01*sqrt(252)
    assert abs(annualized_vol(w, cov) - 0.01 * np.sqrt(252)) < 1e-12
