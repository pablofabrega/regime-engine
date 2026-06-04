"""Regime-conditional covariance estimation (Module 4).

The central idea: asset covariances are not stationary. Correlations that look
diversifying in calm markets converge toward 1 in a crisis ("all correlations go
to one"), and the equity-bond correlation can flip sign. So instead of one
full-history covariance matrix, we estimate a *separate* covariance for each
regime and then blend them according to how likely we currently are to be in
each regime.

Two estimates this module produces
-----------------------------------
1. Per-regime covariance (hard Viterbi assignment):
   Filter the return history to the days the HMM hard-assigned to each regime,
   and estimate a covariance on that subsample. Crisis days are rare, so the
   crisis covariance is estimated from few observations — which is exactly why
   we shrink (see Ledoit-Wolf below).

2. Blended ("effective") covariance (soft posterior assignment):
       effective_cov = sum_r  posterior[r] * regime_cov[r]
   Using the current posterior probabilities rather than the hard label gives a
   smooth, continuously-updating covariance estimate that doesn't jump
   discontinuously when the regime label flips.

Why Ledoit-Wolf shrinkage
-------------------------
The plain sample covariance is unbiased but *high variance* when the number of
observations is not large relative to the number of assets — and for the crisis
regime we may have only a few dozen days. Sample covariance in that setting
produces extreme, unstable eigenvalues: it overstates the spread of risk along
some directions and understates it along others, and the matrix can be
near-singular (catastrophic when an optimizer inverts it). Ledoit-Wolf shrinks
the noisy sample covariance S toward a structured, low-variance target F (here a
scaled identity — equal variances, zero correlations):

    Sigma_hat = (1 - delta) * S + delta * F

and chooses the shrinkage intensity delta in [0, 1] *analytically* to minimize
expected squared error (no cross-validation needed). The result is always
well-conditioned and invertible. delta near 1 means "few/noisy observations,
trust the target"; delta near 0 means "lots of data, trust the sample".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from backend.analytics.regimes.labels import REGIME_ORDER

logger = logging.getLogger(__name__)

TRADING_DAYS = 252

# Below this many clean observations, a per-regime sample is too small to trust
# even after shrinkage, so we fall back to the unconditional covariance and flag
# it. (With k assets you need at least k+1 rows for a non-degenerate sample; we
# set a more conservative floor.)
MIN_REGIME_OBS = 30


@dataclass
class RegimeCovariances:
    """Bundle of covariance estimates produced from a return panel + regimes.

    All covariance matrices are in **daily** return units (annualize by * 252).
    Correlation matrices are scale-free.
    """

    assets: list[str]
    unconditional: pd.DataFrame
    by_regime: dict[str, pd.DataFrame]
    # diagnostics for the methodology / UI: per-regime sample size and the
    # analytically-chosen Ledoit-Wolf shrinkage intensity delta.
    n_obs: dict[str, int] = field(default_factory=dict)
    shrinkage: dict[str, float] = field(default_factory=dict)
    fell_back: dict[str, bool] = field(default_factory=dict)

    def correlations(self) -> dict[str, pd.DataFrame]:
        """Regime-conditional correlation matrices for UI heatmaps."""
        return {r: cov_to_corr(c) for r, c in self.by_regime.items()}


def ledoit_wolf_cov(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ledoit-Wolf shrinkage covariance of a (dates x assets) return frame.

    Returns (covariance_df, shrinkage_intensity). The covariance is in daily
    units. Rows with any missing asset are dropped (a joint covariance needs
    complete observations). See the module docstring for the shrinkage math.
    """
    clean = returns.dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("need >= 2 complete observations for a covariance")
    lw = LedoitWolf().fit(clean.values)
    cov = pd.DataFrame(lw.covariance_, index=clean.columns, columns=clean.columns)
    return cov, float(lw.shrinkage_)


def cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    """Convert a covariance matrix to a correlation matrix.

    corr = D^{-1/2} Sigma D^{-1/2}, where D = diag(Sigma). Scale-free, so it is
    the right object for visually comparing regimes (a crisis simply has higher
    variances; correlations isolate the *co-movement* structure)."""
    d = np.sqrt(np.diag(cov.values))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov.values / np.outer(d, d)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0).copy()
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)


def estimate_regime_covariances(
    returns: pd.DataFrame, regimes: pd.Series
) -> RegimeCovariances:
    """Estimate one Ledoit-Wolf covariance per regime + an unconditional one.

    returns  — daily simple returns, dates x assets.
    regimes  — hard (Viterbi) regime label per date (Regime values), aligned by
               date to `returns`. The market-wide regime is applied to every
               asset's returns on that date.

    Regimes with fewer than MIN_REGIME_OBS clean observations fall back to the
    unconditional covariance (and are flagged in `fell_back`), because no amount
    of shrinkage rescues a sample of a handful of days.
    """
    assets = list(returns.columns)
    uncond, uncond_delta = ledoit_wolf_cov(returns)

    aligned = regimes.reindex(returns.index)
    by_regime: dict[str, pd.DataFrame] = {}
    n_obs: dict[str, int] = {}
    shrinkage: dict[str, float] = {}
    fell_back: dict[str, bool] = {}

    for regime in REGIME_ORDER:
        mask = (aligned == regime.value).values
        sub = returns.loc[mask].dropna(how="any")
        n_obs[regime.value] = int(sub.shape[0])
        if sub.shape[0] < MIN_REGIME_OBS:
            logger.warning(
                "regime %s has only %d obs (< %d) — using unconditional covariance",
                regime.value,
                sub.shape[0],
                MIN_REGIME_OBS,
            )
            by_regime[regime.value] = uncond.copy()
            shrinkage[regime.value] = uncond_delta
            fell_back[regime.value] = True
        else:
            cov, delta = ledoit_wolf_cov(sub)
            by_regime[regime.value] = cov
            shrinkage[regime.value] = delta
            fell_back[regime.value] = False

    return RegimeCovariances(
        assets=assets,
        unconditional=uncond,
        by_regime=by_regime,
        n_obs=n_obs,
        shrinkage=shrinkage,
        fell_back=fell_back,
    )


def blend_covariance(
    by_regime: dict[str, pd.DataFrame], posterior: dict[str, float]
) -> pd.DataFrame:
    """Posterior-weighted blend of the regime covariances.

        effective_cov = sum_r  posterior[r] * regime_cov[r]

    This is a valid covariance: a convex combination of PSD matrices (the
    posterior weights are non-negative and sum to 1) is itself PSD. Using the
    soft posterior instead of the hard label avoids discontinuous jumps in
    estimated risk when the regime assignment flips.
    """
    weights = np.array([posterior.get(r.value, 0.0) for r in REGIME_ORDER], dtype=float)
    total = weights.sum()
    if total <= 0:
        raise ValueError("posterior must have positive mass")
    weights = weights / total  # tolerate small drift from exact 1.0

    ref = by_regime[REGIME_ORDER[0].value]
    acc = np.zeros_like(ref.values, dtype=float)
    for w, regime in zip(weights, REGIME_ORDER, strict=True):
        acc += w * by_regime[regime.value].reindex(index=ref.index, columns=ref.columns).values
    return pd.DataFrame(acc, index=ref.index, columns=ref.columns)


def correlation_diff_mask(
    corr_a: pd.DataFrame, corr_b: pd.DataFrame, threshold: float = 0.25
) -> pd.DataFrame:
    """Boolean mask of asset pairs whose correlation shifts by > threshold
    between two regimes. The UI highlights these cells — they are where the
    regime story actually changes (e.g. SPY/TLT flipping from -0.4 to +0.3)."""
    diff = (corr_a - corr_b).abs()
    return diff > threshold


def annualized_vol(weights: np.ndarray, cov: pd.DataFrame) -> float:
    """Annualized portfolio volatility from a daily covariance matrix.

    sigma_annual = sqrt(w' Sigma_daily w * 252). Used to report regime-conditioned
    vs unconditional portfolio vol side by side."""
    w = np.asarray(weights, dtype=float)
    var_daily = float(w @ cov.values @ w)
    return float(np.sqrt(max(var_daily, 0.0) * TRADING_DAYS))
