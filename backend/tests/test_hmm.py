"""Tests for the Gaussian HMM regime model.

We build synthetic features with a KNOWN three-regime structure (a calm block,
a transitional block, and a high-vol crisis block) and check that:
  - the model recovers three states and labels them by vol correctly,
  - Viterbi labels are valid Regime values,
  - forward-backward posteriors sum to 1 across regimes each day,
  - the transition matrix rows are valid probability distributions,
  - only the training window (<= train_end) is used for fitting.

Synthetic data is used ONLY to verify the mechanics deterministically — the
real-data 2008/2020/2022 validation lives in hmm_validation.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.regimes.hmm import HMM_FEATURES, HMMRegimeModel
from backend.analytics.regimes.labels import Regime


def _synthetic_features(seed: int = 0) -> pd.DataFrame:
    """Three contiguous regime blocks with increasing vol means.

    Block 1 (calm): all features centered near -0.8, tight.
    Block 2 (transitional): centered near +0.3.
    Block 3 (crisis): vol/vix/drawdown elevated to +2.0, wider spread.
    """
    rng = np.random.default_rng(seed)
    n = 700
    blocks = []
    for center, scale in ((-0.8, 0.3), (0.3, 0.4), (2.0, 0.6)):
        blocks.append(rng.normal(center, scale, size=(n, len(HMM_FEATURES))))
    x = np.concatenate(blocks, axis=0)
    idx = pd.bdate_range("2006-01-02", periods=len(x))
    return pd.DataFrame(x, columns=HMM_FEATURES, index=idx)


def test_hmm_fits_and_labels_states_by_vol() -> None:
    feats = _synthetic_features()
    model = HMMRegimeModel(n_restarts=4, train_end=feats.index.max()).fit(feats)
    result = model.decode(feats)

    # First block should be predominantly risk_on, last block crisis.
    first = result.viterbi.iloc[:700].value_counts().idxmax()
    last = result.viterbi.iloc[-700:].value_counts().idxmax()
    assert first == Regime.RISK_ON.value
    assert last == Regime.CRISIS.value


def test_posteriors_sum_to_one() -> None:
    feats = _synthetic_features(seed=1)
    model = HMMRegimeModel(n_restarts=4, train_end=feats.index.max()).fit(feats)
    post = model.decode(feats).posteriors.dropna()
    row_sums = post.sum(axis=1)
    assert np.allclose(row_sums.values, 1.0, atol=1e-8)
    assert (post.values >= -1e-9).all()


def test_viterbi_labels_are_valid_regimes() -> None:
    feats = _synthetic_features(seed=2)
    model = HMMRegimeModel(n_restarts=4, train_end=feats.index.max()).fit(feats)
    labels = set(model.decode(feats).viterbi.dropna().unique())
    assert labels <= {r.value for r in Regime}


def test_transition_matrix_rows_are_distributions() -> None:
    feats = _synthetic_features(seed=3)
    model = HMMRegimeModel(n_restarts=4, train_end=feats.index.max()).fit(feats)
    a = model.summary().transition_matrix
    assert np.allclose(a.sum(axis=1).values, 1.0, atol=1e-8)
    assert (a.values >= -1e-9).all()


def test_only_training_window_is_used_for_fit() -> None:
    """Rows after train_end must not enter the fit (no lookahead in training)."""
    feats = _synthetic_features(seed=4)
    cutoff = feats.index[400]
    model = HMMRegimeModel(n_restarts=2, train_end=cutoff).fit(feats)
    assert model._train_index.max() <= cutoff
    # Decoding still covers the full index (out-of-sample rows included).
    decoded = model.decode(feats)
    assert decoded.viterbi.index.equals(feats.index)


def test_stationary_distribution_sums_to_one() -> None:
    feats = _synthetic_features(seed=5)
    model = HMMRegimeModel(n_restarts=3, train_end=feats.index.max()).fit(feats)
    dist = model.summary().stationary_distribution
    assert abs(sum(dist.values()) - 1.0) < 1e-6
    assert all(0.0 <= v <= 1.0 for v in dist.values())
