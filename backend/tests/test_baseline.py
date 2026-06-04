"""Tests for the baseline regime classifier.

Uses synthetic features with known structure to verify the threshold rules
and K-means labeling work deterministically. Real-data validation (2008,
2020, 2022) is a separate script under backend/analytics/regimes/validation.py
since it requires network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.analytics.regimes.baseline import (
    BASELINE_FEATURES,
    KMeansClassifier,
    ThresholdClassifier,
)
from backend.analytics.regimes.labels import Regime


def _row(**overrides: float) -> dict[str, float]:
    base = {f: 0.0 for f in BASELINE_FEATURES}
    base.update(overrides)
    return base


def _frame(rows: list[dict[str, float]]) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=len(rows))
    return pd.DataFrame(rows, index=idx)


def test_threshold_classifies_calm_as_risk_on() -> None:
    df = _frame([_row()])
    labels = ThresholdClassifier().classify(df)
    assert labels.iloc[0] == Regime.RISK_ON.value


def test_threshold_classifies_vol_and_drawdown_as_crisis() -> None:
    df = _frame([_row(vol_20d_z=2.0, drawdown_63d_z=-2.0)])
    labels = ThresholdClassifier().classify(df)
    assert labels.iloc[0] == Regime.CRISIS.value


def test_threshold_classifies_vix_and_credit_spike_as_crisis() -> None:
    df = _frame([_row(vix_z=2.5, hy_spread_z=2.0)])
    labels = ThresholdClassifier().classify(df)
    assert labels.iloc[0] == Regime.CRISIS.value


def test_threshold_credit_widening_alone_is_elevated() -> None:
    df = _frame([_row(hy_spread_z=1.5)])
    labels = ThresholdClassifier().classify(df)
    assert labels.iloc[0] == Regime.ELEVATED.value


def test_kmeans_learns_three_clusters_and_labels_them() -> None:
    """Build a dataset with three well-separated feature regimes and check K-means
    recovers the correct risk_on / elevated / crisis ordering by centroid vol."""
    rng = np.random.default_rng(0)
    n_per = 400
    blocks = []
    for center_vol in (-1.0, 0.5, 2.0):
        block = rng.normal(
            loc=[center_vol] * len(BASELINE_FEATURES),
            scale=0.2,
            size=(n_per, len(BASELINE_FEATURES)),
        )
        blocks.append(block)
    x = np.concatenate(blocks, axis=0)
    df = pd.DataFrame(x, columns=BASELINE_FEATURES)
    df.index = pd.bdate_range("2015-01-01", periods=len(df))

    clf = KMeansClassifier().fit(df)
    labels = clf.classify(df)
    regime_counts = labels.value_counts()
    # All three regimes should be present.
    for r in Regime:
        assert r.value in regime_counts.index
    # The first block (lowest vol) should be dominantly risk_on.
    assert labels.iloc[:n_per].value_counts().idxmax() == Regime.RISK_ON.value
    # The last block (highest vol) should be dominantly crisis.
    assert labels.iloc[-n_per:].value_counts().idxmax() == Regime.CRISIS.value


def test_kmeans_soft_assignments_sum_to_one() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        rng.normal(0, 1, size=(500, len(BASELINE_FEATURES))),
        columns=BASELINE_FEATURES,
        index=pd.bdate_range("2015-01-01", periods=500),
    )
    clf = KMeansClassifier().fit(df)
    soft = clf.soft_assignments(df).dropna()
    row_sums = soft.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-9)
    assert (soft >= 0).all().all()


def test_baseline_propagates_nan_rows() -> None:
    rows = [_row() for _ in range(5)]
    df = _frame(rows)
    df.iloc[2, 0] = np.nan  # one feature missing on one day
    labels = ThresholdClassifier().classify(df)
    assert pd.isna(labels.iloc[2])
    assert labels.iloc[0] == Regime.RISK_ON.value
