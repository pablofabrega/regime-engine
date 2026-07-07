"""Baseline regime classifier — built first, by design.

The CLAUDE.md protocol mandates a simple model first so the HMM has a
benchmark to beat (or, if it doesn't, we say so honestly). Two classifiers
are exposed and interchangeable at the UI level:

  - ThresholdClassifier: hand-written rules on the feature z-scores.
    Interpretable; every assignment can be traced to a specific threshold.
  - KMeansClassifier:    K-means with k=3 on the normalized feature matrix,
    with cluster → regime labeling inferred from centroid characteristics.
    Lets the data choose the regime boundaries instead of us hand-tuning them.

Both classifiers return a discrete Regime label per date AND — for the
K-means variant — a soft assignment (distance-based pseudo-posterior) useful
for smooth plotting before the HMM exists.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from backend.analytics.regimes.labels import Regime

logger = logging.getLogger(__name__)


# Features the baseline classifiers consume. We deliberately use a subset of
# the full feature matrix — adding every feature to the baseline would blur
# the comparison against the HMM (which does use all features).
BASELINE_FEATURES = [
    "vol_20d_z",
    "vix_z",
    "momentum_20d_z",
    "yield_curve_z",
    "hy_spread_z",
    "spy_tlt_corr_z",
    "drawdown_63d_z",
]

# Features that are strictly required — if these are NaN the row is unclassifiable.
# The remaining features are "soft" — if missing (e.g. HY proxy warmup), we impute 0
# (neutral z-score) rather than losing the row.
BASELINE_REQUIRED_FEATURES = ["vol_20d_z", "vix_z", "drawdown_63d_z"]


# --- threshold classifier ---------------------------------------------------


@dataclass
class ThresholdConfig:
    crisis_vol_z: float = 1.5
    # drawdown_z < -1 means current DD is >1σ deeper than the trailing-year norm
    crisis_drawdown_z: float = 1.0
    elevated_vol_z: float = 0.5
    elevated_credit_z: float = 1.0


class ThresholdClassifier:
    """Rules-based regime classifier.

    Crisis       if (vol z > crisis_vol_z AND drawdown_z < -crisis_drawdown_z)
                 OR (vix z > 2.0 AND hy_spread z > 1.5)
                 The second clause catches VIX-and-credit spikes before a
                 full price drawdown has developed (e.g. early 2020).
    Elevated     if vol z > elevated_vol_z OR hy_spread z > elevated_credit_z
                 OR yield_curve z < -1.0 (strong inversion)
    Risk-on      otherwise

    The drawdown feature is non-positive by construction (0 at new highs, more
    negative as the decline deepens), so its z-score falls below zero exactly
    when the current drawdown is deeper than the trailing-year norm. Crisis
    therefore tests drawdown_z < -crisis_drawdown_z; using |drawdown_z| would
    also fire at new highs (a large positive z), which is the opposite of stress.
    """

    def __init__(self, config: ThresholdConfig | None = None) -> None:
        self.cfg = config or ThresholdConfig()

    def classify(self, features: pd.DataFrame) -> pd.Series:
        # Fill "soft" features (HY spread proxy during warmup, SPY/TLT corr on
        # very early dates) with 0 so the vol/drawdown/VIX rules still fire.
        # Required features are NOT filled — missing vol or drawdown legitimately
        # means the row is unclassifiable.
        f = features[BASELINE_FEATURES].copy()
        soft = [c for c in BASELINE_FEATURES if c not in BASELINE_REQUIRED_FEATURES]
        f[soft] = f[soft].fillna(0.0)

        crisis_via_dd = (f["vol_20d_z"] > self.cfg.crisis_vol_z) & (
            f["drawdown_63d_z"] < -self.cfg.crisis_drawdown_z
        )
        crisis_via_credit = (f["vix_z"] > 2.0) & (f["hy_spread_z"] > 1.5)
        crisis = crisis_via_dd | crisis_via_credit

        elevated = (
            (f["vol_20d_z"] > self.cfg.elevated_vol_z)
            | (f["hy_spread_z"] > self.cfg.elevated_credit_z)
            | (f["yield_curve_z"] < -1.0)
        )

        labels = pd.Series(Regime.RISK_ON.value, index=f.index, dtype=object)
        labels[elevated] = Regime.ELEVATED.value
        labels[crisis] = Regime.CRISIS.value

        bad = f[BASELINE_REQUIRED_FEATURES].isna().any(axis=1)
        labels[bad] = np.nan
        return labels.rename("regime_baseline_threshold")


# --- K-means classifier -----------------------------------------------------


@dataclass
class KMeansArtifacts:
    model: KMeans
    cluster_to_regime: dict[int, str]
    centroid_report: pd.DataFrame


class KMeansClassifier:
    """K-means (k=3) on the z-score feature matrix, with centroid-driven labeling.

    Labeling rule: the cluster with the highest vol_20d_z centroid is crisis;
    the cluster with the lowest vol_20d_z centroid is risk-on; the remaining
    cluster is elevated. If two clusters tie on vol, we tie-break on hy_spread_z.

    Why this labeling works: vol and credit stress are the two most
    information-rich dimensions in the feature matrix; sorting clusters by
    their vol centroid gives a stable, interpretable mapping regardless of
    random seed.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.artifacts: KMeansArtifacts | None = None

    def fit(self, features: pd.DataFrame) -> KMeansClassifier:
        x = features[BASELINE_FEATURES].dropna()
        if len(x) < 50:
            raise RuntimeError(f"Too few rows to fit K-means: {len(x)}")

        model = KMeans(n_clusters=3, n_init=10, random_state=self.random_state)
        model.fit(x.values)

        centroids = pd.DataFrame(model.cluster_centers_, columns=BASELINE_FEATURES, index=[0, 1, 2])
        # Stable order by vol_20d_z asc, tie-break on hy_spread_z asc.
        order = centroids.sort_values(["vol_20d_z", "hy_spread_z"]).index.tolist()
        cluster_to_regime = {
            order[0]: Regime.RISK_ON.value,
            order[1]: Regime.ELEVATED.value,
            order[2]: Regime.CRISIS.value,
        }

        report = centroids.copy()
        report["regime"] = [cluster_to_regime[i] for i in report.index]

        self.artifacts = KMeansArtifacts(
            model=model,
            cluster_to_regime=cluster_to_regime,
            centroid_report=report,
        )
        return self

    def classify(self, features: pd.DataFrame) -> pd.Series:
        """Classify rows. Rows missing any required feature → NaN. Rows with
        only soft features missing are imputed with 0 (neutral z-score)."""
        if self.artifacts is None:
            raise RuntimeError("KMeansClassifier.fit() must be called before classify()")
        x = features[BASELINE_FEATURES].copy()
        soft = [c for c in BASELINE_FEATURES if c not in BASELINE_REQUIRED_FEATURES]
        x[soft] = x[soft].fillna(0.0)
        usable = x.dropna()
        raw = self.artifacts.model.predict(usable.values)
        regimes = pd.Series(
            [self.artifacts.cluster_to_regime[c] for c in raw],
            index=usable.index,
            name="regime_baseline_kmeans",
            dtype=object,
        )
        return regimes.reindex(features.index)

    def soft_assignments(self, features: pd.DataFrame) -> pd.DataFrame:
        """Pseudo-posteriors via inverse distance to centroids (softmax).

        These are NOT true posterior probabilities — K-means has no generative
        model. They exist to let the UI render a smooth confidence bar before
        the HMM ships. Distance is euclidean in the z-score feature space.
        """
        if self.artifacts is None:
            raise RuntimeError("KMeansClassifier.fit() must be called first")
        x = features[BASELINE_FEATURES].copy()
        soft = [c for c in BASELINE_FEATURES if c not in BASELINE_REQUIRED_FEATURES]
        x[soft] = x[soft].fillna(0.0)
        x = x.dropna()
        dists = self.artifacts.model.transform(x.values)  # (n, 3) distances to centers
        # softmax over negative distances → closer cluster gets higher weight.
        neg = -dists
        neg = neg - neg.max(axis=1, keepdims=True)  # numerical stability
        w = np.exp(neg)
        w = w / w.sum(axis=1, keepdims=True)

        cols: list[str] = []
        for i in range(3):
            cols.append(self.artifacts.cluster_to_regime[i])
        df = pd.DataFrame(w, columns=cols, index=x.index)
        # Ensure consistent column order regardless of cluster id ordering.
        df = df.reindex(columns=[r.value for r in Regime], fill_value=0.0)
        return df.reindex(features.index)
