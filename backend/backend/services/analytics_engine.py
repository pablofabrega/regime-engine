"""AnalyticsEngine — the shared, cached analytical core behind every endpoint.

Building the feature matrix and fitting the HMM are expensive (data fetches +
EM), so we do it once and memoize the whole bundle behind a TTL. Every API
service (regime, covariance, portfolio risk, optimizer) reads from this one
object, which keeps a single consistent view of "what regime are we in" across
the app.

No-lookahead note: the regime *history* and *current* readings use the FILTERED
(online) posterior — the estimate that would have been available in real time —
not the smoothed decoder. Hard Viterbi labels are used only to slice the return
history for regime-conditional covariance (Module 4), where a single hard label
per day is what we want.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from backend.analytics.data_providers import get_data_provider
from backend.analytics.data_providers.cache import HistoricalDataFetcher
from backend.analytics.data_providers.returns import simple_returns
from backend.analytics.features.pipeline import FeatureBuilder
from backend.analytics.regimes.baseline import (
    BASELINE_FEATURES,
    KMeansClassifier,
    ThresholdClassifier,
)
from backend.analytics.regimes.hmm import HMM_FEATURES, HMMRegimeModel
from backend.analytics.regimes.labels import REGIME_ORDER
from backend.analytics.risk.covariance import RegimeCovariances, estimate_regime_covariances

logger = logging.getLogger(__name__)

# Feature/labels history start. 2005 gives the z-score warmup room and keeps the
# 2008 GFC in view for the regime-history chart.
HISTORY_START = date(2005, 1, 1)


@dataclass
class RegimeBundle:
    """Everything derived from one feature build + model fit."""

    built_at: float
    features: pd.DataFrame
    hmm: HMMRegimeModel
    hmm_filtered: pd.DataFrame              # filtered posteriors, full history
    hmm_viterbi: pd.Series                  # hard labels (for covariance slicing)
    baseline_threshold: pd.Series
    baseline_kmeans: pd.Series
    kmeans_soft: pd.DataFrame
    hy_proxy_active: bool


class AnalyticsEngine:
    _TTL_SECONDS = 60 * 60 * 6  # 6h — regimes move slowly; avoid re-fetching FRED

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bundle: RegimeBundle | None = None
        self._cov_cache: dict[frozenset[str], RegimeCovariances] = {}

    # --- core bundle --------------------------------------------------------

    def bundle(self) -> RegimeBundle:
        now = time.time()
        with self._lock:
            if self._bundle and now - self._bundle.built_at < self._TTL_SECONDS:
                return self._bundle
            logger.info("AnalyticsEngine: building feature/regime bundle")
            features = FeatureBuilder().build(HISTORY_START, date.today())
            hmm = HMMRegimeModel().fit(features)
            decoded = hmm.decode(features)
            filtered = hmm.filtered_posteriors(features)
            kmeans = KMeansClassifier().fit(features)
            hy_active = self._hy_proxy_active(features)
            self._bundle = RegimeBundle(
                built_at=now,
                features=features,
                hmm=hmm,
                hmm_filtered=filtered,
                hmm_viterbi=decoded.viterbi,
                baseline_threshold=ThresholdClassifier().classify(features),
                baseline_kmeans=kmeans.classify(features),
                kmeans_soft=kmeans.soft_assignments(features),
                hy_proxy_active=hy_active,
            )
            self._cov_cache.clear()
            return self._bundle

    @staticmethod
    def _hy_proxy_active(features: pd.DataFrame) -> bool:
        if "hy_spread_raw" not in features.columns:
            return False
        latest = features["hy_spread_raw"].dropna()
        return bool(not latest.empty and float(latest.iloc[-1]) < 1.0)

    # --- current regime -----------------------------------------------------

    def current_regime(self, model: str) -> dict:
        b = self.bundle()
        if model == "hmm":
            latest_idx = b.hmm_filtered.dropna().index.max()
            posterior = {
                r.value: float(b.hmm_filtered.loc[latest_idx, r.value]) for r in REGIME_ORDER
            }
            label = max(posterior, key=posterior.get)
        elif model == "baseline_kmeans":
            latest_idx = b.kmeans_soft.dropna().index.max()
            posterior = {
                r.value: float(b.kmeans_soft.loc[latest_idx, r.value]) for r in REGIME_ORDER
            }
            label = max(posterior, key=posterior.get)
        elif model == "baseline_threshold":
            latest_idx = b.baseline_threshold.dropna().index.max()
            label = str(b.baseline_threshold.loc[latest_idx])
            posterior = {r.value: (1.0 if r.value == label else 0.0) for r in REGIME_ORDER}
        else:
            raise ValueError(f"unknown model: {model}")

        drivers = self._top_drivers(b.features.loc[latest_idx])
        return {
            "as_of": latest_idx.date() if hasattr(latest_idx, "date") else latest_idx,
            "model": model,
            "label": label,
            "posterior": posterior,
            "key_drivers": drivers,
            "hy_spread_proxy_active": b.hy_proxy_active,
        }

    @staticmethod
    def _top_drivers(latest: pd.Series, k: int = 3) -> list[dict]:
        sub = latest[BASELINE_FEATURES].dropna()
        ranked = sub.abs().sort_values(ascending=False).head(k)
        out = []
        for feat in ranked.index:
            z = float(sub[feat])
            out.append({"feature": feat, "z_score": z, "direction": "high" if z >= 0 else "low"})
        return out

    # --- regime history -----------------------------------------------------

    def regime_history(self, lookback_days: int = 252) -> dict:
        """Trailing-window regime time series: HMM posteriors + hard labels from
        all models, for the side-by-side comparison and stacked-area chart."""
        b = self.bundle()
        post = b.hmm_filtered.dropna().tail(lookback_days)
        idx = post.index
        return {
            "dates": [d.date().isoformat() for d in idx],
            "hmm_posteriors": {r.value: post[r.value].round(4).tolist() for r in REGIME_ORDER},
            "hmm_viterbi": b.hmm_viterbi.reindex(idx).tolist(),
            "baseline_threshold": b.baseline_threshold.reindex(idx).tolist(),
            "baseline_kmeans": b.baseline_kmeans.reindex(idx).tolist(),
        }

    def hmm_summary(self) -> dict:
        b = self.bundle()
        s = b.hmm.summary()
        regimes = [r.value for r in REGIME_ORDER]
        return {
            "transition_matrix": {
                row: {col: float(s.transition_matrix.loc[row, col]) for col in regimes}
                for row in regimes
            },
            "emission_means": {
                row: {f: float(s.emission_means.loc[row, f]) for f in HMM_FEATURES}
                for row in regimes
            },
            "stationary_distribution": s.stationary_distribution,
            "expected_durations": s.expected_durations,
            "train_start": s.train_start.date().isoformat(),
            "train_end": s.train_end.date().isoformat(),
            "n_train_obs": s.n_train_obs,
        }

    # --- similar historical periods ----------------------------------------

    def similar_periods(self, k: int = 3, exclude_recent_days: int = 63) -> list[dict]:
        """Cosine-similarity nearest historical windows to the current feature
        vector. Used to ground "this regime looks like ..." in real history."""
        b = self.bundle()
        feats = b.features[BASELINE_FEATURES].dropna()
        current = feats.iloc[-1].values
        history = feats.iloc[:-exclude_recent_days]
        # cosine similarity = (a.b)/(|a||b|), vectorized over rows.
        mat = history.values
        denom = (np.linalg.norm(mat, axis=1) * np.linalg.norm(current)) + 1e-12
        sims = (mat @ current) / denom
        top_idx = np.argsort(sims)[::-1][:k]
        out = []
        for i in top_idx:
            d = history.index[i]
            out.append(
                {
                    "date": d.date().isoformat(),
                    "similarity": float(sims[i]),
                    "regime_hmm": str(b.hmm_viterbi.get(d, "unknown")),
                }
            )
        return out

    # --- regime-conditional covariance for a ticker set ---------------------

    def regime_covariances(self, tickers: list[str]) -> RegimeCovariances:
        key = frozenset(t.upper() for t in tickers)
        if key in self._cov_cache:
            return self._cov_cache[key]
        b = self.bundle()
        returns = self._asset_returns(sorted(key))
        rc = estimate_regime_covariances(returns, b.hmm_viterbi)
        self._cov_cache[key] = rc
        return rc

    def asset_returns(self, tickers: list[str]) -> pd.DataFrame:
        return self._asset_returns([t.upper() for t in tickers])

    def _asset_returns(self, tickers: list[str]) -> pd.DataFrame:
        fetcher = HistoricalDataFetcher(get_data_provider())
        frames = {}
        for t in tickers:
            df = fetcher.fetch(t, HISTORY_START, date.today())
            if not df.empty:
                frames[t] = df["adj_close"].rename(t)
        if not frames:
            raise RuntimeError("no price history for requested tickers")
        prices = pd.concat(frames.values(), axis=1).sort_index()
        return simple_returns(prices).dropna(how="all")

    def current_posterior(self, model: str = "hmm") -> dict[str, float]:
        return self.current_regime(model)["posterior"]


_engine: AnalyticsEngine | None = None


def get_analytics_engine() -> AnalyticsEngine:
    global _engine
    if _engine is None:
        _engine = AnalyticsEngine()
    return _engine
