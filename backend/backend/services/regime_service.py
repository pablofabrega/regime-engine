"""Service layer — orchestrates the regime models for API consumers.

This is the one place that actually fetches data and runs classifiers. Results
are cached in-memory for a short TTL so the dashboard doesn't trigger a full
FRED + yfinance fetch on every refresh.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from backend.analytics.features.pipeline import FeatureBuilder
from backend.analytics.regimes.baseline import (
    BASELINE_FEATURES,
    KMeansClassifier,
    ThresholdClassifier,
)
from backend.analytics.regimes.labels import Regime

logger = logging.getLogger(__name__)


@dataclass
class RegimeSnapshot:
    as_of: date
    model: str                                  # "baseline_threshold" | "baseline_kmeans"
    label: str                                  # Regime value
    posterior: dict[str, float]                 # sums to 1 across the three Regime labels
    key_drivers: list[dict[str, object]]        # [{feature, z_score, direction}]
    hy_spread_proxy_active: bool                # whether we're using the ETF proxy


class RegimeService:
    """Build features once, classify both models, return a snapshot.

    Thread-safe memoization so concurrent requests share a single feature build.
    """

    _TTL_SECONDS = 60 * 30  # 30 minutes — trades freshness for avoiding repeated FRED fetches

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached: tuple[float, pd.DataFrame, KMeansClassifier] | None = None

    def _build(self) -> tuple[pd.DataFrame, KMeansClassifier]:
        now = time.time()
        with self._lock:
            if self._cached and now - self._cached[0] < self._TTL_SECONDS:
                return self._cached[1], self._cached[2]
            fb = FeatureBuilder()
            features = fb.build(date(2005, 1, 1), date.today())
            kmeans = KMeansClassifier().fit(features)
            self._cached = (now, features, kmeans)
            return features, kmeans

    def current_snapshot(self, model: str = "baseline_threshold") -> RegimeSnapshot:
        features, kmeans = self._build()
        latest_idx = features.dropna(subset=["vol_20d_z"]).index.max()
        latest = features.loc[latest_idx]

        if model == "baseline_threshold":
            label = ThresholdClassifier().classify(features).loc[latest_idx]
            posterior = self._threshold_pseudoposterior(label)
        elif model == "baseline_kmeans":
            soft = kmeans.soft_assignments(features)
            posterior = {r.value: float(soft.loc[latest_idx, r.value]) for r in Regime}
            label = max(posterior, key=lambda k: posterior[k])
        else:
            raise ValueError(f"unknown model: {model}")

        drivers = self._top_drivers(latest)
        hy_raw = features.loc[latest_idx, "hy_spread_raw"] if "hy_spread_raw" in features.columns else None
        hy_proxy_active = bool(
            hy_raw is not None and pd.notna(hy_raw) and float(hy_raw) < 1.0
        )
        return RegimeSnapshot(
            as_of=latest_idx.date() if hasattr(latest_idx, "date") else latest_idx,
            model=model,
            label=str(label),
            posterior=posterior,
            key_drivers=drivers,
            hy_spread_proxy_active=hy_proxy_active,
        )

    @staticmethod
    def _threshold_pseudoposterior(label: str) -> dict[str, float]:
        """Threshold rules have no native probability. We emit a degenerate
        posterior (1.0 on the assigned label) so the UI can render a confidence
        bar without a separate code path."""
        return {r.value: (1.0 if r.value == label else 0.0) for r in Regime}

    @staticmethod
    def _top_drivers(latest: pd.Series, k: int = 3) -> list[dict[str, object]]:
        """Return the `k` features with the largest |z-score| at the latest date,
        each labeled with the sign (high/low) so the UI can narrate "VIX is
        unusually high" without mapping signs itself."""
        sub = latest[BASELINE_FEATURES].dropna()
        ranked = sub.abs().sort_values(ascending=False).head(k)
        out: list[dict[str, object]] = []
        for feat in ranked.index:
            z = float(sub[feat])
            out.append(
                {
                    "feature": feat,
                    "z_score": z,
                    "direction": "high" if z >= 0 else "low",
                }
            )
        return out


_service: RegimeService | None = None


def get_regime_service() -> RegimeService:
    global _service
    if _service is None:
        _service = RegimeService()
    return _service
