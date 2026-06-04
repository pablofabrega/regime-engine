"""Baseline regime classifier validation report.

Gate for Phase 2: both baselines must correctly classify the following windows
as `elevated` or `crisis`. If any of them come out as `risk_on`, we STOP and
the CLAUDE.md protocol says to report it rather than proceed.

Validation windows (windows chosen to match the CLAUDE.md spec):
  - 2008-09 to 2008-11    (GFC)
  - 2020-02 to 2020-04    (COVID crash)
  - 2022-01 to 2022-12    (rates-driven bear market)
  - 2018-10 to 2018-12    (Q4 2018 volmageddon)

The output of main() is a printed table that captures, for each window and
each baseline model, the share of days classified as risk_on / elevated /
crisis and a pass/fail flag.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import date

import pandas as pd

from backend.analytics.features.pipeline import FeatureBuilder
from backend.analytics.regimes.baseline import KMeansClassifier, ThresholdClassifier
from backend.analytics.regimes.labels import Regime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationWindow:
    name: str
    start: date
    end: date
    # "crisis" means the window must be dominated by crisis;
    # "elevated_or_crisis" is a softer bar we apply to transitional windows.
    expectation: str


VALIDATION_WINDOWS: list[ValidationWindow] = [
    ValidationWindow("2008 GFC", date(2008, 9, 1), date(2008, 11, 30), "crisis"),
    ValidationWindow("2020 COVID crash", date(2020, 2, 15), date(2020, 4, 30), "crisis"),
    ValidationWindow("2022 bear", date(2022, 1, 1), date(2022, 12, 31), "elevated_or_crisis"),
    ValidationWindow(
        "Q4 2018 volmageddon", date(2018, 10, 1), date(2018, 12, 31), "elevated_or_crisis"
    ),
]


def _window_breakdown(labels: pd.Series, window: ValidationWindow) -> dict[str, float]:
    mask = (labels.index >= pd.Timestamp(window.start)) & (
        labels.index <= pd.Timestamp(window.end)
    )
    slc = labels[mask].dropna()
    if len(slc) == 0:
        return {r.value: float("nan") for r in Regime}
    counts = slc.value_counts(normalize=True)
    return {r.value: float(counts.get(r.value, 0.0)) for r in Regime}


def _window_passes(breakdown: dict[str, float], expectation: str) -> bool:
    crisis_share = breakdown[Regime.CRISIS.value]
    risk_on_share = breakdown[Regime.RISK_ON.value]
    non_risk_on_share = 1.0 - risk_on_share
    if expectation == "crisis":
        # At least 40% of days in the window must be crisis, AND risk-on share
        # must be below 25%. These bars are intentionally loose — the baseline
        # can miss the first few days of a selloff if vol hasn't built up yet.
        return crisis_share >= 0.40 and risk_on_share <= 0.25
    if expectation == "elevated_or_crisis":
        # The window can be a mix but must be dominantly defensive.
        return non_risk_on_share >= 0.50
    raise ValueError(f"unknown expectation: {expectation}")


def run_validation(
    features: pd.DataFrame,
    *,
    threshold: ThresholdClassifier | None = None,
    kmeans: KMeansClassifier | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Run both baselines, compute per-window breakdown, and return (report, ok)."""
    threshold = threshold or ThresholdClassifier()
    kmeans = kmeans or KMeansClassifier().fit(features)

    labels_threshold = threshold.classify(features)
    labels_kmeans = kmeans.classify(features)

    rows: list[dict] = []
    overall_ok = True
    for win in VALIDATION_WINDOWS:
        for model_name, labels in (
            ("threshold", labels_threshold),
            ("kmeans", labels_kmeans),
        ):
            bd = _window_breakdown(labels, win)
            ok = _window_passes(bd, win.expectation)
            overall_ok = overall_ok and ok
            rows.append(
                {
                    "window": win.name,
                    "expectation": win.expectation,
                    "model": model_name,
                    **bd,
                    "pass": ok,
                }
            )
    return pd.DataFrame(rows), overall_ok


def print_report(df: pd.DataFrame) -> None:
    """Render the validation report to stdout."""
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(df.to_string(index=False, float_format=lambda x: f"{x:0.3f}"))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s"
    )
    fb = FeatureBuilder()
    start = date(2005, 1, 1)
    end = date(2026, 4, 1)
    print(f"Building features from {start} to {end}... this fetches real data.")
    features = fb.build(start, end)
    print(f"Feature matrix shape: {features.shape}")

    report, ok = run_validation(features)
    print("\n=== Baseline regime classifier validation ===")
    print_report(report)
    print("\nOverall pass:", ok)

    if not ok:
        print("\nVALIDATION FAILED — do not proceed to Phase 2.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
