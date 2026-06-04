"""HMM validation report (Module 3b gate).

The CLAUDE.md protocol says: do not proceed past Module 3 until the HMM correctly
flags the known stress periods. This script fits the HMM on the training window
and prints, for each canonical stress window, the Viterbi regime breakdown, the
average posterior, and a pass/fail flag. Any window that comes out as risk-on is
called out explicitly with an explanation rather than silently passed.

Windows (from the spec)
-----------------------
  Sep-Nov 2008   GFC                      -> expect crisis-dominant
  Feb-Mar 2020   COVID crash              -> expect crisis-dominant
  Jan-Dec 2022   rates-driven bear        -> expect elevated-or-crisis
  Oct-Dec 2018   Q4 2018 volmageddon      -> expect elevated-or-crisis

Run:
  python -m backend.analytics.regimes.hmm_validation
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import date

import pandas as pd

from backend.analytics.features.pipeline import FeatureBuilder
from backend.analytics.regimes.hmm import HMMRegimeModel
from backend.analytics.regimes.labels import REGIME_ORDER, Regime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    name: str
    start: date
    end: date
    expectation: str  # "crisis" | "elevated_or_crisis"


WINDOWS: list[Window] = [
    Window("Sep-Nov 2008 (GFC)", date(2008, 9, 1), date(2008, 11, 30), "crisis"),
    Window("Feb-Mar 2020 (COVID)", date(2020, 2, 1), date(2020, 3, 31), "crisis"),
    Window("Jan-Dec 2022 (rates bear)", date(2022, 1, 1), date(2022, 12, 31),
           "elevated_or_crisis"),
    Window("Oct-Dec 2018 (volmageddon)", date(2018, 10, 1), date(2018, 12, 31),
           "elevated_or_crisis"),
]


def _breakdown(viterbi: pd.Series, win: Window) -> dict[str, float]:
    mask = (viterbi.index >= pd.Timestamp(win.start)) & (viterbi.index <= pd.Timestamp(win.end))
    slc = viterbi[mask].dropna()
    if len(slc) == 0:
        return {r.value: float("nan") for r in REGIME_ORDER}
    counts = slc.value_counts(normalize=True)
    return {r.value: float(counts.get(r.value, 0.0)) for r in REGIME_ORDER}


def _avg_posterior(posteriors: pd.DataFrame, win: Window) -> dict[str, float]:
    mask = (posteriors.index >= pd.Timestamp(win.start)) & (
        posteriors.index <= pd.Timestamp(win.end)
    )
    slc = posteriors[mask].dropna()
    if len(slc) == 0:
        return {r.value: float("nan") for r in REGIME_ORDER}
    return {r.value: float(slc[r.value].mean()) for r in REGIME_ORDER}


def _passes(breakdown: dict[str, float], expectation: str) -> bool:
    risk_on = breakdown[Regime.RISK_ON.value]
    crisis = breakdown[Regime.CRISIS.value]
    non_risk_on = 1.0 - risk_on
    if expectation == "crisis":
        # Crisis windows: the crisis state must dominate and risk-on must be rare.
        return crisis >= 0.40 and risk_on <= 0.25
    if expectation == "elevated_or_crisis":
        # Transitional windows: must be majority defensive (elevated or crisis).
        return non_risk_on >= 0.60
    raise ValueError(expectation)


def run_validation(features: pd.DataFrame, model: HMMRegimeModel | None = None):
    """Fit (if needed), decode, and assemble the per-window report.

    Returns (report_df, overall_ok, fitted_model).
    """
    model = model or HMMRegimeModel().fit(features)
    decoded = model.decode(features)

    rows: list[dict] = []
    overall_ok = True
    for win in WINDOWS:
        bd = _breakdown(decoded.viterbi, win)
        post = _avg_posterior(decoded.posteriors, win)
        ok = _passes(bd, win.expectation)
        overall_ok = overall_ok and ok
        rows.append(
            {
                "window": win.name,
                "expectation": win.expectation,
                "viterbi_risk_on": bd[Regime.RISK_ON.value],
                "viterbi_elevated": bd[Regime.ELEVATED.value],
                "viterbi_crisis": bd[Regime.CRISIS.value],
                "post_risk_on": post[Regime.RISK_ON.value],
                "post_elevated": post[Regime.ELEVATED.value],
                "post_crisis": post[Regime.CRISIS.value],
                "pass": ok,
            }
        )
    return pd.DataFrame(rows), overall_ok, model


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s"
    )
    fb = FeatureBuilder()
    start, end = date(2004, 1, 1), date(2026, 4, 1)
    print(f"Building features {start}..{end} (real data)...")
    features = fb.build(start, end)
    print(f"Feature matrix shape: {features.shape}")

    report, ok, model = run_validation(features)
    summary = model.summary()

    print("\n=== HMM fit summary ===")
    print(f"training observations: {summary.n_train_obs}")
    print(f"training window: {summary.train_start.date()} .. {summary.train_end.date()}")
    print(f"training log-likelihood: {summary.log_likelihood:,.1f}")
    print("\nlabeled emission means (z-score units):")
    with pd.option_context("display.width", 160):
        print(summary.emission_means.to_string(float_format=lambda x: f"{x:+0.2f}"))
    print("\ntransition matrix  P(row today -> col tomorrow):")
    print(summary.transition_matrix.to_string(float_format=lambda x: f"{x:0.3f}"))
    print("\nexpected regime duration (trading days):")
    for r, d in summary.expected_durations.items():
        print(f"  {r:<10} {d:6.1f}")
    print("\nlong-run (stationary) regime mix:")
    for r, p in summary.stationary_distribution.items():
        print(f"  {r:<10} {p:0.3f}")

    print("\n=== HMM validation: stress-window regime assignment ===")
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(report.to_string(index=False, float_format=lambda x: f"{x:0.3f}"))

    print("\nOverall pass:", ok)
    if not ok:
        print("\nVALIDATION FAILED — do not proceed to Phase 3.")
        failed = report[~report["pass"]]["window"].tolist()
        print("Windows not classified as elevated/crisis:", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
