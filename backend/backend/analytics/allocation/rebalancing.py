"""Rebalancing trigger engine + explainable rationale engine (Module 6).

This module answers two distinct product questions:

  1. *When* should the portfolio be re-examined? -> the trigger engine. Four
     conditions are watched continuously; any that fires emits a typed
     :class:`TriggerEvent` with the numbers that set it off, so the UI can show
     a precise, timestamped alert log rather than a vague "rebalance now".

  2. *Why* did the optimizer move each weight? -> the rationale engine. Given
     the optimizer's recommended weights plus context (per-asset risk
     contributions, feature z-scores, regime correlations), we emit one
     :class:`Recommendation` per change with a plain-English explanation. The
     spec is emphatic here: never output weights without a reason.

The four triggers, exactly as specified in CLAUDE.md Module 6:

  * regime_transition   — any state's posterior shifts by > threshold (0.3)
  * weight_drift        — any holding drifts > threshold (5%) from target
  * cvar_breach         — portfolio 95% CVaR exceeds a user-defined limit
  * correlation_cluster — any pair's trailing correlation exceeds threshold
                          (0.85), i.e. a concentration cluster has formed

Each check is a pure function returning ``list[TriggerEvent]``; the
:class:`RebalancingMonitor` bundles them and runs whichever apply given the
inputs supplied. Fired events are logged at WARNING via the stdlib logger so
they land in the structured JSON log alongside the rest of the backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from backend.analytics.regimes.labels import Regime
from backend.analytics.risk.var_cvar import historical_cvar

logger = logging.getLogger(__name__)

# Trigger condition identifiers (also the `condition` field of TriggerEvent).
CONDITION_REGIME_TRANSITION = "regime_transition"
CONDITION_WEIGHT_DRIFT = "weight_drift"
CONDITION_CVAR_BREACH = "cvar_breach"
CONDITION_CORRELATION_CLUSTER = "correlation_cluster"

# Severity levels, ordered least -> most urgent.
SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


@dataclass(frozen=True)
class TriggerEvent:
    """A single fired rebalancing condition.

    timestamp  when the condition was evaluated (the as-of date of the inputs).
    condition  one of the CONDITION_* identifiers.
    regime     the current regime label (a :class:`Regime` value) at fire time.
    detail     human-readable description, including the numbers that fired it.
    severity   one of SEVERITY_* — drives UI emphasis / alert routing.
    """

    timestamp: pd.Timestamp
    condition: str
    regime: str
    detail: str
    severity: str


@dataclass(frozen=True)
class Recommendation:
    """A single explained allocation change from the optimizer.

    direction  "increase" | "reduce" | "add" | "exit" | "hold". `add` is a 0 ->
               positive entry, `exit` is a positive -> 0 close-out; `hold` is a
               sub-threshold change (excluded from output unless nothing moved).
    magnitude  abs(to_weight - from_weight), used to sort by impact.
    rationale  plain-English explanation citing the actual driver and numbers.
    """

    ticker: str
    direction: str
    from_weight: float
    to_weight: float
    magnitude: float
    rationale: str


# --- Part A: trigger checks (each a pure function) ---------------------------


def check_regime_transition(
    posterior_prev: dict[str, float],
    posterior_now: dict[str, float],
    regime_now: str,
    timestamp: pd.Timestamp,
    threshold: float = 0.3,
) -> list[TriggerEvent]:
    """Flag when the regime posterior shifts materially between two dates.

    LOGIC: for each latent state, compute delta = posterior_now - posterior_prev
    and fire if any |delta| > threshold. We compare soft posteriors (not hard
    Viterbi labels) so an emerging regime is caught while the probability mass is
    still moving, before a hard label flip.

    ECONOMICALLY: a large jump in, say, the crisis posterior is the earliest
    machine-readable warning that the risk environment is changing — the moment
    to re-examine the allocation rather than wait for the regime to fully flip.

    One event is emitted per state that breaches the threshold. Severity escalates
    to critical when the destination regime is crisis (the move we most care to
    surface loudly), otherwise warning.
    """
    events: list[TriggerEvent] = []
    states = set(posterior_prev) | set(posterior_now)
    for state in sorted(states):
        prev = float(posterior_prev.get(state, 0.0))
        now = float(posterior_now.get(state, 0.0))
        delta = now - prev
        if abs(delta) > threshold:
            severity = (
                SEVERITY_CRITICAL
                if state == Regime.CRISIS and delta > 0
                else SEVERITY_WARNING
            )
            detail = (
                f"Posterior for '{state}' moved {delta:+.2f} "
                f"({prev:.2f} -> {now:.2f}), exceeding the {threshold:.2f} threshold."
            )
            events.append(
                TriggerEvent(
                    timestamp=timestamp,
                    condition=CONDITION_REGIME_TRANSITION,
                    regime=str(regime_now),
                    detail=detail,
                    severity=severity,
                )
            )
    return events


def check_weight_drift(
    current: dict[str, float],
    target: dict[str, float],
    regime_now: str,
    timestamp: pd.Timestamp,
    threshold: float = 0.05,
) -> list[TriggerEvent]:
    """Flag holdings whose actual weight has drifted from its target.

    LOGIC: for each ticker across both maps, drift = current - target; fire if
    any |drift| > threshold (default 5%). Missing entries are treated as a 0%
    weight, so a position that appeared or fully closed is also caught.

    ECONOMICALLY: price moves silently change weights between rebalances. Once a
    holding is more than `threshold` off its target the portfolio no longer
    matches its intended risk profile, so the drift is worth acting on.

    One event per drifted ticker, each naming the ticker and its signed drift.
    """
    events: list[TriggerEvent] = []
    tickers = set(current) | set(target)
    for ticker in sorted(tickers):
        cur = float(current.get(ticker, 0.0))
        tgt = float(target.get(ticker, 0.0))
        drift = cur - tgt
        if abs(drift) > threshold:
            detail = (
                f"{ticker} drifted {drift:+.1%} from target "
                f"(current {cur:.1%} vs target {tgt:.1%}), beyond the "
                f"{threshold:.0%} band."
            )
            events.append(
                TriggerEvent(
                    timestamp=timestamp,
                    condition=CONDITION_WEIGHT_DRIFT,
                    regime=str(regime_now),
                    detail=detail,
                    severity=SEVERITY_WARNING,
                )
            )
    return events


def check_cvar_breach(
    returns: pd.Series,
    regime_now: str,
    timestamp: pd.Timestamp,
    cvar_limit: float,
    confidence: float = 0.95,
) -> list[TriggerEvent]:
    """Flag when the portfolio's tail risk exceeds the user's CVaR limit.

    LOGIC: compute the historical CVaR (expected shortfall) of the portfolio
    return series at `confidence` via :func:`historical_cvar`, which returns a
    POSITIVE loss magnitude. Fire if that loss exceeds `cvar_limit` (also a
    positive loss magnitude, e.g. 0.03 for a 3% daily limit).

    ECONOMICALLY: CVaR is the average loss on the worst (1 - confidence) fraction
    of days. Breaching the user's stated tolerance is a direct, model-light
    signal that downside risk has grown beyond what they accepted — independent
    of any regime call.

    Severity is critical (a hard, user-set risk limit was breached).
    """
    cvar = historical_cvar(returns, confidence)
    if cvar > cvar_limit:
        conf_pct = confidence * 100
        detail = (
            f"Portfolio {conf_pct:.0f}% CVaR is {cvar:.2%}, exceeding the "
            f"{cvar_limit:.2%} limit (average loss on the worst "
            f"{(1 - confidence) * 100:.0f}% of days)."
        )
        return [
            TriggerEvent(
                timestamp=timestamp,
                condition=CONDITION_CVAR_BREACH,
                regime=str(regime_now),
                detail=detail,
                severity=SEVERITY_CRITICAL,
            )
        ]
    return []


def check_correlation_cluster(
    returns: pd.DataFrame,
    regime_now: str,
    timestamp: pd.Timestamp,
    threshold: float = 0.85,
    window: int = 60,
) -> list[TriggerEvent]:
    """Flag asset pairs whose trailing correlation has clustered too tightly.

    LOGIC: take the last `window` rows of the return matrix, compute the pairwise
    Pearson correlation matrix, and fire for every upper-triangle pair whose
    correlation exceeds `threshold` (default 0.85). Using only the trailing
    window keeps the estimate current rather than diluted by stale history.

    ECONOMICALLY: two holdings moving in near-lockstep provide no
    diversification — in a sell-off they fall together. A correlation cluster is
    hidden concentration risk that headline weights do not reveal, so surfacing
    it lets the user de-cluster before the next shock.

    One event per offending pair, naming both tickers and the correlation.
    """
    events: list[TriggerEvent] = []
    recent = returns.dropna(how="all").tail(window).dropna(axis=1, how="any")
    if recent.shape[0] < 2 or recent.shape[1] < 2:
        return events
    corr = recent.corr()
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = float(corr.iat[i, j])
            if rho > threshold:
                a, b = cols[i], cols[j]
                detail = (
                    f"{a}/{b} trailing {window}-day correlation is {rho:.2f}, "
                    f"above the {threshold:.2f} concentration threshold."
                )
                events.append(
                    TriggerEvent(
                        timestamp=timestamp,
                        condition=CONDITION_CORRELATION_CLUSTER,
                        regime=str(regime_now),
                        detail=detail,
                        severity=SEVERITY_WARNING,
                    )
                )
    return events


class RebalancingMonitor:
    """Bundles the four trigger checks behind a single ``evaluate`` call.

    Thresholds are configured once at construction; ``evaluate`` then runs only
    the checks whose inputs were supplied, so the same monitor serves the live
    dashboard (full inputs) and the backtester (whatever it has at step t).
    Every fired event is logged at WARNING for the structured log.
    """

    def __init__(
        self,
        *,
        regime_threshold: float = 0.3,
        drift_threshold: float = 0.05,
        cvar_limit: float = 0.03,
        cvar_confidence: float = 0.95,
        correlation_threshold: float = 0.85,
        correlation_window: int = 60,
    ) -> None:
        self.regime_threshold = regime_threshold
        self.drift_threshold = drift_threshold
        self.cvar_limit = cvar_limit
        self.cvar_confidence = cvar_confidence
        self.correlation_threshold = correlation_threshold
        self.correlation_window = correlation_window

    def evaluate(
        self,
        timestamp: pd.Timestamp,
        regime_now: str,
        *,
        posterior_prev: dict[str, float] | None = None,
        posterior_now: dict[str, float] | None = None,
        current_weights: dict[str, float] | None = None,
        target_weights: dict[str, float] | None = None,
        portfolio_returns: pd.Series | None = None,
        asset_returns: pd.DataFrame | None = None,
    ) -> list[TriggerEvent]:
        """Run all applicable checks and return a timestamp-sorted event list.

        Each check is run only when its required inputs are present, so callers
        can pass any subset. Events are sorted by (timestamp, condition) for a
        stable, deterministic order and logged as they are collected.
        """
        events: list[TriggerEvent] = []

        if posterior_prev is not None and posterior_now is not None:
            events.extend(
                check_regime_transition(
                    posterior_prev,
                    posterior_now,
                    regime_now,
                    timestamp,
                    threshold=self.regime_threshold,
                )
            )

        if current_weights is not None and target_weights is not None:
            events.extend(
                check_weight_drift(
                    current_weights,
                    target_weights,
                    regime_now,
                    timestamp,
                    threshold=self.drift_threshold,
                )
            )

        if portfolio_returns is not None:
            events.extend(
                check_cvar_breach(
                    portfolio_returns,
                    regime_now,
                    timestamp,
                    cvar_limit=self.cvar_limit,
                    confidence=self.cvar_confidence,
                )
            )

        if asset_returns is not None:
            events.extend(
                check_correlation_cluster(
                    asset_returns,
                    regime_now,
                    timestamp,
                    threshold=self.correlation_threshold,
                    window=self.correlation_window,
                )
            )

        events.sort(key=lambda e: (e.timestamp, e.condition))
        for event in events:
            logger.warning(
                "rebalancing trigger fired: condition=%s severity=%s regime=%s detail=%s",
                event.condition,
                event.severity,
                event.regime,
                event.detail,
            )
        return events


# --- Part B: explainable rationale engine ------------------------------------

# Assets we treat as defensive when justifying an *addition* in a stressed
# regime (long bonds, gold, and broad defensive sector / quality ETFs).
DEFENSIVE_ASSETS = frozenset({"TLT", "GLD", "BND", "IEF", "SHY", "XLU", "XLP", "VYM"})

# A risk contribution above this share is "high" enough to headline a reduction.
HIGH_RISK_CONTRIBUTION = 0.25


def _classify_direction(from_w: float, to_w: float, min_change: float) -> str:
    """Map a (from, to) weight pair to a direction label.

    0 -> positive is "add"; positive -> 0 is "exit"; a sub-`min_change` move is
    "hold"; otherwise "increase"/"reduce" by the sign of the delta.
    """
    delta = to_w - from_w
    if abs(delta) < min_change:
        return "hold"
    if from_w <= 0.0 < to_w:
        return "add"
    if from_w > 0.0 and to_w <= 0.0:
        return "exit"
    return "increase" if delta > 0 else "reduce"


def _format_move(ticker: str, direction: str, from_w: float, to_w: float) -> str:
    """The leading clause, e.g. 'Reduced NVDA from 25% to 14%'."""
    verb = {
        "increase": "Increased",
        "reduce": "Reduced",
        "add": "Added",
        "exit": "Exited",
        "hold": "Held",
    }[direction]
    if direction == "add":
        return f"{verb} {ticker} as a {to_w:.0%} position"
    if direction == "exit":
        return f"{verb} {ticker} from {from_w:.0%} to 0%"
    return f"{verb} {ticker} from {from_w:.0%} to {to_w:.0%}"


def _negative_corr_partner(
    ticker: str, correlations: pd.DataFrame | None, threshold: float = 0.0
) -> str | None:
    """Return a holding `ticker` is negatively correlated with, if any.

    Used to justify adding/increasing a diversifier: a negative correlation with
    an existing equity sleeve (e.g. SPY/TLT) means the position hedges drawdowns
    in the current regime.
    """
    if correlations is None or ticker not in correlations.columns:
        return None
    row = correlations[ticker].drop(labels=[ticker], errors="ignore")
    if row.empty:
        return None
    partner = row.idxmin()
    if float(row.loc[partner]) < threshold:
        return str(partner)
    return None


def _build_rationale(
    ticker: str,
    direction: str,
    from_w: float,
    to_w: float,
    *,
    regime: str,
    risk_contributions: dict[str, float] | None,
    feature_z: dict[str, float] | None,
    correlations: pd.DataFrame | None,
) -> str:
    """Compose the explanation, citing the strongest available driver.

    Selection logic (interpretability is mandatory per the spec):
      * reductions/exits cite a high risk contribution when one is available
        ("contributes X% of portfolio crisis risk");
      * additions/increases of defensive assets cite regime stress — a negative
        correlation partner, or an elevated HY-credit-spread z-score;
      * everything falls back to "to reduce portfolio variance under the current
        regime" so no recommendation is ever left unexplained.
    The from/to numbers and the regime always appear via the leading clause.
    """
    move = _format_move(ticker, direction, from_w, to_w)
    regime_phrase = f"the {regime} regime"

    # Reductions / exits: blame concentration if this asset is a big risk source.
    if direction in ("reduce", "exit") and risk_contributions:
        contrib = risk_contributions.get(ticker)
        if contrib is not None and contrib >= HIGH_RISK_CONTRIBUTION:
            risk_word = "crisis" if regime == Regime.CRISIS else "portfolio"
            return (
                f"{move} because it contributes {contrib:.0%} of {risk_word} risk "
                f"in {regime_phrase}."
            )

    # Additions / increases: defensive assets earn a regime-stress justification.
    if direction in ("add", "increase"):
        partner = _negative_corr_partner(ticker, correlations)
        if partner is not None:
            return (
                f"{move} because its correlation with {partner} is negative in "
                f"{regime_phrase}, so it cushions drawdowns."
            )
        if ticker in DEFENSIVE_ASSETS and feature_z:
            hy_z = feature_z.get("hy_spread_z")
            if hy_z is not None and hy_z > 0.5:
                return (
                    f"{move} because {regime_phrase} shows elevated credit stress "
                    f"(HY spread z-score: {hy_z:.1f})."
                )
            vix_z = feature_z.get("vix_z")
            if vix_z is not None and vix_z > 0.5:
                return (
                    f"{move} because {regime_phrase} shows elevated volatility "
                    f"(VIX z-score: {vix_z:.1f})."
                )

    # Generic, always-available fallback.
    if direction in ("reduce", "exit"):
        return f"{move} to cut tail risk and concentration under {regime_phrase}."
    return f"{move} to reduce portfolio variance under {regime_phrase}."


def build_recommendations(
    current: dict[str, float],
    recommended: dict[str, float],
    *,
    regime: str,
    risk_contributions: dict[str, float] | None = None,
    feature_z: dict[str, float] | None = None,
    correlations: pd.DataFrame | None = None,
    min_change: float = 0.01,
) -> list[Recommendation]:
    """Explain each weight change from `current` to `recommended`.

    For every ticker in either map we classify the move, skip sub-`min_change`
    holds, and build a rationale from whatever context was supplied (risk
    contributions, feature z-scores, regime correlations). The result is sorted
    by magnitude descending so the most impactful changes lead.

    If literally nothing moved beyond `min_change`, we return a single "hold"
    recommendation so the UI can state explicitly that no rebalance is advised
    rather than render an empty list.
    """
    tickers = set(current) | set(recommended)
    recs: list[Recommendation] = []
    for ticker in tickers:
        from_w = float(current.get(ticker, 0.0))
        to_w = float(recommended.get(ticker, 0.0))
        direction = _classify_direction(from_w, to_w, min_change)
        if direction == "hold":
            continue
        rationale = _build_rationale(
            ticker,
            direction,
            from_w,
            to_w,
            regime=regime,
            risk_contributions=risk_contributions,
            feature_z=feature_z,
            correlations=correlations,
        )
        recs.append(
            Recommendation(
                ticker=ticker,
                direction=direction,
                from_weight=from_w,
                to_weight=to_w,
                magnitude=abs(to_w - from_w),
                rationale=rationale,
            )
        )

    if not recs:
        # Nothing moved: state the no-op explicitly instead of an empty list.
        return [
            Recommendation(
                ticker="PORTFOLIO",
                direction="hold",
                from_weight=1.0,
                to_weight=1.0,
                magnitude=0.0,
                rationale=(
                    f"No rebalance advised: the current allocation already matches "
                    f"the optimal weights for the {regime} regime."
                ),
            )
        ]

    recs.sort(key=lambda r: r.magnitude, reverse=True)
    return recs
