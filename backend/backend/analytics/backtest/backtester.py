"""Walk-forward backtester (Module 7).

Compares three strategies over the out-of-sample period (2019-present) on real
daily ETF returns:

  * static_60_40 — SPY 60% / BND 40%, rebalanced quarterly (the benchmark).
  * equal_weight — 1/N across the backtest universe, rebalanced monthly.
  * regime_aware — a posterior-weighted blend of an aggressive sleeve (held in
    risk-on), a neutral sleeve (elevated) and a defensive sleeve (crisis),
    rebalanced monthly using ONLY the regime estimate available the prior day.

The non-negotiable rule: NO LOOKAHEAD
-------------------------------------
At every decision date t, the regime model may use data only up to t-1.
Concretely:

  1. The HMM is *re-fit* on a walk-forward schedule (quarterly). Each refit at
     boundary r trains exclusively on feature rows with index < r, and we
     ``assert`` that invariant before using the model — a failed assertion stops
     the backtest, as the protocol requires.
  2. Regimes are read from the FILTERED (online) posterior, never the smoothed
     decoder, so the regime estimate at t never depends on future observations.
  3. The strategy applies the regime estimate from t-1 to size the portfolio for
     day t (``posterior.shift(1)``), and the day-t return uses the weights held
     going into day t.

Transaction costs
-----------------
This backtester reports *gross* returns and a separate annualized turnover
figure. It does NOT deduct commissions or slippage — a deliberate
simplification. The honest read: the regime-aware strategy turns over more than
static 60/40, so its net-of-cost edge is smaller than the gross figures suggest;
turnover is reported precisely so a reader can haircut the results themselves.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from backend.analytics.regimes.hmm import HMMRegimeModel
from backend.analytics.regimes.labels import REGIME_ORDER, Regime
from backend.analytics.risk.drawdown import max_drawdown, max_drawdown_recovery_days

logger = logging.getLogger(__name__)

TRADING_DAYS = 252

# Fixed, liquid universe so the backtest is fully reproducible. All of these
# trade continuously over the 2019+ out-of-sample window.
BACKTEST_UNIVERSE = ["SPY", "BND", "TLT", "GLD", "HYG"]

# Regime-aware sleeves (target weights within the universe). The strategy blends
# these by the current regime posterior. Aggressive leans equity/credit;
# defensive flees to Treasuries and gold; neutral is a balanced middle.
SLEEVE_AGGRESSIVE = {"SPY": 0.80, "HYG": 0.20}
SLEEVE_NEUTRAL = {"SPY": 0.40, "BND": 0.30, "TLT": 0.20, "GLD": 0.10}
SLEEVE_DEFENSIVE = {"TLT": 0.50, "GLD": 0.30, "BND": 0.20}


@dataclass
class StrategyResult:
    name: str
    equity: pd.Series  # equity curve, starts at 1.0
    returns: pd.Series  # daily portfolio returns
    weights: pd.DataFrame  # held weights over time
    metrics: dict[str, float]
    regime_conditional_sharpe: dict[str, float]


@dataclass
class BacktestResult:
    strategies: dict[str, StrategyResult]
    regime_labels: pd.Series  # walk-forward hard regime per OOS day
    posteriors: pd.DataFrame  # walk-forward filtered posteriors
    notes: list[str] = field(default_factory=list)


# --- pure simulation core (no data dependencies; unit-tested directly) -------


def simulate(
    returns: pd.DataFrame,
    targets: dict[pd.Timestamp, dict[str, float]],
    name: str = "strategy",
) -> tuple[pd.Series, pd.Series, pd.DataFrame, float]:
    """Simulate a buy-and-hold-with-rebalancing strategy.

    returns  — daily simple returns, dates x assets (the OOS window).
    targets  — {date: target weights} effective at the START of that date
               (i.e. the rebalance executed at the prior close). Weights drift
               with returns between rebalance dates.

    Returns (equity_curve, daily_returns, weights_history, one_way_turnover).
    The day-t portfolio return uses the weights held going into day t, so it
    never depends on returns after t (verified by a prefix-stability test).
    """
    assets = list(returns.columns)
    dates = returns.index
    w = pd.Series(0.0, index=assets)
    invested = False
    total_turnover = 0.0

    equity_vals: list[float] = []
    ret_vals: list[float] = []
    weight_rows: list[pd.Series] = []
    equity = 1.0

    for t in dates:
        if t in targets:
            target = pd.Series(targets[t], index=assets).fillna(0.0)
            if invested:
                total_turnover += float(np.abs(target - w).sum())
            w = target
            invested = True

        r_t = returns.loc[t].fillna(0.0)
        ret = float((w * r_t).sum()) if invested else 0.0
        equity *= 1.0 + ret

        equity_vals.append(equity)
        ret_vals.append(ret)
        weight_rows.append(w.copy())

        # Drift weights to end-of-day for tomorrow's open.
        if invested:
            grown = w * (1.0 + r_t)
            tot = grown.sum()
            w = grown / tot if tot > 0 else w

    equity_s = pd.Series(equity_vals, index=dates, name=f"{name}_equity")
    ret_s = pd.Series(ret_vals, index=dates, name=f"{name}_return")
    weights_df = pd.DataFrame(weight_rows, index=dates)
    return equity_s, ret_s, weights_df, total_turnover


# --- performance metrics -----------------------------------------------------


def performance_metrics(
    equity: pd.Series,
    returns: pd.Series,
    rf_daily: pd.Series,
    turnover_total: float,
) -> dict[str, float]:
    """Standard performance stats. Sharpe uses the 3M T-bill as the risk-free
    rate; Calmar = annualized return / |max drawdown|; turnover is annualized."""
    n = len(returns)
    years = n / TRADING_DAYS if n else float("nan")
    # The equity curve starts from initial capital of 1.0 and already includes
    # day 0's return in equity.iloc[0], so cumulative/annualized return must be
    # measured against 1.0 — dividing by equity.iloc[0] would drop the first day.
    cum = float(equity.iloc[-1] - 1.0) if n else float("nan")
    ann_ret = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years else float("nan")
    ann_vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    rf = rf_daily.reindex(returns.index).ffill().fillna(0.0)
    excess = returns - rf
    sd = returns.std(ddof=1)
    sharpe = float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")
    mdd = max_drawdown(equity)
    recovery = max_drawdown_recovery_days(equity)
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 else float("nan")
    return {
        "cumulative_return": cum,
        "annualized_return": ann_ret,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": float(mdd),
        "recovery_days": float(recovery) if recovery is not None else float("nan"),
        "calmar": calmar,
        "annualized_turnover": float(turnover_total / years) if years else float("nan"),
    }


def regime_conditional_sharpe(
    returns: pd.Series, regime_labels: pd.Series, rf_daily: pd.Series
) -> dict[str, float]:
    """Annualized Sharpe computed separately within each regime's days.

    Answers "how did this strategy do specifically during crisis regimes?" —
    the headline annualized number can hide that a strategy made all its money
    in risk-on and bled in crisis."""
    rf = rf_daily.reindex(returns.index).ffill().fillna(0.0)
    out: dict[str, float] = {}
    labels = regime_labels.reindex(returns.index)
    for regime in REGIME_ORDER:
        mask = (labels == regime.value).values
        r = returns[mask]
        sd = r.std(ddof=1)
        if len(r) > 5 and sd > 0:
            excess = r - rf[mask]
            out[regime.value] = float(excess.mean() / sd * np.sqrt(TRADING_DAYS))
        else:
            out[regime.value] = float("nan")
    return out


# --- walk-forward regime estimation (the no-lookahead engine) ----------------


class WalkForwardRegime:
    """Produces filtered, no-lookahead regime estimates over the OOS window by
    re-fitting the HMM on a rolling schedule.

    Each refit trains only on data strictly before the refit boundary, asserted
    explicitly. Between refits, the fixed model filters forward day by day."""

    def __init__(self, n_restarts: int = 4, retrain_freq: str = "QS") -> None:
        self.n_restarts = n_restarts
        self.retrain_freq = retrain_freq  # 'QS' quarter-start, 'MS' month-start

    def compute(
        self, features: pd.DataFrame, oos_start: pd.Timestamp, oos_end: pd.Timestamp
    ) -> tuple[pd.DataFrame, pd.Series]:
        feat_oos_index = features.loc[oos_start:oos_end].index
        if len(feat_oos_index) == 0:
            raise RuntimeError("no OOS feature rows in the requested window")

        boundaries = self._retrain_boundaries(feat_oos_index)
        posterior_chunks: list[pd.DataFrame] = []
        for i, r in enumerate(boundaries):
            next_r = (
                boundaries[i + 1] if i + 1 < len(boundaries) else (oos_end + pd.Timedelta(days=1))
            )
            # Train strictly on data before this boundary.
            model = HMMRegimeModel(
                n_restarts=self.n_restarts, train_end=r - pd.Timedelta(days=1)
            ).fit(features)
            # ---- NO-LOOKAHEAD ASSERTION (protocol-mandated) ----
            assert model._train_index.max() < r, (
                f"lookahead: HMM trained on {model._train_index.max()} >= boundary {r}"
            )
            # Filter forward over the prefix up to next_r; each row uses only past data.
            filt = model.filtered_posteriors(features.loc[: next_r - pd.Timedelta(days=1)])
            chunk = filt.loc[(filt.index >= r) & (filt.index < next_r)]
            posterior_chunks.append(chunk)

        posteriors = pd.concat(posterior_chunks).reindex(feat_oos_index).dropna(how="all")
        labels = posteriors.idxmax(axis=1).rename("regime")
        return posteriors, labels

    def _retrain_boundaries(self, oos_index: pd.DatetimeIndex) -> list[pd.Timestamp]:
        """First OOS trading day, then each period start, mapped to the first
        trading day on/after that period start."""
        starts = pd.date_range(oos_index.min(), oos_index.max(), freq=self.retrain_freq)
        boundaries: list[pd.Timestamp] = [oos_index.min()]
        for s in starts:
            pos = oos_index.searchsorted(s)
            if pos < len(oos_index):
                d = oos_index[pos]
                if d not in boundaries:
                    boundaries.append(d)
        return sorted(boundaries)


# --- target-weight builders for each strategy --------------------------------


def _rebalance_dates(index: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """First trading day of the window, then the first trading day of each
    `freq` period (e.g. 'QS' quarterly, 'MS' monthly)."""
    out = [index.min()]
    for s in pd.date_range(index.min(), index.max(), freq=freq):
        pos = index.searchsorted(s)
        if pos < len(index) and index[pos] not in out:
            out.append(index[pos])
    return sorted(out)


def static_60_40_targets(index: pd.DatetimeIndex) -> dict[pd.Timestamp, dict[str, float]]:
    target = {"SPY": 0.60, "BND": 0.40}
    return {d: dict(target) for d in _rebalance_dates(index, "QS")}


def equal_weight_targets(
    index: pd.DatetimeIndex, assets: list[str]
) -> dict[pd.Timestamp, dict[str, float]]:
    w = 1.0 / len(assets)
    target = {a: w for a in assets}
    return {d: dict(target) for d in _rebalance_dates(index, "MS")}


def regime_aware_targets(
    index: pd.DatetimeIndex, posteriors: pd.DataFrame
) -> dict[pd.Timestamp, dict[str, float]]:
    """Monthly rebalance to a posterior-weighted blend of the three sleeves,
    using the posterior from the PRIOR trading day (shift(1)) — no lookahead."""
    sleeves = {
        Regime.RISK_ON.value: SLEEVE_AGGRESSIVE,
        Regime.ELEVATED.value: SLEEVE_NEUTRAL,
        Regime.CRISIS.value: SLEEVE_DEFENSIVE,
    }
    prior = posteriors.shift(1)
    targets: dict[pd.Timestamp, dict[str, float]] = {}
    for d in _rebalance_dates(index, "MS"):
        if d not in prior.index or prior.loc[d].isna().all():
            continue
        p = prior.loc[d]
        blended: dict[str, float] = {}
        for regime_value, sleeve in sleeves.items():
            weight = float(p.get(regime_value, 0.0))
            for ticker, sw in sleeve.items():
                blended[ticker] = blended.get(ticker, 0.0) + weight * sw
        total = sum(blended.values())
        if total > 0:
            blended = {k: v / total for k, v in blended.items()}
            targets[d] = blended
    return targets


# --- orchestrator ------------------------------------------------------------


class Backtester:
    """Wires real data into the walk-forward engine and the three strategies."""

    def __init__(self, n_restarts: int = 4) -> None:
        self.n_restarts = n_restarts

    def run(
        self,
        oos_start: date = date(2019, 1, 1),
        oos_end: date | None = None,
    ) -> BacktestResult:
        from backend.analytics.data_providers import get_data_provider
        from backend.analytics.data_providers.cache import HistoricalDataFetcher
        from backend.analytics.data_providers.returns import simple_returns
        from backend.analytics.features.pipeline import FeatureBuilder

        oos_end = oos_end or date.today()
        oos_start_ts = pd.Timestamp(oos_start)
        oos_end_ts = pd.Timestamp(oos_end)

        # Features need history before OOS for the z-score warmup and HMM training.
        feat_start = date(2004, 1, 1)
        features = FeatureBuilder().build(feat_start, oos_end)

        fetcher = HistoricalDataFetcher(get_data_provider())
        price_frames = {}
        for ticker in BACKTEST_UNIVERSE:
            df = fetcher.fetch(ticker, feat_start, oos_end)
            if not df.empty:
                price_frames[ticker] = df["adj_close"].rename(ticker)
        prices = pd.concat(price_frames.values(), axis=1).sort_index()
        returns_all = simple_returns(prices)
        returns_oos = returns_all.loc[oos_start_ts:oos_end_ts].dropna(how="all")

        # Risk-free: 3M T-bill (annualized %) -> daily. If FRED is unreachable we
        # degrade gracefully to a 0% rate and surface the caveat, rather than
        # failing the whole backtest on a transient network error.
        rf_daily, rf_note = self._risk_free_daily(feat_start, oos_end, returns_oos.index)

        # Walk-forward, no-lookahead regimes.
        posteriors, labels = WalkForwardRegime(n_restarts=self.n_restarts).compute(
            features, oos_start_ts, oos_end_ts
        )
        labels = labels.reindex(returns_oos.index).ffill()

        strategies = {
            "static_60_40": static_60_40_targets(returns_oos.index),
            "equal_weight": equal_weight_targets(returns_oos.index, list(returns_oos.columns)),
            "regime_aware": regime_aware_targets(returns_oos.index, posteriors),
        }

        results: dict[str, StrategyResult] = {}
        for name, targets in strategies.items():
            equity, rets, weights, turnover = simulate(returns_oos, targets, name)
            metrics = performance_metrics(equity, rets, rf_daily, turnover)
            rcs = regime_conditional_sharpe(rets, labels, rf_daily)
            results[name] = StrategyResult(
                name=name,
                equity=equity,
                returns=rets,
                weights=weights,
                metrics=metrics,
                regime_conditional_sharpe=rcs,
            )

        notes = self._narrative(results, labels)
        notes.extend(self._statistical_notes(results, rf_daily))
        if rf_note:
            notes.append(rf_note)
        return BacktestResult(
            strategies=results, regime_labels=labels, posteriors=posteriors, notes=notes
        )

    @staticmethod
    def _risk_free_daily(
        feat_start: date, oos_end: date, index: pd.DatetimeIndex
    ) -> tuple[pd.Series, str | None]:
        """Daily risk-free rate from FRED's 3M T-bill, or a graceful 0% fallback.

        Returns (rf_daily_series, caveat_note). On any fetch failure we log a
        warning, return a zero series aligned to `index`, and hand back a caveat
        string so the result surfaces that Sharpe used rf=0."""
        from backend.analytics.data_providers.macro import MacroDataFetcher

        try:
            rf_annual = MacroDataFetcher().fetch("DGS3MO", feat_start, oos_end)
            if rf_annual.empty:
                raise RuntimeError("DGS3MO returned no observations")
            rf_daily = (rf_annual / 100.0 / TRADING_DAYS).reindex(index).ffill().fillna(0.0)
            return rf_daily, None
        except Exception as exc:
            logger.warning("risk-free series unavailable (%s) — Sharpe uses rf=0", exc)
            note = (
                "Risk-free series (FRED DGS3MO) was unavailable; Sharpe ratios are "
                "computed against a 0% risk-free rate."
            )
            return pd.Series(0.0, index=index), note

    @staticmethod
    def _statistical_notes(results: dict[str, StrategyResult], rf_daily: pd.Series) -> list[str]:
        """Significance test, bootstrap CI, and cost adjustment for the headline
        regime-aware vs static-60/40 comparison, phrased for the backtest page."""
        from backend.analytics.backtest.statistics import (
            block_bootstrap_sharpe_ci,
            breakeven_cost_bps,
            net_annualized_return,
            sharpe_difference_test,
        )

        notes: list[str] = []
        if "regime_aware" not in results or "static_60_40" not in results:
            return notes
        ra = results["regime_aware"]
        bench = results["static_60_40"]

        try:
            t = sharpe_difference_test(ra.returns, bench.returns, rf_daily)
            if t.p_value > 0.05:
                verdict = "not statistically distinguishable from"
            elif t.diff_annualized < 0:
                verdict = "significantly below"
            else:
                verdict = "significantly above"
            notes.append(
                f"Regime-aware Sharpe {t.sharpe_a:.2f} vs {t.sharpe_b:.2f} for static 60/40: "
                f"the difference is {verdict} the benchmark (Jobson-Korkie-Memmel "
                f"z={t.z_stat:.2f}, p={t.p_value:.2f}, n={t.n_obs}). A single out-of-sample "
                "path cannot separate skill from luck below that p-value."
            )
        except ValueError:
            pass

        try:
            ci = block_bootstrap_sharpe_ci(ra.returns, rf_daily)
            notes.append(
                f"Regime-aware annualized Sharpe {ci.point:.2f}, 95% block-bootstrap CI "
                f"[{ci.low:.2f}, {ci.high:.2f}]; the interval width shows how little a single "
                "sample pins down risk-adjusted performance."
            )
        except ValueError:
            pass

        cost_bps = 10.0
        ra_net = net_annualized_return(
            ra.metrics["annualized_return"], ra.metrics["annualized_turnover"], cost_bps
        )
        bench_net = net_annualized_return(
            bench.metrics["annualized_return"], bench.metrics["annualized_turnover"], cost_bps
        )
        be = breakeven_cost_bps(
            ra.metrics["annualized_return"],
            bench.metrics["annualized_return"],
            ra.metrics["annualized_turnover"],
            bench.metrics["annualized_turnover"],
        )
        be_txt = f"{be:.0f} bps" if np.isfinite(be) else "n/a (regime-aware does not trade more)"
        notes.append(
            f"At an assumed {cost_bps:.0f} bps per unit of turnover, net annualized return is "
            f"{ra_net:+.1%} (regime-aware) vs {bench_net:+.1%} (60/40); break-even trading cost "
            f"is {be_txt}."
        )
        return notes

    @staticmethod
    def _narrative(results: dict[str, StrategyResult], labels: pd.Series) -> list[str]:
        """Where regime-aware logic helped vs hurt, stated honestly."""
        notes: list[str] = []
        if "regime_aware" not in results or "static_60_40" not in results:
            return notes
        ra = results["regime_aware"]
        bench = results["static_60_40"]

        crisis_mask = (labels == Regime.CRISIS.value).reindex(ra.returns.index).fillna(False)
        if crisis_mask.any():
            ra_crisis = float((1 + ra.returns[crisis_mask]).prod() - 1)
            bench_crisis = float((1 + bench.returns[crisis_mask]).prod() - 1)
            verb = "outperformed" if ra_crisis > bench_crisis else "underperformed"
            notes.append(
                f"During crisis-regime days, regime-aware returned {ra_crisis:+.1%} vs "
                f"{bench_crisis:+.1%} for static 60/40 — it {verb} when it mattered most."
            )
        riskon_mask = (labels == Regime.RISK_ON.value).reindex(ra.returns.index).fillna(False)
        if riskon_mask.any():
            ra_on = float((1 + ra.returns[riskon_mask]).prod() - 1)
            bench_on = float((1 + bench.returns[riskon_mask]).prod() - 1)
            if ra_on < bench_on:
                notes.append(
                    f"In risk-on regimes the defensive blend cost return: regime-aware "
                    f"{ra_on:+.1%} vs static 60/40 {bench_on:+.1%} — the price of insurance."
                )
        ra_to = ra.metrics["annualized_turnover"]
        bench_to = bench.metrics["annualized_turnover"]
        notes.append(
            "Returns are gross of transaction costs; regime-aware turnover is "
            f"{ra_to:.1f}x/yr vs {bench_to:.1f}x for 60/40, so its net edge is "
            "smaller than shown."
        )
        return notes


def main() -> int:
    """Run the real-data backtest and print a summary table (sanity / demo)."""
    import logging as _logging

    _logging.basicConfig(level=_logging.WARNING)
    print("Running walk-forward backtest (real data, OOS 2019+)...")
    result = Backtester(n_restarts=4).run(oos_start=date(2019, 1, 1))

    metric_keys = [
        "cumulative_return",
        "annualized_return",
        "annualized_vol",
        "sharpe",
        "max_drawdown",
        "calmar",
        "annualized_turnover",
    ]
    rows = []
    for name, res in result.strategies.items():
        row = {"strategy": name, **{k: res.metrics[k] for k in metric_keys}}
        row["crisis_sharpe"] = res.regime_conditional_sharpe.get(Regime.CRISIS.value, float("nan"))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("strategy")
    print("\n=== Backtest performance (gross of costs) ===")
    with pd.option_context("display.width", 200):
        print(table.to_string(float_format=lambda x: f"{x:0.3f}"))

    print("\n=== Walk-forward regime mix (OOS days) ===")
    mix = result.regime_labels.value_counts(normalize=True)
    print(mix.to_string(float_format=lambda x: f"{x:0.3f}"))

    print("\n=== Narrative ===")
    for note in result.notes:
        print(" -", note)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
