"""Drawdown analytics — depth, episodes, recovery, and time under water.

A drawdown is the fractional decline of an equity (or price) curve from its
running peak. These functions all derive from a single vectorized drawdown
series; episode-level tables iterate over the (few) episodes, which is fine —
the per-period work stays vectorized.

SIGN CONVENTION: drawdowns are NON-POSITIVE. A 12% peak-to-trough decline is
reported as -0.12. ``max_drawdown`` is therefore the most-negative value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown_series(prices_or_equity: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak at every date.

    FORMULA:
        DD_t = P_t / cummax(P)_t - 1        (<= 0)

    cummax is the highest level reached up to and including t, so DD_t is 0 at
    new highs and negative whenever the curve sits below a prior peak. Fully
    vectorized; works on a raw price series or a strategy equity curve.

    ECONOMICALLY: the experienced loss of an investor who bought at the worst
    (peak) moment so far — the felt pain of holding, distinct from volatility.
    """
    running_max = prices_or_equity.cummax()
    return prices_or_equity / running_max - 1.0


def max_drawdown(equity: pd.Series) -> float:
    """Maximum (most negative) drawdown over the whole series.

    FORMULA: min_t DD_t where DD_t = P_t / cummax(P)_t - 1.

    ECONOMICALLY: the worst peak-to-trough loss an investor would have endured —
    the headline tail-risk number for a strategy and the denominator of the
    Calmar ratio.
    """
    dd = drawdown_series(equity)
    return float(dd.min()) if not dd.empty else 0.0


def drawdown_table(equity: pd.Series) -> pd.DataFrame:
    """Tabulate every drawdown episode, one row per episode, sorted by depth.

    An episode runs from the date the curve first dips below a peak (the peak
    date is the prior new-high date) through its trough to the recovery date —
    the first date the curve reclaims the prior peak. The final episode may be
    unrecovered, in which case recovery_date is NaT and recovery_length is NA.

    Columns:
        peak_date, trough_date, recovery_date,
        depth (negative), drawdown_length, recovery_length

    Lengths are counted in index steps (periods): drawdown_length is peak ->
    trough; recovery_length is trough -> recovery.

    ECONOMICALLY: separates "how deep" from "how long", which matters because a
    shallow but multi-year drawdown can be more punishing to hold than a sharp,
    quickly-recovered one.
    """
    cols = [
        "peak_date",
        "trough_date",
        "recovery_date",
        "depth",
        "drawdown_length",
        "recovery_length",
    ]
    dd = drawdown_series(equity)
    if dd.empty:
        return pd.DataFrame(columns=cols)

    # Vectorized: a new episode starts when we transition from "at a peak"
    # (dd == 0) into being below water (dd < 0). underwater[i] is True when the
    # curve is below its prior peak at index i.
    underwater = (dd < 0).to_numpy()
    idx = dd.index

    episodes: list[dict] = []
    in_episode = False
    start_pos = 0
    for pos in range(len(dd)):
        if underwater[pos] and not in_episode:
            in_episode = True
            start_pos = pos  # first underwater step; peak is the bar before it
        elif not underwater[pos] and in_episode:
            # Curve has reclaimed the prior peak at `pos` -> episode recovered.
            episodes.append(_build_episode(dd, idx, start_pos, recovery_pos=pos))
            in_episode = False
    if in_episode:
        # Trailing, still-unrecovered drawdown.
        episodes.append(_build_episode(dd, idx, start_pos, recovery_pos=None))

    if not episodes:
        return pd.DataFrame(columns=cols)
    table = pd.DataFrame(episodes, columns=cols)
    return table.sort_values("depth").reset_index(drop=True)


def _build_episode(
    dd: pd.Series, idx: pd.Index, start_pos: int, recovery_pos: int | None
) -> dict:
    """Assemble one episode record from the drawdown series positions.

    `start_pos` is the first underwater bar; the peak is the bar immediately
    before it (clamped at 0). `recovery_pos`, if given, is the first bar back at
    the prior peak. The trough is the most-negative bar within the episode.
    """
    peak_pos = max(0, start_pos - 1)
    end_pos = recovery_pos if recovery_pos is not None else len(dd) - 1
    # Trough is the argmin of the drawdown over the underwater span [start, end).
    span = dd.iloc[start_pos:end_pos]
    trough_offset = int(np.argmin(span.to_numpy()))
    trough_pos = start_pos + trough_offset

    recovery_date = idx[recovery_pos] if recovery_pos is not None else pd.NaT
    recovery_length = (
        recovery_pos - trough_pos if recovery_pos is not None else pd.NA
    )
    return {
        "peak_date": idx[peak_pos],
        "trough_date": idx[trough_pos],
        "recovery_date": recovery_date,
        "depth": float(dd.iloc[trough_pos]),
        "drawdown_length": trough_pos - peak_pos,
        "recovery_length": recovery_length,
    }


def max_drawdown_recovery_days(equity: pd.Series) -> int | None:
    """Recovery length (index steps) of the DEEPEST drawdown episode.

    Returns the number of periods from the deepest trough back to the prior
    peak. Returns None if the series has no drawdown, or if the deepest
    drawdown has not yet recovered.

    ECONOMICALLY: "how long was the investor stuck below the high-water mark
    after the worst loss" — the recovery half of the Calmar / pain story.
    """
    table = drawdown_table(equity)
    if table.empty:
        return None
    deepest = table.iloc[0]  # sorted ascending by depth -> most negative first
    rec = deepest["recovery_length"]
    if pd.isna(rec):
        return None
    return int(rec)


def time_under_water(equity: pd.Series) -> float:
    """Fraction of periods the curve spent below a prior peak.

    FORMULA: mean(1{DD_t < 0}) over all periods, in [0, 1].

    ECONOMICALLY: the share of the holding period spent in a drawdown. A high
    value means the strategy rarely makes new highs — a measure of how
    persistently uncomfortable it is to hold, complementary to max drawdown's
    depth.
    """
    dd = drawdown_series(equity)
    if dd.empty:
        return 0.0
    return float((dd < 0).mean())
