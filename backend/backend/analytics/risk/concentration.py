"""Portfolio concentration metrics — Herfindahl, effective N, top-N weights.

All functions take a weights vector (np.ndarray or pd.Series) that is expected
to sum to approximately 1. They are fully vectorized; weights are coerced to a
1-D numpy array internally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_array(weights: np.ndarray | pd.Series) -> np.ndarray:
    """Coerce a weights input to a flat float numpy array."""
    if isinstance(weights, pd.Series):
        weights = weights.to_numpy()
    return np.asarray(weights, dtype=float).reshape(-1)


def herfindahl_index(weights: np.ndarray | pd.Series) -> float:
    """Herfindahl-Hirschman Index (HHI) of portfolio concentration.

    FORMULA: HHI = sum_i w_i^2.

    RANGE: for n holdings, HHI is bounded in [1/n, 1]:
        - 1/n  -> perfectly diversified (every weight equal),
        - 1    -> fully concentrated (a single 100% holding).

    ECONOMICALLY: squaring over-weights large positions, so HHI rises sharply as
    capital piles into a few names. It is the standard concentration gauge
    (also used by regulators for market concentration).
    """
    w = _as_array(weights)
    if w.size == 0:
        return 0.0
    return float(np.sum(w**2))


def effective_number_of_holdings(weights: np.ndarray | pd.Series) -> float:
    """Effective number of holdings = 1 / HHI.

    FORMULA: N_eff = 1 / sum_i w_i^2.

    ECONOMICALLY: the count of EQUAL-WEIGHT positions that would produce the same
    HHI. A 100-name portfolio dominated by a few mega-positions might have an
    effective N of only ~8 — a more intuitive read of true diversification than
    the raw holding count.
    """
    hhi = herfindahl_index(weights)
    if hhi <= 0.0:
        return 0.0
    return 1.0 / hhi


def top_n_weight(weights: np.ndarray | pd.Series, n: int) -> float:
    """Sum of the n largest weights.

    FORMULA: sum of the top-n order statistics of |w|. If n exceeds the number
    of holdings, all weights are summed (n is clamped).

    ECONOMICALLY: a direct read of how much capital sits in the largest
    positions — the simplest answer to "how exposed am I to my biggest bets".
    """
    w = _as_array(weights)
    if w.size == 0:
        return 0.0
    n = min(n, w.size)
    # Partial sort: take the n largest values (descending) and sum them.
    largest = np.sort(w)[::-1][:n]
    return float(np.sum(largest))


def concentration_ratio(weights: np.ndarray | pd.Series) -> dict:
    """Bundle the headline concentration metrics into one dict.

    Returns HHI, effective number of holdings, and top-1 / top-3 / top-5 weight
    sums (each clamped if the portfolio has fewer holdings than n).

    ECONOMICALLY: a one-call concentration snapshot for the UI's HHI gauge and
    top-N bar chart, answering "how concentrated is this portfolio" from several
    complementary angles.
    """
    return {
        "hhi": herfindahl_index(weights),
        "effective_n": effective_number_of_holdings(weights),
        "top_1": top_n_weight(weights, 1),
        "top_3": top_n_weight(weights, 3),
        "top_5": top_n_weight(weights, 5),
    }
