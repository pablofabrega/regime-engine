"""BacktestService — runs the walk-forward backtest once and caches the result.

The backtest is expensive (walk-forward HMM refits + data fetches), so it is run
lazily on first request and memoized for the process lifetime. Equity curves are
downsampled to weekly points to keep the API payload small for charting.
"""

from __future__ import annotations

import logging
import threading

from backend.analytics.backtest.backtester import Backtester, BacktestResult

logger = logging.getLogger(__name__)


class BacktestService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached: dict | None = None

    def result(self) -> dict:
        with self._lock:
            if self._cached is not None:
                return self._cached
            logger.info("BacktestService: running walk-forward backtest (cold)")
            res = Backtester(n_restarts=4).run()
            self._cached = self._serialize(res)
            return self._cached

    @staticmethod
    def _serialize(res: BacktestResult) -> dict:
        # Weekly equity points (Fridays) keep the chart light.
        any_equity = next(iter(res.strategies.values())).equity
        weekly_idx = any_equity.resample("W-FRI").last().dropna().index
        dates = [d.date().isoformat() for d in weekly_idx]

        strategies = {}
        for name, s in res.strategies.items():
            eq = s.equity.reindex(weekly_idx).ffill()
            strategies[name] = {
                "metrics": s.metrics,
                "regime_conditional_sharpe": s.regime_conditional_sharpe,
                "equity_curve": [round(float(v), 4) for v in eq.tolist()],
            }
        regime_overlay = res.regime_labels.reindex(weekly_idx).ffill().tolist()
        return {
            "dates": dates,
            "strategies": strategies,
            "regime_overlay": regime_overlay,
            "notes": res.notes,
        }


_service: BacktestService | None = None


def get_backtest_service() -> BacktestService:
    global _service
    if _service is None:
        _service = BacktestService()
    return _service
