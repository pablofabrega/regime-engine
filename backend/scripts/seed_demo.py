"""Warm the analytical caches and pre-compute demo results.

Run once after setup to (a) build the feature/HMM bundle, (b) run the
walk-forward backtest, and (c) compute a risk + optimizer snapshot for each of
the four preset portfolios. Results are written to ``demo_snapshot.json`` so a
reviewer can see pre-computed output without waiting for the first cold request.

    python -m scripts.seed_demo
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from backend.services.analytics_engine import get_analytics_engine
from backend.services.backtest_service import get_backtest_service
from backend.services.portfolio_service import get_portfolio_service


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    engine = get_analytics_engine()
    svc = get_portfolio_service()

    print("Building feature/regime bundle (HMM fit + baselines)...")
    current = engine.current_regime("hmm")
    print(f"  current regime (HMM): {current['label']}  posterior={current['posterior']}")

    snapshot: dict = {"current_regime": current, "portfolios": {}}

    for p in svc.list_portfolios():
        print(f"Pre-computing risk + optimizer for '{p.id}'...")
        risk = svc.risk(p.id)
        opt = svc.optimize(p.id, objective="min_variance", risk_preference="balanced")
        snapshot["portfolios"][p.id] = {
            "name": p.name,
            "cvar_95_hist": risk["cvar_95_hist"],
            "vol_conditional": risk["vol_annual_conditional"],
            "vol_unconditional": risk["vol_annual_unconditional"],
            "hhi": risk["concentration"]["hhi"],
            "top_recommendations": [r["rationale"] for r in opt["recommendations"][:3]],
        }

    print("Running walk-forward backtest (this is the slow part)...")
    bt = get_backtest_service().result()
    snapshot["backtest"] = {
        "dates_span": [bt["dates"][0], bt["dates"][-1]],
        "strategies": {
            name: s["metrics"] for name, s in bt["strategies"].items()
        },
        "notes": bt["notes"],
    }

    out = Path("demo_snapshot.json")
    out.write_text(json.dumps(snapshot, indent=2, default=str))
    print(f"\nWrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
