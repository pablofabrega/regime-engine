"""Preset portfolios from the CLAUDE.md spec. Used to seed the demo.

Weights are the TARGET weights. Seeding materializes these as quantities at
the price on a fixed as-of date (default: 2024-01-02, the first trading day
of 2024) so all four portfolios have the same market value at seed time and
are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetPortfolio:
    key: str
    name: str
    description: str
    weights: dict[str, float]


PRESETS: list[PresetPortfolio] = [
    PresetPortfolio(
        key="concentrated_tech",
        name="Concentrated Tech",
        description=(
            "Single-sector, large-cap tech concentration. High market beta, "
            "high crisis CVaR contribution, minimal diversification."
        ),
        weights={"AAPL": 0.40, "NVDA": 0.25, "MSFT": 0.20, "AMZN": 0.15},
    ),
    PresetPortfolio(
        key="classic_60_40",
        name="Classic 60/40",
        description="60% US equity index (SPY) / 40% aggregate bonds (BND). The benchmark.",
        weights={"SPY": 0.60, "BND": 0.40},
    ),
    PresetPortfolio(
        key="growth_diversified",
        name="Growth Diversified",
        description=(
            "Diversified risk-on allocation with growth tilt, EM exposure, real "
            "estate, gold, and some duration for diversification."
        ),
        weights={
            "QQQ": 0.20,
            "VTI": 0.15,
            "IEMG": 0.15,
            "VNQ": 0.15,
            "GLD": 0.10,
            "TLT": 0.10,
            "HYG": 0.15,
        },
    ),
    PresetPortfolio(
        key="defensive",
        name="Defensive",
        description="High-dividend + defensive sectors + duration + gold. Low crisis sensitivity.",
        weights={"VYD": 0.30, "XLU": 0.20, "XLP": 0.20, "TLT": 0.15, "GLD": 0.15},
    ),
]
