"""Canonical regime labels used everywhere in the project.

We deliberately use three regimes across every model:
  - risk_on     — trending, low-vol, tight credit
  - elevated    — transitional / defensive; vol or credit stress rising
  - crisis      — full risk-off; vol spike and drawdown active

Keeping labels consistent lets the UI overlay baseline vs HMM on the same axis.
"""

from __future__ import annotations

from enum import StrEnum


class Regime(StrEnum):
    RISK_ON = "risk_on"
    ELEVATED = "elevated"
    CRISIS = "crisis"


REGIME_ORDER = [Regime.RISK_ON, Regime.ELEVATED, Regime.CRISIS]
