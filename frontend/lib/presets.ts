// Mirrors backend/backend/analytics/portfolio/presets.py. Kept in the frontend
// so the Phase 1 UI can render preset descriptions before the backend
// /portfolios endpoint is wired (that ships in Phase 3).

export interface PresetPortfolio {
  key: string;
  name: string;
  description: string;
  weights: Record<string, number>;
}

export const PRESETS: PresetPortfolio[] = [
  {
    key: "concentrated_tech",
    name: "Concentrated Tech",
    description: "Single-sector, large-cap tech concentration. High market beta, high crisis CVaR contribution.",
    weights: { AAPL: 0.4, NVDA: 0.25, MSFT: 0.2, AMZN: 0.15 },
  },
  {
    key: "classic_60_40",
    name: "Classic 60/40",
    description: "60% SPY / 40% BND. The benchmark against which the regime-aware strategy is compared.",
    weights: { SPY: 0.6, BND: 0.4 },
  },
  {
    key: "growth_diversified",
    name: "Growth Diversified",
    description: "Growth equity, EM, real estate, gold, and some duration.",
    weights: { QQQ: 0.2, VTI: 0.15, IEMG: 0.15, VNQ: 0.15, GLD: 0.1, TLT: 0.1, HYG: 0.15 },
  },
  {
    key: "defensive",
    name: "Defensive",
    description: "High-dividend + defensive sectors + duration + gold. Low crisis sensitivity.",
    weights: { VYD: 0.3, XLU: 0.2, XLP: 0.2, TLT: 0.15, GLD: 0.15 },
  },
];
