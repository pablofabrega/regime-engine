export type RegimeLabel = "risk_on" | "elevated" | "crisis";

export interface KeyDriver {
  feature: string;
  z_score: number;
  direction: "high" | "low";
}

export interface RegimeSnapshot {
  as_of: string;
  model: "baseline_threshold" | "baseline_kmeans";
  label: RegimeLabel;
  posterior: Record<RegimeLabel, number>;
  key_drivers: KeyDriver[];
  hy_spread_proxy_active: boolean;
}

export const REGIME_DISPLAY: Record<RegimeLabel, { title: string; tone: string; blurb: string }> = {
  risk_on: {
    title: "Risk-On",
    tone: "text-emerald-400",
    blurb: "Trending markets, tight credit, low realized volatility.",
  },
  elevated: {
    title: "Elevated / Transitional",
    tone: "text-amber-400",
    blurb: "Vol or credit stress is rising — defensive posture warranted.",
  },
  crisis: {
    title: "Crisis / Risk-Off",
    tone: "text-red-400",
    blurb: "Full risk-off regime: vol spiking, drawdowns active.",
  },
};

export const FEATURE_LABELS: Record<string, string> = {
  vol_20d_z: "SPY 20-day realized volatility",
  vix_z: "VIX level",
  momentum_20d_z: "SPY 20-day momentum",
  yield_curve_z: "10Y–2Y yield spread",
  hy_spread_z: "High-yield credit spread",
  spy_tlt_corr_z: "SPY/TLT correlation",
  drawdown_63d_z: "SPY 63-day drawdown",
  vix_level_z: "VIX z-score (sentiment proxy)",
};
