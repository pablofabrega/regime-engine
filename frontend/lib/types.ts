// Shared types mirroring the FastAPI Pydantic response models.

export type RegimeLabel = "risk_on" | "elevated" | "crisis";
export const REGIMES: RegimeLabel[] = ["risk_on", "elevated", "crisis"];

export type RegimeModelName = "baseline_threshold" | "baseline_kmeans" | "hmm";

export interface KeyDriver {
  feature: string;
  z_score: number;
  direction: "high" | "low";
}

export interface RegimeSnapshot {
  as_of: string;
  model: RegimeModelName;
  label: RegimeLabel;
  posterior: Record<RegimeLabel, number>;
  key_drivers: KeyDriver[];
  hy_spread_proxy_active: boolean;
}

export interface RegimeHistory {
  dates: string[];
  hmm_posteriors: Record<RegimeLabel, number[]>;
  hmm_viterbi: (string | null)[];
  baseline_threshold: (string | null)[];
  baseline_kmeans: (string | null)[];
}

export interface SimilarPeriod {
  date: string;
  similarity: number;
  regime_hmm: string;
}

export interface HMMSummary {
  transition_matrix: Record<string, Record<string, number>>;
  emission_means: Record<string, Record<string, number>>;
  stationary_distribution: Record<string, number>;
  expected_durations: Record<string, number>;
  train_start: string;
  train_end: string;
  n_train_obs: number;
}

export interface CovarianceMatrix {
  regime: string;
  assets: string[];
  correlation: number[][];
  n_obs: number;
  fell_back: boolean;
}

export interface Holding {
  ticker: string;
  weight: number;
  sector: string | null;
  asset_class: string | null;
}

export interface PortfolioSummary {
  id: string;
  name: string;
  description: string;
  holdings: Holding[];
}

export interface FamaFrench {
  alpha: number;
  alpha_tstat: number;
  beta: Record<string, number>;
  tstat: Record<string, number>;
  r_squared: number;
  n_observations: number;
}

export interface PortfolioAnalytics {
  id: string;
  name: string;
  description: string;
  holdings: Holding[];
  sector_weights: Record<string, number>;
  conditional_vol_annual: number;
  unconditional_vol_annual: number;
  current_regime_posterior: Record<RegimeLabel, number>;
  fama_french: FamaFrench | null;
}

export interface Concentration {
  hhi: number;
  effective_n: number;
  top_1: number;
  top_3: number;
  top_5: number;
}

export interface RiskSnapshot {
  id: string;
  var_95_hist: number;
  cvar_95_hist: number;
  var_99_hist: number;
  cvar_99_hist: number;
  vol_annual_unconditional: number;
  vol_annual_conditional: number;
  vol_annual_by_regime: Record<RegimeLabel, number>;
  max_drawdown: number;
  time_under_water: number;
  concentration: Concentration;
  regime_obs: Record<RegimeLabel, number>;
}

export interface CorrelationMatrices {
  assets: string[];
  unconditional: number[][];
  by_regime: Record<RegimeLabel, number[][]>;
}

export interface OptimizerScenario {
  weights: Record<string, number>;
  expected_return_annual: number;
  expected_vol_annual: number;
  cvar_95_daily: number;
  risk_contributions: Record<string, number>;
  status: string;
}

export interface Recommendation {
  ticker: string;
  direction: string;
  from_weight: number;
  to_weight: number;
  magnitude: number;
  rationale: string;
}

export interface OptimizeResult {
  id: string;
  objective: string;
  risk_preference: string;
  current_weights: Record<string, number>;
  scenarios: Record<string, OptimizerScenario>;
  recommendations: Recommendation[];
}

export interface Alert {
  timestamp: string;
  condition: string;
  regime: string;
  detail: string;
  severity: "info" | "warning" | "critical";
}

export interface StrategyBacktest {
  metrics: Record<string, number>;
  regime_conditional_sharpe: Record<RegimeLabel, number>;
  equity_curve: number[];
}

export interface BacktestResult {
  dates: string[];
  strategies: Record<string, StrategyBacktest>;
  regime_overlay: (string | null)[];
  notes: string[];
}

export interface DataStatus {
  sources: {
    source: string;
    kind: string;
    last_observation: string | null;
    rows: number;
  }[];
}

// --- display helpers ---------------------------------------------------------

export const REGIME_DISPLAY: Record<
  RegimeLabel,
  { title: string; color: string; tone: string; blurb: string }
> = {
  risk_on: {
    title: "Risk-On",
    color: "#16a34a",
    tone: "text-emerald-400",
    blurb: "Trending markets, tight credit, low realized volatility.",
  },
  elevated: {
    title: "Elevated",
    color: "#f59e0b",
    tone: "text-amber-400",
    blurb: "Vol or credit stress rising — a defensive posture is warranted.",
  },
  crisis: {
    title: "Crisis",
    color: "#dc2626",
    tone: "text-red-400",
    blurb: "Full risk-off: volatility spiking, drawdowns active.",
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

export function regimeColor(label: string | null): string {
  if (label && label in REGIME_DISPLAY) return REGIME_DISPLAY[label as RegimeLabel].color;
  return "#6b7280";
}
