// Metric glossary — every metric shown in the UI has an entry here explaining
// what it means and how it is calculated. Surfaced via the <Metric> tooltip.

export interface GlossaryEntry {
  label: string;
  definition: string;
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  posterior: {
    label: "Regime posterior",
    definition:
      "The HMM's probability that we are in each regime today, from the forward filter (uses only data up to today — no lookahead). The three probabilities sum to 1.",
  },
  viterbi: {
    label: "Viterbi label",
    definition:
      "The single most likely regime sequence given all observations (a hard one-regime-per-day assignment). Used to slice history for regime-conditional covariance.",
  },
  transition_matrix: {
    label: "Transition matrix",
    definition:
      "A[i,j] = probability of moving from regime i today to regime j tomorrow. High diagonal values mean regimes are persistent (volatility clusters).",
  },
  expected_duration: {
    label: "Expected duration",
    definition:
      "Average length of a regime spell in trading days, = 1 / (1 − self-transition probability).",
  },
  conditional_vol: {
    label: "Regime-conditioned volatility",
    definition:
      "Annualized portfolio volatility using the posterior-blended regime covariance: √(wᵀ Σ_blend w · 252). Reflects today's regime, unlike the full-history (unconditional) figure.",
  },
  unconditional_vol: {
    label: "Unconditional volatility",
    definition:
      "Annualized portfolio volatility using a single full-history covariance: √(wᵀ Σ w · 252). Ignores the current regime.",
  },
  var_95: {
    label: "Value-at-Risk (95%)",
    definition:
      "The daily loss the portfolio is not expected to exceed 95% of the time — the 5th-percentile loss. Historical (empirical), reported as a positive loss.",
  },
  cvar_95: {
    label: "Conditional VaR / Expected Shortfall (95%)",
    definition:
      "The average loss on the worst 5% of days — 'how bad is bad'. A coherent risk measure (rewards diversification); always ≥ VaR.",
  },
  max_drawdown: {
    label: "Maximum drawdown",
    definition:
      "The largest peak-to-trough decline of the equity curve, Pₜ/cummax(P) − 1. The headline 'worst loss endured' figure.",
  },
  time_under_water: {
    label: "Time under water",
    definition: "Fraction of days the portfolio spent below a prior high-water mark.",
  },
  hhi: {
    label: "Herfindahl index (HHI)",
    definition:
      "Concentration = Σ wᵢ². Ranges from 1/N (perfectly diversified) to 1 (single holding). Higher = more concentrated.",
  },
  effective_n: {
    label: "Effective number of holdings",
    definition: "1 / HHI — the number of equal-weight positions with the same concentration.",
  },
  sharpe: {
    label: "Sharpe ratio",
    definition:
      "Annualized excess return per unit of volatility, (mean(r − rf) / std(r)) · √252, using the 3-month T-bill as the risk-free rate.",
  },
  calmar: {
    label: "Calmar ratio",
    definition: "Annualized return divided by the absolute maximum drawdown — return per unit of worst-case pain.",
  },
  turnover: {
    label: "Annualized turnover",
    definition:
      "Sum of absolute weight changes at each rebalance, annualized. Higher turnover means higher (uncharged here) transaction costs.",
  },
  regime_conditional_sharpe: {
    label: "Regime-conditional Sharpe",
    definition:
      "Sharpe computed only over the days the walk-forward model assigned to a given regime — shows how a strategy did specifically in crises vs calm periods.",
  },
  beta_mkt: {
    label: "Market beta (Fama-French)",
    definition:
      "Sensitivity to the market factor from an OLS regression of portfolio excess returns on the FF 3 factors. ≈1 tracks the market; <1 is defensive.",
  },
  smb: {
    label: "SMB (size) loading",
    definition: "Fama-French Small-minus-Big factor exposure. Positive = small-cap tilt.",
  },
  hml: {
    label: "HML (value) loading",
    definition: "Fama-French High-minus-Low book-to-market factor exposure. Positive = value tilt.",
  },
  r_squared: {
    label: "R²",
    definition: "Share of portfolio return variance explained by the three Fama-French factors.",
  },
  similarity: {
    label: "Cosine similarity",
    definition:
      "Cosine similarity between the current feature vector and a historical day's — 1.0 is identical direction. Used to find analogous historical regimes.",
  },
  shrinkage: {
    label: "Ledoit-Wolf shrinkage",
    definition:
      "Intensity δ∈[0,1] mixing the noisy sample covariance with a structured target. Higher δ = fewer/noisier observations, so trust the target more.",
  },
};
