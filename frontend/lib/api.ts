// Typed API client for the regime-engine backend.

import type {
  BacktestResult,
  CorrelationMatrices,
  CovarianceMatrix,
  DataStatus,
  HMMSummary,
  OptimizeResult,
  PortfolioAnalytics,
  PortfolioSummary,
  RegimeHistory,
  RegimeModelName,
  RegimeSnapshot,
  RiskSnapshot,
  SimilarPeriod,
  Alert,
} from "./types";

const BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`GET ${path} → ${res.status}${body ? `: ${body.slice(0, 200)}` : ""}`);
  }
  return (await res.json()) as T;
}

export async function apiPost<T, B = unknown>(path: string, body: B): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`POST ${path} → ${res.status}${text ? `: ${text.slice(0, 200)}` : ""}`);
  }
  return (await res.json()) as T;
}

// --- typed endpoint wrappers -------------------------------------------------

export const api = {
  regimeCurrent: (model: RegimeModelName) =>
    apiGet<RegimeSnapshot>(`/regime/current?model=${model}`),
  regimeHistory: (lookback = 252) => apiGet<RegimeHistory>(`/regime/history?lookback=${lookback}`),
  similarPeriods: (k = 3) => apiGet<SimilarPeriod[]>(`/regime/similar-periods?k=${k}`),
  hmmSummary: () => apiGet<HMMSummary>(`/regime/hmm-summary`),
  covariance: (regime: string) => apiGet<CovarianceMatrix>(`/covariance/${regime}`),
  dataStatus: () => apiGet<DataStatus>(`/data-status`),

  portfolios: () => apiGet<PortfolioSummary[]>(`/portfolios`),
  portfolio: (id: string) => apiGet<PortfolioAnalytics>(`/portfolios/${id}`),
  risk: (id: string) => apiGet<RiskSnapshot>(`/portfolios/${id}/risk`),
  correlations: (id: string) => apiGet<CorrelationMatrices>(`/portfolios/${id}/correlations`),
  alerts: (id: string) => apiGet<Alert[]>(`/portfolios/${id}/rebalancing-alerts`),
  backtest: (id: string) => apiGet<BacktestResult>(`/portfolios/${id}/backtest`),
  optimize: (portfolio_id: string, objective: string, risk_preference: string) =>
    apiPost<OptimizeResult>(`/optimize`, { portfolio_id, objective, risk_preference }),
};
