"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import {
  REGIMES,
  REGIME_DISPLAY,
  type CorrelationMatrices,
  type FamaFrench,
  type PortfolioAnalytics,
  type PortfolioSummary,
  type RegimeLabel,
} from "@/lib/types";
import { num, pct, signed } from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import {
  Card,
  CardTitle,
  ErrorState,
  InfoTip,
  Metric,
  PageHeader,
  PosteriorBars,
  Skeleton,
} from "@/components/ui";
import { CorrHeatmap } from "@/components/CorrHeatmap";

// Fama-French factor display order + the beta/tstat keys returned by the backend.
const FF_FACTORS: { key: string; label: string }[] = [
  { key: "Mkt-RF", label: "Mkt-RF" },
  { key: "SMB", label: "SMB" },
  { key: "HML", label: "HML" },
];

export default function PortfolioPage() {
  const portfolios = useApi(() => api.portfolios(), []);

  return (
    <main>
      <PageHeader
        title="Portfolio dashboard"
        subtitle="Holdings, regime-conditioned volatility, factor exposures, and how correlations shift by regime."
      />
      {portfolios.loading && <Skeleton className="h-24" />}
      {portfolios.error && (
        <ErrorState message={portfolios.error} onRetry={portfolios.retry} />
      )}
      {portfolios.data && <PortfolioBody portfolios={portfolios.data} />}
    </main>
  );
}

function PortfolioBody({ portfolios }: { portfolios: PortfolioSummary[] }) {
  const [selected, setSelected] = useState<string>(portfolios[0]?.id ?? "");

  const analytics = useApi(() => api.portfolio(selected), [selected]);
  const correlations = useApi(() => api.correlations(selected), [selected]);

  if (portfolios.length === 0) {
    return <p className="text-sm text-neutral-400">No portfolios available.</p>;
  }

  return (
    <div className="space-y-6">
      {/* Portfolio selector */}
      <div className="flex flex-wrap gap-2">
        {portfolios.map((p) => {
          const active = p.id === selected;
          return (
            <button
              key={p.id}
              onClick={() => setSelected(p.id)}
              className={`rounded-md border px-3 py-1.5 text-sm transition-colors ${
                active
                  ? "border-neutral-600 bg-neutral-800 text-neutral-100"
                  : "border-neutral-800 text-neutral-400 hover:text-neutral-200"
              }`}
            >
              {p.name}
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Holdings table */}
        <div className="lg:col-span-2">
          <Card>
            <CardTitle hint="Each position's normalized weight, GICS sector, and asset class.">
              Holdings
            </CardTitle>
            {analytics.loading && <Skeleton className="h-56" />}
            {analytics.error && (
              <ErrorState message={analytics.error} onRetry={analytics.retry} />
            )}
            {analytics.data && <HoldingsTable analytics={analytics.data} />}
          </Card>
        </div>

        {/* Current regime posterior */}
        <Card>
          <CardTitle hint="The HMM's current probability across the three regimes — the same posterior used to blend the regime covariances below.">
            Current regime
          </CardTitle>
          {analytics.loading && <Skeleton className="h-40" />}
          {analytics.error && (
            <ErrorState message={analytics.error} onRetry={analytics.retry} />
          )}
          {analytics.data && (
            <div className="mt-1">
              <PosteriorBars posterior={analytics.data.current_regime_posterior} />
              <p className="mt-4 text-xs leading-relaxed text-neutral-500">
                Volatility below is computed with the covariance implied by this
                posterior, then compared against the full-history (unconditional)
                figure.
              </p>
            </div>
          )}
        </Card>
      </div>

      {/* Volatility comparison */}
      <Card>
        <CardTitle hint="How today's regime changes the portfolio's expected volatility versus a single full-history estimate.">
          Volatility: regime-conditioned vs unconditional
        </CardTitle>
        {analytics.loading && <Skeleton className="h-28" />}
        {analytics.error && (
          <ErrorState message={analytics.error} onRetry={analytics.retry} />
        )}
        {analytics.data && <VolCards analytics={analytics.data} />}
      </Card>

      {/* Fama-French exposures */}
      <Card>
        <CardTitle hint="OLS regression of portfolio excess returns on the Fama-French 3 factors. Betas are factor loadings; t-stats indicate statistical significance.">
          Fama-French factor exposures
        </CardTitle>
        {analytics.loading && <Skeleton className="h-64" />}
        {analytics.error && (
          <ErrorState message={analytics.error} onRetry={analytics.retry} />
        )}
        {analytics.data &&
          (analytics.data.fama_french ? (
            <FamaFrenchPanel ff={analytics.data.fama_french} />
          ) : (
            <p className="text-sm text-neutral-500">
              Factor regression unavailable for this portfolio.
            </p>
          ))}
      </Card>

      {/* Regime-conditional correlation heatmaps */}
      <Card>
        <CardTitle hint="One correlation matrix per regime. In each regime panel, cells whose correlation differs from the unconditional matrix by more than 0.25 are outlined in amber — the key 'correlations shift in crisis' insight (diversification can quietly disappear).">
          Correlations by regime
        </CardTitle>
        {correlations.loading && <Skeleton className="h-64" />}
        {correlations.error && (
          <ErrorState message={correlations.error} onRetry={correlations.retry} />
        )}
        {correlations.data && <CorrelationPanels corr={correlations.data} />}
      </Card>
    </div>
  );
}

function HoldingsTable({ analytics }: { analytics: PortfolioAnalytics }) {
  const rows = [...analytics.holdings].sort((a, b) => b.weight - a.weight);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-xs uppercase tracking-wide text-neutral-500">
            <th className="py-2 pr-4 font-medium">Ticker</th>
            <th className="py-2 pr-4 text-right font-medium">Weight</th>
            <th className="py-2 pr-4 font-medium">Sector</th>
            <th className="py-2 font-medium">Asset class</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((h) => (
            <tr key={h.ticker} className="border-b border-neutral-900">
              <td className="py-2 pr-4 font-medium text-neutral-100">{h.ticker}</td>
              <td className="py-2 pr-4 text-right tabular-nums text-neutral-300">
                {pct(h.weight)}
              </td>
              <td className="py-2 pr-4 text-neutral-400">{h.sector ?? "—"}</td>
              <td className="py-2 text-neutral-400">{h.asset_class ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function VolCards({ analytics }: { analytics: PortfolioAnalytics }) {
  const cond = analytics.conditional_vol_annual;
  const uncond = analytics.unconditional_vol_annual;
  const higher = cond > uncond;
  const deltaPct =
    uncond > 0 ? ((cond - uncond) / uncond) * 100 : 0;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Metric
          term="conditional_vol"
          label="Regime-conditioned vol (annual)"
          value={pct(cond)}
          tone={higher ? "text-amber-300" : "text-emerald-300"}
        />
        <Metric
          term="unconditional_vol"
          label="Unconditional vol (annual)"
          value={pct(uncond)}
        />
      </div>
      <p className="text-xs leading-relaxed text-neutral-400">
        Today&apos;s regime makes expected volatility{" "}
        <span className={higher ? "text-amber-300" : "text-emerald-300"}>
          {higher ? "higher" : "lower"}
        </span>{" "}
        than the full-history estimate
        {Number.isFinite(deltaPct)
          ? ` (${signed(deltaPct, 0)}% relative)`
          : ""}
        . {higher
          ? "Regime-aware risk is being under-stated by the unconditional number."
          : "Conditions are calmer than the long-run average."}
      </p>
    </div>
  );
}

function FamaFrenchPanel({ ff }: { ff: FamaFrench }) {
  const chartData = FF_FACTORS.map((f) => ({
    name: f.label,
    beta: ff.beta[f.key] ?? 0,
    tstat: ff.tstat[f.key] ?? 0,
  }));

  return (
    <div className="space-y-4">
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={chartData} margin={{ top: 8, right: 8, bottom: 0, left: -20 }}>
          <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#9ca3af" }} />
          <YAxis tick={{ fontSize: 10, fill: "#6b7280" }} />
          <ReferenceLine y={0} stroke="#374151" />
          <RTooltip
            cursor={{ fill: "rgba(255,255,255,0.04)" }}
            contentStyle={{ background: "#0b0f14", border: "1px solid #374151", fontSize: 12 }}
            formatter={(v: number, _n: string, p: { payload?: { tstat?: number } }) => [
              `β ${num(v)}  (t = ${num(p.payload?.tstat ?? 0)})`,
              "Loading",
            ]}
          />
          <Bar dataKey="beta" radius={[3, 3, 0, 0]}>
            {chartData.map((d) => (
              <Cell
                key={d.name}
                fill={d.beta >= 0 ? "#34d399" : "#f87171"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      {/* Per-factor beta + t-stat */}
      <div className="grid grid-cols-3 gap-3 text-sm">
        {FF_FACTORS.map((f) => {
          const beta = ff.beta[f.key] ?? 0;
          const t = ff.tstat[f.key] ?? 0;
          const term =
            f.key === "Mkt-RF" ? "beta_mkt" : f.key === "SMB" ? "smb" : "hml";
          return (
            <div
              key={f.key}
              className="rounded border border-neutral-800 bg-neutral-950/40 p-3"
            >
              <div className="flex items-center gap-1.5 text-xs text-neutral-400">
                {f.label}
                <InfoTip text={glossaryText(term)} />
              </div>
              <div className="mt-1 text-lg font-semibold tabular-nums text-neutral-100">
                {num(beta)}
              </div>
              <div
                className={`text-xs tabular-nums ${
                  Math.abs(t) >= 2 ? "text-neutral-300" : "text-neutral-500"
                }`}
              >
                t = {num(t)}
                {Math.abs(t) >= 2 ? " (sig.)" : ""}
              </div>
            </div>
          );
        })}
      </div>

      {/* Alpha + R-squared */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Metric
          label="Alpha (annualized intercept)"
          value={`${signed((ff.alpha) * 100, 2)}%  (t = ${num(ff.alpha_tstat)})`}
        />
        <Metric term="r_squared" label="R²" value={num(ff.r_squared)} />
      </div>
      <p className="text-xs text-neutral-500">
        Regression over {ff.n_observations.toLocaleString()} daily observations. A
        |t| ≥ 2 loading is roughly significant at the 5% level.
      </p>
    </div>
  );
}

function CorrelationPanels({ corr }: { corr: CorrelationMatrices }) {
  const panels: { title: string; matrix: number[][]; baseline?: number[][] }[] = [
    { title: "Unconditional", matrix: corr.unconditional },
    ...REGIMES.map((r) => ({
      title: REGIME_DISPLAY[r].title,
      matrix: corr.by_regime[r as RegimeLabel],
      baseline: corr.unconditional,
    })),
  ];

  if (corr.assets.length < 2) {
    return (
      <p className="text-sm text-neutral-500">
        Need at least two holdings to compute a correlation matrix.
      </p>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-6 md:grid-cols-2 xl:grid-cols-4">
      {panels.map((p) => (
        <div key={p.title} className="space-y-2">
          <div className="text-xs font-medium uppercase tracking-wide text-neutral-400">
            {p.title}
          </div>
          {p.matrix ? (
            <CorrHeatmap
              assets={corr.assets}
              matrix={p.matrix}
              baseline={p.baseline}
            />
          ) : (
            <p className="text-xs text-neutral-600">no data</p>
          )}
        </div>
      ))}
    </div>
  );
}

// Glossary-keyed tooltip text for the per-factor cards.
function glossaryText(term: string): string {
  return GLOSSARY[term]?.definition ?? "";
}
