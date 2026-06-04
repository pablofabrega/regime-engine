"use client";

import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import {
  REGIME_DISPLAY,
  REGIMES,
  type PortfolioSummary,
  type RegimeLabel,
  type RiskSnapshot,
} from "@/lib/types";
import { num, pct } from "@/lib/format";
import {
  Card,
  CardTitle,
  ErrorState,
  InfoTip,
  Metric,
  PageHeader,
  Skeleton,
} from "@/components/ui";

export default function RiskAnalyticsPage() {
  const portfolios = useApi(() => api.portfolios(), []);
  const [selected, setSelected] = useState<string | null>(null);

  // Default to the first portfolio once the list loads.
  useEffect(() => {
    if (!selected && portfolios.data && portfolios.data.length > 0) {
      setSelected(portfolios.data[0].id);
    }
  }, [portfolios.data, selected]);

  return (
    <main className="space-y-6">
      <PageHeader
        title="Risk analytics"
        subtitle="VaR, CVaR, regime-conditioned volatility, drawdown, and concentration."
      />

      <Card>
        <CardTitle hint="Pick a portfolio to evaluate. Risk is measured both unconditionally (full history) and conditioned on the current regime.">
          Portfolio
        </CardTitle>
        {portfolios.loading && <Skeleton className="h-10" />}
        {portfolios.error && (
          <ErrorState message={portfolios.error} onRetry={portfolios.retry} />
        )}
        {portfolios.data && (
          <PortfolioSelector
            portfolios={portfolios.data}
            selected={selected}
            onSelect={setSelected}
          />
        )}
      </Card>

      {selected && <RiskBody portfolioId={selected} />}
    </main>
  );
}

function PortfolioSelector({
  portfolios,
  selected,
  onSelect,
}: {
  portfolios: PortfolioSummary[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <div className="flex flex-wrap gap-2">
      {portfolios.map((p) => (
        <button
          key={p.id}
          onClick={() => onSelect(p.id)}
          className={`rounded-md border px-3 py-1.5 text-sm transition-colors ${
            selected === p.id
              ? "border-neutral-600 bg-neutral-700 text-neutral-100"
              : "border-neutral-800 text-neutral-400 hover:border-neutral-700 hover:text-neutral-200"
          }`}
        >
          {p.name}
        </button>
      ))}
    </div>
  );
}

function RiskBody({ portfolioId }: { portfolioId: string }) {
  const risk = useApi(() => api.risk(portfolioId), [portfolioId]);

  if (risk.loading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-32" />
        <Skeleton className="h-64" />
        <Skeleton className="h-48" />
      </div>
    );
  }
  if (risk.error) {
    return <ErrorState message={risk.error} onRetry={risk.retry} />;
  }
  if (!risk.data) return null;

  const r = risk.data;

  return (
    <div className="space-y-6">
      <TailRisk risk={r} />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Volatility risk={r} />
        <VolByRegime risk={r} />
      </div>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Drawdown risk={r} />
        <Concentration risk={r} />
      </div>
      <RegimeObsNote risk={r} />
    </div>
  );
}

// --- Tail risk ---------------------------------------------------------------

function TailRisk({ risk }: { risk: RiskSnapshot }) {
  return (
    <Card>
      <CardTitle hint="Historical (empirical) tail-loss estimates from the portfolio's daily return distribution. Reported as positive daily loss magnitudes.">
        Tail risk (daily loss magnitude)
      </CardTitle>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Metric
          term="var_95"
          label="VaR (95%)"
          value={pct(risk.var_95_hist)}
          tone="text-amber-300"
        />
        <Metric
          term="cvar_95"
          label="CVaR (95%)"
          value={pct(risk.cvar_95_hist)}
          tone="text-amber-300"
        />
        <Metric
          term="var_95"
          label="VaR (99%)"
          value={pct(risk.var_99_hist)}
          tone="text-red-300"
        />
        <Metric
          term="cvar_95"
          label="CVaR (99%)"
          value={pct(risk.cvar_99_hist)}
          tone="text-red-300"
        />
      </div>
      <p className="mt-3 text-xs text-neutral-500">
        These are <span className="text-neutral-400">daily</span> loss magnitudes: e.g. CVaR
        (95%) is the average loss on the worst 5% of days. The 99% figures are deeper-tail
        stresses on the worst 1% of days.
      </p>
    </Card>
  );
}

// --- Volatility --------------------------------------------------------------

function Volatility({ risk }: { risk: RiskSnapshot }) {
  const conditional = risk.vol_annual_conditional;
  const unconditional = risk.vol_annual_unconditional;
  const delta = conditional - unconditional;
  return (
    <Card>
      <CardTitle hint="Annualized portfolio volatility computed two ways: ignoring the current regime (full-history covariance) vs. blended on today's regime posterior.">
        Annualized volatility
      </CardTitle>
      <div className="grid grid-cols-2 gap-3">
        <Metric
          term="unconditional_vol"
          label="Unconditional"
          value={pct(unconditional)}
        />
        <Metric
          term="conditional_vol"
          label="Regime-conditioned"
          value={pct(conditional)}
          tone={
            delta > 0.005
              ? "text-red-300"
              : delta < -0.005
                ? "text-emerald-300"
                : "text-neutral-100"
          }
        />
      </div>
      <p className="mt-3 text-xs text-neutral-500">
        {delta >= 0 ? (
          <>
            Today&apos;s regime adds{" "}
            <span className="text-red-300">{pct(delta)}</span> of annualized vol versus the
            full-history baseline.
          </>
        ) : (
          <>
            Today&apos;s regime trims{" "}
            <span className="text-emerald-300">{pct(-delta)}</span> of annualized vol versus
            the full-history baseline.
          </>
        )}
      </p>
    </Card>
  );
}

// --- Vol by regime -----------------------------------------------------------

function VolByRegime({ risk }: { risk: RiskSnapshot }) {
  const data = REGIMES.map((regime) => ({
    regime,
    title: REGIME_DISPLAY[regime].title,
    vol: risk.vol_annual_by_regime[regime] ?? 0,
    color: REGIME_DISPLAY[regime].color,
  }));

  return (
    <Card>
      <CardTitle hint="The same portfolio's annualized volatility under each regime's covariance matrix. Crisis vol is typically far higher — correlations spike and diversification fails.">
        Volatility by regime
      </CardTitle>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
          <XAxis dataKey="title" tick={{ fontSize: 11, fill: "#9ca3af" }} />
          <YAxis
            tick={{ fontSize: 10, fill: "#6b7280" }}
            tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
          />
          <RTooltip
            cursor={{ fill: "#ffffff0a" }}
            contentStyle={{ background: "#0b0f14", border: "1px solid #374151", fontSize: 12 }}
            formatter={(v: number) => [pct(v), "Annualized vol"]}
          />
          <Bar dataKey="vol" radius={[4, 4, 0, 0]}>
            {data.map((d) => (
              <Cell key={d.regime} fill={d.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="mt-2 text-xs text-neutral-500">
        Shows how the same holdings become riskier as the regime deteriorates.
      </p>
    </Card>
  );
}

// --- Drawdown ----------------------------------------------------------------

function Drawdown({ risk }: { risk: RiskSnapshot }) {
  return (
    <Card>
      <CardTitle hint="How deep and how persistent past losses were, measured on the portfolio's historical equity curve.">
        Drawdown &amp; persistence
      </CardTitle>
      <div className="grid grid-cols-2 gap-3">
        <Metric
          term="max_drawdown"
          label="Max drawdown"
          value={pct(risk.max_drawdown)}
          tone="text-red-300"
        />
        <Metric
          term="time_under_water"
          label="Time under water"
          value={pct(risk.time_under_water)}
        />
      </div>
      <p className="mt-3 text-xs text-neutral-500">
        Max drawdown is the worst peak-to-trough loss endured; time under water is the share of
        days spent below a prior high-water mark.
      </p>
    </Card>
  );
}

// --- Concentration -----------------------------------------------------------

function Concentration({ risk }: { risk: RiskSnapshot }) {
  const c = risk.concentration;
  // HHI ranges from 1/N (diversified) to 1 (single holding); express as 0..1 fill.
  const fill = Math.max(0, Math.min(1, c.hhi));
  const topRows: { label: string; value: number }[] = [
    { label: "Top 1", value: c.top_1 },
    { label: "Top 3", value: c.top_3 },
    { label: "Top 5", value: c.top_5 },
  ];

  return (
    <Card>
      <CardTitle hint="How concentrated the portfolio is. A low effective-N or high HHI means a few names dominate risk.">
        Concentration
      </CardTitle>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded border border-neutral-800 bg-neutral-950/40 p-3">
          <div className="flex items-center gap-1.5">
            <span className="text-xs text-neutral-400">HHI</span>
            <InfoTip text="Concentration = Σ wᵢ². Ranges from 1/N (perfectly diversified) to 1 (single holding). Higher = more concentrated." />
          </div>
          <div className="mt-1 text-xl font-semibold tabular-nums text-neutral-100">
            {num(c.hhi, 3)}
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded bg-neutral-800">
            <div
              className="h-full rounded bg-indigo-400"
              style={{ width: `${(fill * 100).toFixed(1)}%` }}
            />
          </div>
          <div className="mt-1 flex justify-between text-[10px] text-neutral-500">
            <span>diversified</span>
            <span>concentrated</span>
          </div>
        </div>

        <Metric
          term="effective_n"
          label="Effective holdings"
          value={num(c.effective_n, 1)}
        />
      </div>

      <div className="mt-4 space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-neutral-500">
          Top-N weight
          <InfoTip text="Combined portfolio weight of the largest 1, 3, and 5 holdings. A high top-1 / top-3 share signals single-name concentration risk." />
        </div>
        {topRows.map((row) => (
          <div key={row.label} className="flex items-center gap-3">
            <div className="w-12 text-xs text-neutral-400">{row.label}</div>
            <div className="relative h-2 flex-1 overflow-hidden rounded bg-neutral-800">
              <div
                className="h-full bg-indigo-400"
                style={{ width: `${(Math.max(0, Math.min(1, row.value)) * 100).toFixed(1)}%` }}
              />
            </div>
            <div className="w-12 text-right text-xs tabular-nums text-neutral-400">
              {pct(row.value)}
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}

// --- Regime obs note ---------------------------------------------------------

function RegimeObsNote({ risk }: { risk: RiskSnapshot }) {
  return (
    <Card>
      <CardTitle hint="Number of historical days the Viterbi path assigned to each regime — the sample size behind each regime's covariance estimate.">
        Sample size per regime
      </CardTitle>
      <div className="flex flex-wrap gap-6">
        {REGIMES.map((regime) => (
          <div key={regime} className="flex items-baseline gap-2">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: REGIME_DISPLAY[regime].color }}
            />
            <span className="text-sm text-neutral-300">{REGIME_DISPLAY[regime].title}</span>
            <span className="text-sm font-semibold tabular-nums text-neutral-100">
              {(risk.regime_obs[regime] ?? 0).toLocaleString()}
            </span>
            <span className="text-xs text-neutral-500">days</span>
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs text-neutral-500">
        Each regime&apos;s covariance is estimated only from days assigned to that regime. Crisis
        spells are rare, so the crisis covariance rests on a small sample — Ledoit-Wolf shrinkage
        regularizes it, but treat crisis-conditioned figures as the noisiest of the three.
      </p>
    </Card>
  );
}
