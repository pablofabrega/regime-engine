"use client";

import { useMemo, useState } from "react";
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
import type { Alert, OptimizerScenario, PortfolioSummary } from "@/lib/types";
import { pct } from "@/lib/format";
import {
  Card,
  CardTitle,
  ErrorState,
  InfoTip,
  Metric,
  PageHeader,
  RegimeBadge,
  Skeleton,
} from "@/components/ui";

type Objective = "min_variance" | "min_cvar";
type RiskPreference = "conservative" | "balanced" | "aggressive";

const OBJECTIVES: { id: Objective; label: string }[] = [
  { id: "min_variance", label: "Min variance" },
  { id: "min_cvar", label: "Min CVaR (95%)" },
];

const PREFERENCES: { id: RiskPreference; label: string }[] = [
  { id: "conservative", label: "Conservative" },
  { id: "balanced", label: "Balanced" },
  { id: "aggressive", label: "Aggressive" },
];

const SCENARIOS_TIP =
  "Each scenario runs the same optimizer against a different covariance estimate. " +
  "Risk-on uses the regime-1 (calm) covariance, Crisis uses the regime-3 (risk-off) covariance, " +
  "and Blended weights the regime covariances by today's HMM posterior — the recommendation you act on.";

// --- direction styling -------------------------------------------------------

type DirTone = "up" | "down" | "neutral";

/** Map a free-text optimizer direction to a color tone. */
function directionTone(direction: string): DirTone {
  const d = direction.toLowerCase();
  if (d.includes("add") || d.includes("increase") || d.includes("buy")) return "up";
  if (d.includes("reduce") || d.includes("exit") || d.includes("trim") || d.includes("sell"))
    return "down";
  return "neutral";
}

const DIR_CLASSES: Record<DirTone, string> = {
  up: "border-emerald-800 bg-emerald-950/40 text-emerald-300",
  down: "border-red-900 bg-red-950/40 text-red-300",
  neutral: "border-neutral-700 bg-neutral-800/40 text-neutral-300",
};

const SEVERITY_CLASSES: Record<Alert["severity"], string> = {
  critical: "border-red-900 bg-red-950/40 text-red-300",
  warning: "border-amber-900 bg-amber-950/40 text-amber-200",
  info: "border-neutral-700 bg-neutral-800/40 text-neutral-300",
};

// --- page --------------------------------------------------------------------

export default function RebalancePage() {
  const portfolios = useApi<PortfolioSummary[]>(() => api.portfolios(), []);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Rebalancing recommendations"
        subtitle="Optimal allocations under the current, risk-on, and crisis regimes — with a reason for every change."
      />

      {portfolios.loading && <Skeleton className="h-28" />}
      {portfolios.error && (
        <ErrorState message={portfolios.error} onRetry={portfolios.retry} />
      )}
      {portfolios.data &&
        (portfolios.data.length === 0 ? (
          <Card>
            <p className="text-sm text-neutral-400">No portfolios available.</p>
          </Card>
        ) : (
          <Rebalancer portfolios={portfolios.data} />
        ))}
    </div>
  );
}

function Rebalancer({ portfolios }: { portfolios: PortfolioSummary[] }) {
  const [id, setId] = useState<string>(portfolios[0].id);
  const [objective, setObjective] = useState<Objective>("min_variance");
  const [pref, setPref] = useState<RiskPreference>("balanced");

  // Any change to id / objective / preference re-runs the (POST) optimizer.
  const opt = useApi(() => api.optimize(id, objective, pref), [id, objective, pref]);
  const alerts = useApi<Alert[]>(() => api.alerts(id), [id]);

  return (
    <div className="space-y-6">
      {/* Controls */}
      <Card>
        <CardTitle hint="Pick a portfolio, an optimization objective, and a risk preference. Any change re-runs the optimizer against the current, risk-on, and crisis regime covariances.">
          Controls
        </CardTitle>
        <div className="flex flex-col gap-4">
          <div>
            <div className="mb-1.5 text-xs uppercase tracking-wide text-neutral-500">
              Portfolio
            </div>
            <div className="flex flex-wrap gap-1.5">
              {portfolios.map((p) => (
                <button
                  key={p.id}
                  onClick={() => setId(p.id)}
                  className={`rounded-md border px-3 py-1.5 text-sm transition-colors ${
                    id === p.id
                      ? "border-neutral-600 bg-neutral-700 text-neutral-100"
                      : "border-neutral-800 text-neutral-400 hover:text-neutral-200"
                  }`}
                >
                  {p.name}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap gap-8">
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-xs uppercase tracking-wide text-neutral-500">
                Objective
                <InfoTip text="Min variance minimizes wᵀΣw (lowest portfolio volatility). Min CVaR minimizes the expected loss in the worst 5% of days." />
              </div>
              <Toggle options={OBJECTIVES} value={objective} onChange={setObjective} />
            </div>
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-xs uppercase tracking-wide text-neutral-500">
                Risk preference
                <InfoTip text="Adjusts the optimizer's risk budget / return target — conservative tightens it, aggressive loosens it." />
              </div>
              <Toggle options={PREFERENCES} value={pref} onChange={setPref} />
            </div>
          </div>
        </div>
      </Card>

      {/* Optimizer results */}
      {opt.loading && (
        <div className="space-y-6">
          <Skeleton className="h-72" />
          <Skeleton className="h-64" />
          <Skeleton className="h-56" />
        </div>
      )}
      {opt.error && <ErrorState message={opt.error} onRetry={opt.retry} />}
      {opt.data && (
        <>
          <Card>
            <CardTitle hint="The blended scenario (today's regime posterior) versus your current holdings. Bars are portfolio weights.">
              Current vs recommended allocation
            </CardTitle>
            <AllocationComparison
              current={opt.data.current_weights}
              blended={opt.data.scenarios.blended}
            />
          </Card>

          <Card>
            <CardTitle hint="One card per holding the optimizer wants to change, with the reason it changed. These rationales are the headline output of the platform.">
              Recommended changes
            </CardTitle>
            {opt.data.recommendations.length === 0 ? (
              <p className="text-sm text-neutral-400">
                No changes recommended — current weights already match the blended optimum.
              </p>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {opt.data.recommendations.map((r) => {
                  const tone = directionTone(r.direction);
                  return (
                    <div
                      key={r.ticker}
                      className="rounded-lg border border-neutral-800 bg-neutral-950/40 p-4"
                    >
                      <div className="flex items-center justify-between gap-3">
                        <span className="text-base font-semibold text-neutral-100">
                          {r.ticker}
                        </span>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-xs font-medium uppercase tracking-wide ${DIR_CLASSES[tone]}`}
                        >
                          {r.direction}
                        </span>
                      </div>
                      <div className="mt-1 text-sm tabular-nums text-neutral-400">
                        {pct(r.from_weight)} <span className="text-neutral-600">→</span>{" "}
                        <span className="font-medium text-neutral-200">{pct(r.to_weight)}</span>
                      </div>
                      <p className="mt-3 text-sm leading-relaxed text-neutral-200">
                        {r.rationale}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}
          </Card>

          <Card>
            <CardTitle hint={SCENARIOS_TIP}>Regime scenario comparison</CardTitle>
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <ScenarioColumn
                title="Risk-on (regime 1)"
                badge="risk_on"
                scenario={opt.data.scenarios.risk_on}
              />
              <ScenarioColumn
                title="Crisis (regime 3)"
                badge="crisis"
                scenario={opt.data.scenarios.crisis}
              />
              <ScenarioColumn
                title="Blended (current)"
                badge="elevated"
                blended
                scenario={opt.data.scenarios.blended}
              />
            </div>
          </Card>
        </>
      )}

      {/* Triggered alert log */}
      <Card>
        <CardTitle hint="Rebalancing triggers that fired for this portfolio — regime shifts, weight drift, CVaR breaches, and correlation spikes — with the regime active when each fired.">
          Triggered alert log
        </CardTitle>
        {alerts.loading && <Skeleton className="h-40" />}
        {alerts.error && <ErrorState message={alerts.error} onRetry={alerts.retry} />}
        {alerts.data && <AlertLog alerts={alerts.data} />}
      </Card>
    </div>
  );
}

// --- controls ----------------------------------------------------------------

function Toggle<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { id: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex gap-1 rounded-md border border-neutral-800 p-0.5 text-xs">
      {options.map((o) => (
        <button
          key={o.id}
          onClick={() => onChange(o.id)}
          className={`rounded px-2.5 py-1 ${
            value === o.id
              ? "bg-neutral-700 text-neutral-100"
              : "text-neutral-400 hover:text-neutral-200"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

// --- allocation comparison ---------------------------------------------------

function AllocationComparison({
  current,
  blended,
}: {
  current: Record<string, number>;
  blended: OptimizerScenario | undefined;
}) {
  const recommended = blended?.weights ?? {};
  const data = useMemo(() => {
    const tickers = Array.from(
      new Set([...Object.keys(current), ...Object.keys(recommended)])
    ).sort((a, b) => (recommended[b] ?? 0) - (recommended[a] ?? 0));
    return tickers.map((t) => ({
      ticker: t,
      current: (current[t] ?? 0) * 100,
      recommended: (recommended[t] ?? 0) * 100,
    }));
  }, [current, recommended]);

  if (data.length === 0)
    return <p className="text-sm text-neutral-400">No weights to compare.</p>;

  const height = Math.max(180, data.length * 44);

  return (
    <div>
      <div className="mb-3 flex items-center gap-4 text-xs text-neutral-400">
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-sm" style={{ background: "#6b7280" }} /> Current
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-sm" style={{ background: "#6366f1" }} /> Recommended
          (blended)
        </span>
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart
          layout="vertical"
          data={data}
          margin={{ top: 0, right: 16, bottom: 0, left: 8 }}
          barGap={2}
        >
          <XAxis
            type="number"
            tick={{ fontSize: 10, fill: "#6b7280" }}
            tickFormatter={(v: number) => `${v.toFixed(0)}%`}
          />
          <YAxis
            type="category"
            dataKey="ticker"
            width={56}
            tick={{ fontSize: 11, fill: "#a3a3a3" }}
          />
          <RTooltip
            contentStyle={{ background: "#0b0f14", border: "1px solid #374151", fontSize: 12 }}
            cursor={{ fill: "#ffffff08" }}
            formatter={(v: number, n: string) => [
              `${v.toFixed(1)}%`,
              n === "current" ? "Current" : "Recommended",
            ]}
          />
          <Bar dataKey="current" fill="#6b7280" radius={[0, 2, 2, 0]} />
          <Bar dataKey="recommended" fill="#6366f1" radius={[0, 2, 2, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// --- scenario column ---------------------------------------------------------

function ScenarioColumn({
  title,
  badge,
  scenario,
  blended = false,
}: {
  title: string;
  badge: string;
  scenario: OptimizerScenario | undefined;
  blended?: boolean;
}) {
  return (
    <div
      className={`rounded-lg border p-4 ${
        blended ? "border-indigo-900/60 bg-indigo-950/20" : "border-neutral-800 bg-neutral-950/40"
      }`}
    >
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="text-sm font-medium text-neutral-200">{title}</span>
        <RegimeBadge label={badge} />
      </div>

      {!scenario ? (
        <p className="text-sm text-neutral-500">Scenario unavailable.</p>
      ) : (
        <>
          <WeightBars weights={scenario.weights} />
          <div className="mt-4 grid grid-cols-2 gap-2">
            <Metric
              term="conditional_vol"
              label="Exp. vol (ann.)"
              value={pct(scenario.expected_vol_annual)}
            />
            <Metric
              term="cvar_95"
              label="CVaR 95% (daily)"
              value={pct(scenario.cvar_95_daily)}
            />
          </div>
        </>
      )}
    </div>
  );
}

/** Compact horizontal bar list of weights, largest first. */
function WeightBars({ weights }: { weights: Record<string, number> }) {
  const rows = useMemo(
    () =>
      Object.entries(weights)
        .filter(([, w]) => w > 0.0005)
        .sort((a, b) => b[1] - a[1]),
    [weights]
  );

  if (rows.length === 0)
    return <p className="text-xs text-neutral-500">No positions.</p>;

  return (
    <div className="space-y-1.5">
      {rows.map(([ticker, w]) => (
        <div key={ticker} className="flex items-center gap-2">
          <div className="w-12 shrink-0 text-xs text-neutral-300">{ticker}</div>
          <div className="relative h-2 flex-1 overflow-hidden rounded bg-neutral-800">
            <div
              className="h-full bg-indigo-500"
              style={{ width: `${Math.min(100, w * 100).toFixed(1)}%` }}
            />
          </div>
          <div className="w-10 shrink-0 text-right text-xs tabular-nums text-neutral-400">
            {pct(w, 0)}
          </div>
        </div>
      ))}
    </div>
  );
}

// --- alert log ---------------------------------------------------------------

function AlertLog({ alerts }: { alerts: Alert[] }) {
  if (alerts.length === 0)
    return <p className="text-sm text-neutral-400">No triggers fired.</p>;

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-xs uppercase tracking-wide text-neutral-500">
            <th className="py-2 pr-3 font-medium">Timestamp</th>
            <th className="py-2 pr-3 font-medium">Severity</th>
            <th className="py-2 pr-3 font-medium">Condition</th>
            <th className="py-2 font-medium">Detail</th>
          </tr>
        </thead>
        <tbody>
          {alerts.map((a, i) => (
            <tr
              key={`${a.timestamp}-${i}`}
              className="border-b border-neutral-900 align-top last:border-0"
            >
              <td className="py-2 pr-3 tabular-nums text-neutral-400">{a.timestamp}</td>
              <td className="py-2 pr-3">
                <span
                  className={`rounded-full border px-2 py-0.5 text-xs font-medium uppercase tracking-wide ${SEVERITY_CLASSES[a.severity]}`}
                >
                  {a.severity}
                </span>
              </td>
              <td className="py-2 pr-3 text-neutral-300">{a.condition}</td>
              <td className="py-2 text-neutral-400">{a.detail}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
