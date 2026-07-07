"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import {
  REGIMES,
  REGIME_DISPLAY,
  type BacktestResult,
  type PortfolioSummary,
  type RegimeLabel,
} from "@/lib/types";
import { num, pct } from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import {
  Card,
  CardTitle,
  ErrorState,
  InfoTip,
  PageHeader,
  Skeleton,
} from "@/components/ui";
import { RegimeRibbon, RibbonLegend } from "@/components/RegimeRibbon";

// The backtester always compares the same three fixed reference strategies,
// regardless of the selected portfolio. Display order + colors are pinned here.
const STRATEGY_ORDER = ["static_60_40", "equal_weight", "regime_aware"] as const;
type StrategyName = (typeof STRATEGY_ORDER)[number];

const STRATEGY_LABEL: Record<string, string> = {
  static_60_40: "Static 60/40",
  equal_weight: "Equal weight",
  regime_aware: "Regime-aware",
};

const STRATEGY_COLOR: Record<string, string> = {
  static_60_40: "#60a5fa", // blue
  equal_weight: "#a78bfa", // violet
  regime_aware: "#34d399", // emerald
};

// Metrics table columns. `kind` drives formatting (pct vs num) and the
// header tooltip is keyed into the shared glossary by `term`.
const METRIC_COLUMNS: {
  key: string;
  label: string;
  kind: "pct" | "num";
  term?: string;
}[] = [
  { key: "cumulative_return", label: "Cumulative", kind: "pct" },
  { key: "annualized_return", label: "Ann. return", kind: "pct" },
  { key: "annualized_vol", label: "Ann. vol", kind: "pct" },
  { key: "sharpe", label: "Sharpe", kind: "num", term: "sharpe" },
  { key: "max_drawdown", label: "Max drawdown", kind: "pct", term: "max_drawdown" },
  { key: "calmar", label: "Calmar", kind: "num", term: "calmar" },
  { key: "annualized_turnover", label: "Turnover", kind: "num", term: "turnover" },
];

/** Order the strategies present in a result by the canonical display order. */
function orderedStrategies(result: BacktestResult): StrategyName[] {
  return STRATEGY_ORDER.filter((s) => s in result.strategies);
}

export default function BacktestPage() {
  const portfolios = useApi<PortfolioSummary[]>(() => api.portfolios(), []);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Backtest comparison"
        subtitle="Static 60/40 vs equal-weight vs regime-aware, walk-forward and gross of costs — an honest comparison."
      />

      {portfolios.loading && <Skeleton className="h-9" />}
      {portfolios.error && (
        <ErrorState message={portfolios.error} onRetry={portfolios.retry} />
      )}
      {portfolios.data &&
        (portfolios.data.length === 0 ? (
          <Card>
            <p className="text-sm text-neutral-400">No portfolios available to backtest.</p>
          </Card>
        ) : (
          <Backtester portfolios={portfolios.data} />
        ))}
    </div>
  );
}

function Backtester({ portfolios }: { portfolios: PortfolioSummary[] }) {
  // `portfolios` is guaranteed non-empty here, so `selectedId` is always a real
  // id — the backtest request never fires with a placeholder before the list
  // loads (which would 404 and trigger a spurious error state).
  const [selectedId, setSelectedId] = useState<string>(portfolios[0].id);

  const backtest = useApi<BacktestResult>(() => api.backtest(selectedId), [selectedId]);

  return (
    <>
      {/* Portfolio selector */}
      <Card>
        <CardTitle hint="The backtest compares three fixed reference strategies (the same for any portfolio). Selecting a portfolio validates its id against the backend.">
          Portfolio
        </CardTitle>
        <div className="flex flex-wrap gap-2">
          {portfolios.map((p) => {
            const isActive = p.id === selectedId;
            return (
              <button
                key={p.id}
                onClick={() => setSelectedId(p.id)}
                className={`rounded-md border px-3 py-1.5 text-sm transition-colors ${
                  isActive
                    ? "border-neutral-600 bg-neutral-700 text-neutral-100"
                    : "border-neutral-800 text-neutral-400 hover:border-neutral-700 hover:text-neutral-200"
                }`}
                title={p.description}
              >
                {p.name}
              </button>
            );
          })}
        </div>
      </Card>

      {/* Backtest body */}
      {backtest.loading && <LoadingBacktest />}
      {backtest.error && (
        <Card>
          <ErrorState message={backtest.error} onRetry={backtest.retry} />
        </Card>
      )}
      {backtest.data && <BacktestBody result={backtest.data} />}
    </>
  );
}

function LoadingBacktest() {
  return (
    <div className="space-y-6">
      <Card>
        <CardTitle>Running walk-forward backtest</CardTitle>
        <p className="mb-4 max-w-2xl text-sm text-neutral-400">
          Running the walk-forward backtest — the first load can take a couple of
          minutes while the HMM is re-fit across the out-of-sample period.
          Subsequent loads are served from cache.
        </p>
        <Skeleton className="h-72" />
      </Card>
      <Card>
        <Skeleton className="h-40" />
      </Card>
    </div>
  );
}

function BacktestBody({ result }: { result: BacktestResult }) {
  const strategies = orderedStrategies(result);

  return (
    <div className="space-y-6">
      {/* Cumulative return chart + regime overlay */}
      <Card>
        <CardTitle hint="Growth of $1 (cumulative return) for each strategy over the out-of-sample period. Equity curves start at 1.0; shown here as percent cumulative growth.">
          Cumulative return
        </CardTitle>
        <CumulativeReturnChart result={result} strategies={strategies} />
        <div className="mt-4 space-y-2">
          <RegimeRibbon
            label="Active regime (HMM Viterbi)"
            hint="walk-forward regime over the backtest window"
            dates={result.dates}
            labels={result.regime_overlay}
          />
          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <RibbonLegend />
            {result.dates.length > 0 && (
              <span className="text-xs text-neutral-600">
                {result.dates[0]} → {result.dates[result.dates.length - 1]} (
                {result.dates.length} days)
              </span>
            )}
          </div>
        </div>
      </Card>

      {/* What the backtest shows (honest notes) */}
      {result.notes.length > 0 && (
        <Card>
          <CardTitle hint="The honest helped/hurt findings and modeling caveats — read these alongside the headline metrics.">
            What the backtest shows
          </CardTitle>
          <ul className="space-y-2 text-sm text-neutral-300">
            {result.notes.map((note, i) => (
              <li key={i} className="flex gap-2.5">
                <span className="mt-1.5 h-1.5 w-1.5 flex-none rounded-full bg-neutral-600" />
                <span className="leading-relaxed">{note}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}

      {/* Metrics table */}
      <Card>
        <CardTitle hint="Headline performance metrics per strategy. Returns, volatility and drawdown are percentages; Sharpe, Calmar and turnover are ratios.">
          Performance metrics
        </CardTitle>
        <MetricsTable result={result} strategies={strategies} />
      </Card>

      {/* Regime-conditional Sharpe */}
      <Card>
        <div className="mb-3 flex items-center gap-2">
          <h2 className="text-sm font-medium uppercase tracking-wide text-neutral-400">
            Regime-conditional Sharpe
          </h2>
          <InfoTip text={GLOSSARY["regime_conditional_sharpe"].definition} />
        </div>
        <p className="mb-3 max-w-3xl text-xs text-neutral-500">
          This is where the honest story shows: a strategy that looks strong overall
          can have a poor Sharpe inside the crisis regime. Compare each strategy
          column-by-column rather than trusting the blended headline figure.
        </p>
        <RegimeSharpeTable result={result} strategies={strategies} />
      </Card>
    </div>
  );
}

function CumulativeReturnChart({
  result,
  strategies,
}: {
  result: BacktestResult;
  strategies: StrategyName[];
}) {
  // Build one row per date; each strategy column is (equity - 1) so the line
  // reads as cumulative percent growth from the start of the window.
  const data = useMemo(() => {
    return result.dates.map((date, i) => {
      const row: Record<string, number | string> = { date };
      for (const s of strategies) {
        const curve = result.strategies[s]?.equity_curve;
        const v = curve?.[i];
        if (v !== undefined && v !== null && !Number.isNaN(v)) {
          row[s] = v - 1;
        }
      }
      return row;
    });
  }, [result, strategies]);

  return (
    <ResponsiveContainer width="100%" height={320}>
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
        <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#6b7280" }} minTickGap={60} />
        <YAxis
          tick={{ fontSize: 10, fill: "#6b7280" }}
          tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
        />
        <RTooltip
          contentStyle={{ background: "#0b0f14", border: "1px solid #374151", fontSize: 12 }}
          labelStyle={{ color: "#9ca3af" }}
          formatter={(v: number, n: string) => [pct(v, 1), STRATEGY_LABEL[n] ?? n]}
        />
        <Legend
          formatter={(value: string) => (
            <span style={{ color: "#d4d4d4", fontSize: 12 }}>
              {STRATEGY_LABEL[value] ?? value}
            </span>
          )}
        />
        {strategies.map((s) => (
          <Line
            key={s}
            type="monotone"
            dataKey={s}
            stroke={STRATEGY_COLOR[s] ?? "#9ca3af"}
            strokeWidth={2}
            dot={false}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function MetricsTable({
  result,
  strategies,
}: {
  result: BacktestResult;
  strategies: StrategyName[];
}) {
  const fmt = (value: number | undefined, kind: "pct" | "num") => {
    if (value === undefined || value === null || Number.isNaN(value)) return "—";
    return kind === "pct" ? pct(value, 1) : num(value, 2);
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-xs uppercase tracking-wide text-neutral-500">
            <th className="py-2 pr-3 font-medium">Strategy</th>
            {METRIC_COLUMNS.map((col) => (
              <th key={col.key} className="py-2 pr-3 text-right font-medium">
                <span className="inline-flex items-center gap-1.5">
                  {col.label}
                  {col.term && GLOSSARY[col.term] && (
                    <InfoTip text={GLOSSARY[col.term].definition} />
                  )}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {strategies.map((s) => {
            const metrics = result.strategies[s]?.metrics ?? {};
            return (
              <tr key={s} className="border-b border-neutral-900 last:border-0">
                <td className="py-2 pr-3">
                  <span className="inline-flex items-center gap-2 font-medium text-neutral-200">
                    <span
                      className="h-2.5 w-2.5 rounded-sm"
                      style={{ backgroundColor: STRATEGY_COLOR[s] ?? "#9ca3af" }}
                    />
                    {STRATEGY_LABEL[s] ?? s}
                  </span>
                </td>
                {METRIC_COLUMNS.map((col) => (
                  <td
                    key={col.key}
                    className="py-2 pr-3 text-right tabular-nums text-neutral-300"
                  >
                    {fmt(metrics[col.key], col.kind)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function RegimeSharpeTable({
  result,
  strategies,
}: {
  result: BacktestResult;
  strategies: StrategyName[];
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-xs uppercase tracking-wide text-neutral-500">
            <th className="py-2 pr-3 font-medium">Strategy</th>
            {REGIMES.map((r) => (
              <th key={r} className="py-2 pr-3 text-right font-medium">
                <span style={{ color: REGIME_DISPLAY[r].color }}>
                  {REGIME_DISPLAY[r].title}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {strategies.map((s) => {
            const conditional = result.strategies[s]?.regime_conditional_sharpe;
            return (
              <tr key={s} className="border-b border-neutral-900 last:border-0">
                <td className="py-2 pr-3">
                  <span className="inline-flex items-center gap-2 font-medium text-neutral-200">
                    <span
                      className="h-2.5 w-2.5 rounded-sm"
                      style={{ backgroundColor: STRATEGY_COLOR[s] ?? "#9ca3af" }}
                    />
                    {STRATEGY_LABEL[s] ?? s}
                  </span>
                </td>
                {REGIMES.map((r) => {
                  const v = conditional?.[r as RegimeLabel];
                  return (
                    <td
                      key={r}
                      className="py-2 pr-3 text-right tabular-nums text-neutral-300"
                    >
                      {num(v, 2)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
