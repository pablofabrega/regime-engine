"use client";

import { useState } from "react";
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import {
  FEATURE_LABELS,
  REGIME_DISPLAY,
  REGIMES,
  type RegimeLabel,
  type RegimeModelName,
} from "@/lib/types";
import { sigma } from "@/lib/format";
import {
  Card,
  CardTitle,
  ErrorState,
  InfoTip,
  Metric,
  PosteriorBars,
  RegimeBadge,
  Skeleton,
} from "@/components/ui";

const MODELS: { id: RegimeModelName; label: string }[] = [
  { id: "hmm", label: "HMM" },
  { id: "baseline_threshold", label: "Threshold" },
  { id: "baseline_kmeans", label: "K-means" },
];

export function RegimeOverview() {
  const [model, setModel] = useState<RegimeModelName>("hmm");
  const current = useApi(() => api.regimeCurrent(model), [model]);
  const history = useApi(() => api.regimeHistory(252), []);
  const summary = useApi(() => api.hmmSummary(), []);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle hint="The regime the selected model assigns to today, with its confidence across the three states.">
                Current regime
              </CardTitle>
              <div className="flex gap-1 rounded-md border border-neutral-800 p-0.5 text-xs">
                {MODELS.map((m) => (
                  <button
                    key={m.id}
                    onClick={() => setModel(m.id)}
                    className={`rounded px-2 py-1 ${
                      model === m.id
                        ? "bg-neutral-700 text-neutral-100"
                        : "text-neutral-400 hover:text-neutral-200"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            {current.loading && <Skeleton className="mt-2 h-40" />}
            {current.error && <ErrorState message={current.error} onRetry={current.retry} />}
            {current.data && (
              <>
                <div className="mt-2 flex items-baseline gap-4">
                  <RegimeBadge label={current.data.label} large />
                  <span className="text-xs text-neutral-500">as of {current.data.as_of}</span>
                </div>
                <p className="mt-2 text-sm text-neutral-400">
                  {REGIME_DISPLAY[current.data.label]?.blurb}
                </p>

                <div className="mt-5">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-neutral-500">
                    Model confidence
                    <InfoTip text="Posterior probability per regime. For the HMM this is the forward-filtered estimate (no lookahead); the threshold model is a hard 100% on one regime." />
                  </div>
                  <PosteriorBars posterior={current.data.posterior} />
                </div>

                <div className="mt-5">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-neutral-500">
                    Key drivers
                    <InfoTip text="The three features with the largest |z-score| today — what is pushing the regime assignment." />
                  </div>
                  <ul className="space-y-1 text-sm">
                    {current.data.key_drivers.map((d) => (
                      <li key={d.feature} className="flex items-center justify-between gap-3">
                        <span className="text-neutral-300">
                          {FEATURE_LABELS[d.feature] ?? d.feature}
                        </span>
                        <span
                          className={`tabular-nums ${
                            d.direction === "high" ? "text-red-300" : "text-emerald-300"
                          }`}
                        >
                          {sigma(d.z_score)}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>

                {current.data.hy_spread_proxy_active && (
                  <div className="mt-4 rounded border border-amber-900 bg-amber-950/30 p-3 text-xs text-amber-200">
                    HY credit spread is using an ETF-based proxy (HYG/IEF). Set{" "}
                    <code className="rounded bg-neutral-900 px-1 py-0.5">FRED_API_KEY</code> for the
                    true ICE BofA OAS series.
                  </div>
                )}
              </>
            )}
          </Card>
        </div>

        <Warnings />
      </div>

      <Card>
        <CardTitle hint="Stacked forward-filtered HMM posterior probabilities over the trailing 252 trading days. The filtered estimate uses only past data at each point.">
          Regime history (trailing 252 days)
        </CardTitle>
        {history.loading && <Skeleton className="h-64" />}
        {history.error && <ErrorState message={history.error} onRetry={history.retry} />}
        {history.data && <RegimeHistoryChart history={history.data} />}
      </Card>

      <Card>
        <CardTitle hint="HMM transition matrix A[i,j] = P(regime i today → regime j tomorrow). High diagonals mean regimes are persistent.">
          Transition matrix
        </CardTitle>
        {summary.loading && <Skeleton className="h-40" />}
        {summary.error && <ErrorState message={summary.error} onRetry={summary.retry} />}
        {summary.data && (
          <div className="flex flex-wrap items-start gap-8">
            <TransitionHeatmap matrix={summary.data.transition_matrix} />
            <div className="space-y-2 text-sm">
              <div className="text-xs uppercase tracking-wide text-neutral-500">
                Expected duration (trading days)
              </div>
              {REGIMES.map((r) => (
                <div key={r} className="flex items-center justify-between gap-6">
                  <RegimeBadge label={r} />
                  <span className="tabular-nums text-neutral-300">
                    {summary.data!.expected_durations[r]?.toFixed(0)}
                  </span>
                </div>
              ))}
              <p className="max-w-xs pt-2 text-xs text-neutral-500">
                Trained {summary.data.train_start} → {summary.data.train_end} (
                {summary.data.n_train_obs.toLocaleString()} obs).
              </p>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}

function Warnings() {
  const hmm = useApi(() => api.regimeCurrent("hmm"), []);
  return (
    <Card>
      <CardTitle hint="Derived flags from the current feature z-scores and regime — the conditions a risk manager would watch.">
        Current warnings
      </CardTitle>
      {hmm.loading && <Skeleton className="h-40" />}
      {hmm.error && <ErrorState message={hmm.error} onRetry={hmm.retry} />}
      {hmm.data && <WarningList drivers={hmm.data.key_drivers} label={hmm.data.label} />}
    </Card>
  );
}

function WarningList({
  drivers,
  label,
}: {
  drivers: { feature: string; z_score: number }[];
  label: string;
}) {
  const z = (f: string) => drivers.find((d) => d.feature === f)?.z_score ?? 0;
  const warnings: { text: string; level: "warn" | "crit" }[] = [];
  if (label === "crisis") warnings.push({ text: "HMM is in the crisis / risk-off regime.", level: "crit" });
  if (z("vix_z") > 1) warnings.push({ text: `VIX elevated (${sigma(z("vix_z"))}).`, level: "warn" });
  if (z("hy_spread_z") > 1)
    warnings.push({ text: `Credit stress: HY spread ${sigma(z("hy_spread_z"))}.`, level: "crit" });
  if (z("yield_curve_z") < -1)
    warnings.push({ text: `Yield curve inverted (${sigma(z("yield_curve_z"))}).`, level: "warn" });
  if (z("drawdown_63d_z") < -1)
    warnings.push({ text: `Drawdown deepening (${sigma(z("drawdown_63d_z"))}).`, level: "warn" });

  if (warnings.length === 0)
    return <p className="text-sm text-neutral-400">No active warnings — conditions are benign.</p>;
  return (
    <ul className="space-y-2">
      {warnings.map((w, i) => (
        <li
          key={i}
          className={`rounded border p-2.5 text-xs ${
            w.level === "crit"
              ? "border-red-900 bg-red-950/30 text-red-300"
              : "border-amber-900 bg-amber-950/30 text-amber-200"
          }`}
        >
          {w.text}
        </li>
      ))}
    </ul>
  );
}

function RegimeHistoryChart({
  history,
}: {
  history: { dates: string[]; hmm_posteriors: Record<RegimeLabel, number[]> };
}) {
  const data = history.dates.map((d, i) => ({
    date: d,
    risk_on: history.hmm_posteriors.risk_on[i],
    elevated: history.hmm_posteriors.elevated[i],
    crisis: history.hmm_posteriors.crisis[i],
  }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <AreaChart data={data} stackOffset="expand" margin={{ top: 4, right: 8, bottom: 0, left: -20 }}>
        <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#6b7280" }} minTickGap={60} />
        <YAxis tick={{ fontSize: 10, fill: "#6b7280" }} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
        <RTooltip
          contentStyle={{ background: "#0b0f14", border: "1px solid #374151", fontSize: 12 }}
          formatter={(v: number, n: string) => [`${(v * 100).toFixed(0)}%`, REGIME_DISPLAY[n as RegimeLabel]?.title ?? n]}
        />
        {REGIMES.map((r) => (
          <Area
            key={r}
            type="monotone"
            dataKey={r}
            stackId="1"
            stroke={REGIME_DISPLAY[r].color}
            fill={REGIME_DISPLAY[r].color}
            fillOpacity={0.7}
          />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}

function TransitionHeatmap({ matrix }: { matrix: Record<string, Record<string, number>> }) {
  return (
    <div>
      <div className="grid grid-cols-[auto_repeat(3,3.5rem)] gap-1 text-xs">
        <div />
        {REGIMES.map((c) => (
          <div key={c} className="text-center text-[10px] text-neutral-500">
            {REGIME_DISPLAY[c].title}
          </div>
        ))}
        {REGIMES.map((rrow) => (
          <FragmentRow key={rrow} rrow={rrow} matrix={matrix} />
        ))}
      </div>
      <p className="mt-2 text-[10px] text-neutral-500">rows: today → cols: tomorrow</p>
    </div>
  );
}

function FragmentRow({
  rrow,
  matrix,
}: {
  rrow: RegimeLabel;
  matrix: Record<string, Record<string, number>>;
}) {
  return (
    <>
      <div className="flex items-center pr-1 text-[10px] text-neutral-500">
        {REGIME_DISPLAY[rrow].title}
      </div>
      {REGIMES.map((c) => {
        const v = matrix[rrow]?.[c] ?? 0;
        return (
          <div
            key={c}
            className="flex h-12 items-center justify-center rounded text-[11px] tabular-nums text-neutral-100"
            style={{ backgroundColor: `rgba(99,102,241,${0.1 + v * 0.8})` }}
          >
            {(v * 100).toFixed(0)}%
          </div>
        );
      })}
    </>
  );
}
