"use client";

import { useMemo, useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import type { RegimeHistory } from "@/lib/types";
import { num, pct } from "@/lib/format";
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
import { RegimeRibbon, RibbonLegend } from "@/components/RegimeRibbon";

const LOOKBACKS: { days: number; label: string }[] = [
  { days: 252, label: "1Y" },
  { days: 756, label: "3Y" },
  { days: 2520, label: "10Y" },
];

interface Spell {
  regime: string;
  start: string;
  end: string;
  duration_days: number;
}

/** Collapse a per-day Viterbi label series into contiguous spells. */
function toSpells(dates: string[], labels: (string | null)[]): Spell[] {
  const spells: Spell[] = [];
  for (let i = 0; i < labels.length; i++) {
    const lab = labels[i];
    if (lab == null) continue;
    const last = spells[spells.length - 1];
    if (last && last.regime === lab) {
      last.end = dates[i];
      last.duration_days += 1;
    } else {
      spells.push({ regime: lab, start: dates[i], end: dates[i], duration_days: 1 });
    }
  }
  return spells;
}

/** Fraction of dates where every supplied label series agrees (all non-null & equal). */
function agreementFraction(series: (string | null)[][]): number {
  const n = series[0]?.length ?? 0;
  if (n === 0) return NaN;
  let agree = 0;
  let counted = 0;
  for (let i = 0; i < n; i++) {
    const vals = series.map((s) => s[i]);
    if (vals.some((v) => v == null)) continue;
    counted += 1;
    if (vals.every((v) => v === vals[0])) agree += 1;
  }
  return counted === 0 ? NaN : agree / counted;
}

export default function ExplorerPage() {
  const [lookback, setLookback] = useState(756);
  const history = useApi<RegimeHistory>(() => api.regimeHistory(lookback), [lookback]);
  const similar = useApi(() => api.similarPeriods(3), []);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Regime explorer"
        subtitle="Where the baseline and HMM agree and disagree, and the historical periods most like today."
      />

      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <CardTitle hint="Three regime classifiers on one shared time axis. Each ribbon is one colored segment per trading day. Vertical stripes of matching color mean the models agree; mismatches mark the disagreements.">
            Model comparison
          </CardTitle>
          <div className="flex gap-1 rounded-md border border-neutral-800 p-0.5 text-xs">
            {LOOKBACKS.map((l) => (
              <button
                key={l.days}
                onClick={() => setLookback(l.days)}
                className={`rounded px-2.5 py-1 ${
                  lookback === l.days
                    ? "bg-neutral-700 text-neutral-100"
                    : "text-neutral-400 hover:text-neutral-200"
                }`}
              >
                {l.label}
              </button>
            ))}
          </div>
        </div>

        {history.loading && (
          <div className="mt-2 space-y-3">
            <Skeleton className="h-6" />
            <Skeleton className="h-6" />
            <Skeleton className="h-6" />
          </div>
        )}
        {history.error && <ErrorState message={history.error} onRetry={history.retry} />}
        {history.data && <Comparison history={history.data} />}
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardTitle hint="HMM Viterbi labels collapsed into contiguous spells — the single most likely regime per day, grouped into runs. Most recent spells first.">
            Historical regime periods (HMM)
          </CardTitle>
          {history.loading && <Skeleton className="h-64" />}
          {history.error && <ErrorState message={history.error} onRetry={history.retry} />}
          {history.data && <PeriodsTable history={history.data} />}
        </Card>

        <Card>
          <CardTitle hint="The three historical days whose feature vector is most similar to today's, by cosine similarity (1.0 = identical direction). Their HMM regime hints at analogous conditions.">
            Similar historical periods
          </CardTitle>
          {similar.loading && (
            <div className="space-y-3">
              <Skeleton className="h-20" />
              <Skeleton className="h-20" />
              <Skeleton className="h-20" />
            </div>
          )}
          {similar.error && <ErrorState message={similar.error} onRetry={similar.retry} />}
          {similar.data && (
            <div className="space-y-3">
              {similar.data.length === 0 && (
                <p className="text-sm text-neutral-400">No similar periods returned.</p>
              )}
              {similar.data.map((p, i) => (
                <div
                  key={`${p.date}-${i}`}
                  className="flex items-center justify-between gap-4 rounded border border-neutral-800 bg-neutral-950/40 p-3"
                >
                  <div className="flex items-center gap-3">
                    <div className="flex h-7 w-7 items-center justify-center rounded-full border border-neutral-700 text-xs tabular-nums text-neutral-400">
                      {i + 1}
                    </div>
                    <div>
                      <div className="text-sm font-medium text-neutral-200">{p.date}</div>
                      <div className="mt-0.5">
                        <RegimeBadge label={p.regime_hmm} />
                      </div>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="flex items-center justify-end gap-1.5 text-xs text-neutral-400">
                      similarity
                      <InfoTip text="Cosine similarity between today's feature vector and this historical day's — 1.0 is identical direction." />
                    </div>
                    <div className="mt-1 text-lg font-semibold tabular-nums text-neutral-100">
                      {num(p.similarity, 3)}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

function Comparison({ history }: { history: RegimeHistory }) {
  const { dates, hmm_viterbi, baseline_threshold, baseline_kmeans } = history;

  const allAgree = useMemo(
    () => agreementFraction([hmm_viterbi, baseline_threshold, baseline_kmeans]),
    [hmm_viterbi, baseline_threshold, baseline_kmeans]
  );
  const hmmVsThreshold = useMemo(
    () => agreementFraction([hmm_viterbi, baseline_threshold]),
    [hmm_viterbi, baseline_threshold]
  );

  const span =
    dates.length > 0 ? `${dates[0]} → ${dates[dates.length - 1]} (${dates.length} days)` : "";

  return (
    <div className="mt-2 space-y-5">
      <div className="space-y-3">
        <RegimeRibbon
          label="HMM (Viterbi)"
          hint="most likely state sequence"
          dates={dates}
          labels={hmm_viterbi}
        />
        <RegimeRibbon
          label="Baseline — threshold rules"
          dates={dates}
          labels={baseline_threshold}
        />
        <RegimeRibbon
          label="Baseline — k-means (k=3)"
          dates={dates}
          labels={baseline_kmeans}
        />
        <div className="flex items-center justify-between gap-3 pt-1">
          <RibbonLegend />
          <span className="text-xs text-neutral-600">{span}</span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Metric
          label="All three models agree"
          value={pct(allAgree, 1)}
        />
        <Metric
          term="viterbi"
          label="HMM vs threshold agree"
          value={pct(hmmVsThreshold, 1)}
        />
      </div>
    </div>
  );
}

function PeriodsTable({ history }: { history: RegimeHistory }) {
  const spells = useMemo(
    () => toSpells(history.dates, history.hmm_viterbi).slice(-12).reverse(),
    [history.dates, history.hmm_viterbi]
  );

  if (spells.length === 0)
    return <p className="text-sm text-neutral-400">No regime spells in this window.</p>;

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-xs uppercase tracking-wide text-neutral-500">
            <th className="py-2 pr-3 font-medium">Regime</th>
            <th className="py-2 pr-3 font-medium">Start</th>
            <th className="py-2 pr-3 font-medium">End</th>
            <th className="py-2 text-right font-medium">Days</th>
          </tr>
        </thead>
        <tbody>
          {spells.map((s, i) => (
            <tr key={`${s.start}-${i}`} className="border-b border-neutral-900 last:border-0">
              <td className="py-2 pr-3">
                <RegimeBadge label={s.regime} />
              </td>
              <td className="py-2 pr-3 tabular-nums text-neutral-300">{s.start}</td>
              <td className="py-2 pr-3 tabular-nums text-neutral-300">{s.end}</td>
              <td className="py-2 text-right tabular-nums text-neutral-300">{s.duration_days}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
