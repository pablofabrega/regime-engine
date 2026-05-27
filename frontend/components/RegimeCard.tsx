"use client";

import { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";
import { FEATURE_LABELS, REGIME_DISPLAY, type RegimeSnapshot } from "@/lib/types";

type ModelName = "baseline_threshold" | "baseline_kmeans";

export function RegimeCard() {
  const [model, setModel] = useState<ModelName>("baseline_threshold");
  const [snap, setSnap] = useState<RegimeSnapshot | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErr(null);
    apiGet<RegimeSnapshot>(`/regime/current?model=${model}`)
      .then((data) => {
        if (!cancelled) setSnap(data);
      })
      .catch((e: Error) => {
        if (!cancelled) setErr(e.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model]);

  const display = snap ? REGIME_DISPLAY[snap.label] : null;

  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-medium uppercase tracking-wide text-neutral-400">
          Current regime
        </h2>
        <div className="flex gap-1 rounded-md border border-neutral-800 p-0.5 text-xs">
          <ModelButton label="Threshold" active={model === "baseline_threshold"} onClick={() => setModel("baseline_threshold")} />
          <ModelButton label="K-means" active={model === "baseline_kmeans"} onClick={() => setModel("baseline_kmeans")} />
        </div>
      </div>

      {loading && <div className="mt-6 h-24 animate-pulse rounded bg-neutral-800" />}

      {err && (
        <div className="mt-4 rounded border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
          Failed to load regime snapshot: {err}
        </div>
      )}

      {snap && display && (
        <>
          <div className="mt-4 flex items-baseline gap-4">
            <span className={`text-4xl font-semibold ${display.tone}`}>{display.title}</span>
            <span className="text-xs text-neutral-500">as of {snap.as_of}</span>
          </div>
          <p className="mt-2 text-sm text-neutral-400">{display.blurb}</p>

          <div className="mt-6 space-y-2">
            <div className="text-xs font-medium uppercase tracking-wide text-neutral-500">
              Model confidence
            </div>
            {(["risk_on", "elevated", "crisis"] as const).map((k) => (
              <div key={k} className="flex items-center gap-3">
                <div className="w-24 text-xs text-neutral-400">{REGIME_DISPLAY[k].title}</div>
                <div className="relative h-2 flex-1 overflow-hidden rounded bg-neutral-800">
                  <div
                    className="h-full bg-neutral-400"
                    style={{ width: `${(snap.posterior[k] * 100).toFixed(1)}%` }}
                  />
                </div>
                <div className="w-12 text-right text-xs tabular-nums text-neutral-400">
                  {(snap.posterior[k] * 100).toFixed(0)}%
                </div>
              </div>
            ))}
          </div>

          <div className="mt-6">
            <div className="text-xs font-medium uppercase tracking-wide text-neutral-500">
              Key drivers
            </div>
            <ul className="mt-2 space-y-1 text-sm">
              {snap.key_drivers.map((d) => (
                <li key={d.feature} className="flex items-center justify-between gap-3">
                  <span className="text-neutral-300">{FEATURE_LABELS[d.feature] ?? d.feature}</span>
                  <span
                    className={`tabular-nums ${d.direction === "high" ? "text-red-300" : "text-emerald-300"}`}
                  >
                    {d.z_score >= 0 ? "+" : ""}
                    {d.z_score.toFixed(2)}σ
                  </span>
                </li>
              ))}
            </ul>
          </div>

          {snap.hy_spread_proxy_active && (
            <div className="mt-4 rounded border border-amber-900 bg-amber-950/30 p-3 text-xs text-amber-200">
              HY credit spread is using an ETF-based proxy (HYG/IEF). Set{" "}
              <code className="rounded bg-neutral-900 px-1 py-0.5">FRED_API_KEY</code> for the true
              ICE BofA OAS series.
            </div>
          )}

          <p className="mt-4 text-xs text-neutral-500">
            Phase 1 baseline classifier. HMM, regime-conditional covariance, and rebalancing
            recommendations land in later phases.
          </p>
        </>
      )}
    </div>
  );
}

function ModelButton({ label, active, onClick }: { label: string; active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={`rounded px-2 py-1 ${active ? "bg-neutral-700 text-neutral-100" : "text-neutral-400 hover:text-neutral-200"}`}
    >
      {label}
    </button>
  );
}
