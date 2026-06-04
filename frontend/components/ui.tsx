"use client";

import type { ReactNode } from "react";
import { REGIME_DISPLAY, type RegimeLabel } from "@/lib/types";
import { GLOSSARY } from "@/lib/glossary";

// --- containers --------------------------------------------------------------

export function Card({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={`rounded-lg border border-neutral-800 bg-neutral-900/50 p-5 ${className}`}>
      {children}
    </div>
  );
}

export function CardTitle({ children, hint }: { children: ReactNode; hint?: string }) {
  return (
    <div className="mb-3 flex items-center gap-2">
      <h2 className="text-sm font-medium uppercase tracking-wide text-neutral-400">{children}</h2>
      {hint && <InfoTip text={hint} />}
    </div>
  );
}

export function PageHeader({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <header className="mb-6 space-y-1">
      <h1 className="text-3xl font-semibold tracking-tight">{title}</h1>
      {subtitle && <p className="text-sm text-neutral-400">{subtitle}</p>}
    </header>
  );
}

// --- tooltips ----------------------------------------------------------------

export function InfoTip({ text }: { text: string }) {
  return (
    <span className="group relative inline-flex cursor-help items-center">
      <span className="flex h-3.5 w-3.5 items-center justify-center rounded-full border border-neutral-600 text-[9px] font-bold text-neutral-400">
        ?
      </span>
      <span className="pointer-events-none absolute left-1/2 top-5 z-20 hidden w-64 -translate-x-1/2 rounded-md border border-neutral-700 bg-neutral-950 p-2.5 text-xs leading-relaxed text-neutral-300 shadow-xl group-hover:block">
        {text}
      </span>
    </span>
  );
}

/** A labeled metric value with a glossary-backed tooltip (keyed by `term`). */
export function Metric({
  term,
  label,
  value,
  tone,
}: {
  term?: keyof typeof GLOSSARY | string;
  label: string;
  value: ReactNode;
  tone?: string;
}) {
  const entry = term ? GLOSSARY[term as string] : undefined;
  return (
    <div className="rounded border border-neutral-800 bg-neutral-950/40 p-3">
      <div className="flex items-center gap-1.5">
        <span className="text-xs text-neutral-400">{label}</span>
        {entry && <InfoTip text={entry.definition} />}
      </div>
      <div className={`mt-1 text-xl font-semibold tabular-nums ${tone ?? "text-neutral-100"}`}>
        {value}
      </div>
    </div>
  );
}

// --- states ------------------------------------------------------------------

export function Skeleton({ className = "h-24" }: { className?: string }) {
  return <div className={`animate-pulse rounded bg-neutral-800 ${className}`} />;
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rounded border border-red-900 bg-red-950/40 p-4 text-sm text-red-300">
      <p className="font-medium">Failed to load.</p>
      <p className="mt-1 break-words text-red-400/80">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-3 rounded border border-red-800 px-3 py-1 text-xs text-red-200 hover:bg-red-900/40"
        >
          Retry
        </button>
      )}
    </div>
  );
}

// --- regime visuals ----------------------------------------------------------

export function RegimeBadge({ label, large = false }: { label: string; large?: boolean }) {
  const d = REGIME_DISPLAY[label as RegimeLabel];
  if (!d) return <span className="text-neutral-400">{label}</span>;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-medium ${
        large ? "px-3 py-1 text-sm" : "px-2 py-0.5 text-xs"
      }`}
      style={{ backgroundColor: `${d.color}22`, color: d.color }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: d.color }} />
      {d.title}
    </span>
  );
}

/** Horizontal posterior/confidence bars for the three regimes. */
export function PosteriorBars({ posterior }: { posterior: Record<string, number> }) {
  return (
    <div className="space-y-2">
      {(["risk_on", "elevated", "crisis"] as RegimeLabel[]).map((k) => (
        <div key={k} className="flex items-center gap-3">
          <div className="w-20 text-xs text-neutral-400">{REGIME_DISPLAY[k].title}</div>
          <div className="relative h-2 flex-1 overflow-hidden rounded bg-neutral-800">
            <div
              className="h-full"
              style={{
                width: `${((posterior[k] ?? 0) * 100).toFixed(1)}%`,
                backgroundColor: REGIME_DISPLAY[k].color,
              }}
            />
          </div>
          <div className="w-10 text-right text-xs tabular-nums text-neutral-400">
            {((posterior[k] ?? 0) * 100).toFixed(0)}%
          </div>
        </div>
      ))}
    </div>
  );
}
