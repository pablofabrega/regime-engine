"use client";

import { regimeColor, REGIME_DISPLAY, type RegimeLabel } from "@/lib/types";

/**
 * A single horizontal "regime ribbon": one thin colored segment per date,
 * laid out as an equal-width flex row. Stacking several ribbons that share the
 * same date axis makes model (dis)agreement visible at a glance — vertical
 * stripes of matching color = agreement; color mismatches = disagreement.
 *
 * Kept performant for up to ~2520 points by rendering plain divs (no SVG /
 * per-point chart machinery) with flex:1 sizing.
 */
export function RegimeRibbon({
  label,
  hint,
  dates,
  labels,
}: {
  label: string;
  hint?: string;
  dates: string[];
  labels: (string | null)[];
}) {
  return (
    <div>
      <div className="mb-1 flex items-center gap-1.5 text-xs text-neutral-400">
        <span className="font-medium text-neutral-300">{label}</span>
        {hint && <span className="text-neutral-600">— {hint}</span>}
      </div>
      <div className="flex h-6 w-full overflow-hidden rounded border border-neutral-800">
        {labels.map((lab, i) => {
          const d = lab && lab in REGIME_DISPLAY ? REGIME_DISPLAY[lab as RegimeLabel].title : "—";
          return (
            <div
              key={i}
              className="h-full"
              style={{ flex: "1 1 0%", backgroundColor: regimeColor(lab) }}
              title={`${dates[i]}: ${d}`}
            />
          );
        })}
      </div>
    </div>
  );
}

/** Compact legend mapping ribbon colors back to regime names. */
export function RibbonLegend() {
  return (
    <div className="flex flex-wrap items-center gap-4 text-xs text-neutral-400">
      {(["risk_on", "elevated", "crisis"] as RegimeLabel[]).map((r) => (
        <span key={r} className="inline-flex items-center gap-1.5">
          <span
            className="h-2.5 w-2.5 rounded-sm"
            style={{ backgroundColor: REGIME_DISPLAY[r].color }}
          />
          {REGIME_DISPLAY[r].title}
        </span>
      ))}
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: "#6b7280" }} />
        No data
      </span>
    </div>
  );
}
