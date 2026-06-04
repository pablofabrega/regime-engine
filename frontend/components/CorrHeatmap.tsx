"use client";

import { num } from "@/lib/format";

/**
 * Maps a correlation value in [-1, 1] to a diverging color:
 *   -1 → blue, 0 → neutral grey, +1 → red.
 * Opacity scales with |value| so weak correlations read as muted.
 */
function corrColor(v: number): string {
  const clamped = Math.max(-1, Math.min(1, v));
  const intensity = Math.abs(clamped); // 0 (neutral) .. 1 (strong)
  const alpha = 0.12 + intensity * 0.78;
  // Blue for negative, red for positive.
  const rgb = clamped >= 0 ? "220,38,38" : "37,99,235";
  return `rgba(${rgb},${alpha.toFixed(3)})`;
}

/**
 * Small NxN correlation heatmap.
 *
 * When `baseline` is provided, any cell whose value differs from the
 * corresponding baseline cell by more than `highlightThreshold` (default 0.25)
 * gets a bright border — this is the "correlations shift across regimes" signal.
 */
export function CorrHeatmap({
  assets,
  matrix,
  baseline,
  highlightThreshold = 0.25,
}: {
  assets: string[];
  matrix: number[][];
  baseline?: number[][];
  highlightThreshold?: number;
}) {
  const n = assets.length;
  return (
    <div className="inline-block">
      <div
        className="grid gap-[2px]"
        style={{ gridTemplateColumns: `2.6rem repeat(${n}, minmax(1.6rem, 1fr))` }}
      >
        {/* top-left corner spacer */}
        <div />
        {/* column headers */}
        {assets.map((a) => (
          <div
            key={`col-${a}`}
            className="truncate px-0.5 text-center text-[9px] font-medium text-neutral-500"
            title={a}
          >
            {a}
          </div>
        ))}

        {assets.map((rowAsset, i) => (
          <Row key={`row-${rowAsset}`}>
            <div className="flex items-center justify-end pr-1 text-[9px] font-medium text-neutral-500">
              {rowAsset}
            </div>
            {assets.map((colAsset, j) => {
              const v = matrix[i]?.[j] ?? 0;
              const base = baseline?.[i]?.[j];
              const shifted =
                base !== undefined && Math.abs(v - base) > highlightThreshold && i !== j;
              return (
                <div
                  key={`${rowAsset}-${colAsset}`}
                  title={`${rowAsset} / ${colAsset}: ${num(v)}${
                    base !== undefined ? ` (uncond ${num(base)}, Δ ${num(v - base)})` : ""
                  }`}
                  className={`flex h-7 items-center justify-center rounded-sm text-[9px] tabular-nums text-neutral-100 ${
                    shifted ? "ring-2 ring-amber-400 ring-offset-0" : ""
                  }`}
                  style={{ backgroundColor: corrColor(v) }}
                >
                  {num(v, 1)}
                </div>
              );
            })}
          </Row>
        ))}
      </div>
    </div>
  );
}

// `display: contents` so the row's children participate in the parent grid.
function Row({ children }: { children: React.ReactNode }) {
  return <div className="contents">{children}</div>;
}
