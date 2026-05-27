"use client";

import { PRESETS } from "@/lib/presets";

export function PortfolioSummary() {
  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-6">
      <h2 className="text-sm font-medium uppercase tracking-wide text-neutral-400">
        Preset portfolios
      </h2>
      <p className="mt-2 text-xs text-neutral-500">
        Phase 1 ships preset definitions. Live holdings, regime-conditional vol, and Fama-French
        exposures will render here once the portfolio endpoints come online in phase 3.
      </p>
      <ul className="mt-4 space-y-3">
        {PRESETS.map((p) => (
          <li key={p.key} className="rounded border border-neutral-800 p-3">
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium text-neutral-200">{p.name}</span>
              <span className="text-xs text-neutral-500">
                {Object.keys(p.weights).length} holdings
              </span>
            </div>
            <p className="mt-1 text-xs text-neutral-500">{p.description}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}
