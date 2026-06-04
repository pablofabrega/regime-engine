// Number formatting helpers shared across pages.

export const pct = (x: number | null | undefined, dp = 1): string =>
  x === null || x === undefined || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(dp)}%`;

export const num = (x: number | null | undefined, dp = 2): string =>
  x === null || x === undefined || Number.isNaN(x) ? "—" : x.toFixed(dp);

export const signed = (x: number | null | undefined, dp = 2): string =>
  x === null || x === undefined || Number.isNaN(x) ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(dp)}`;

export const sigma = (x: number | null | undefined, dp = 2): string =>
  x === null || x === undefined || Number.isNaN(x) ? "—" : `${signed(x, dp)}σ`;
