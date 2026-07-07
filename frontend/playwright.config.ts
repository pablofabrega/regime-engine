import { defineConfig, devices } from "@playwright/test";
import path from "node:path";

/**
 * E2E config for the regime-engine frontend.
 *
 * The suite drives the real Next.js app against a running FastAPI backend, so
 * it verifies the full stack end to end (not mocked). Playwright starts the
 * frontend dev server itself; the backend must already be running on
 * NEXT_PUBLIC_API_BASE_URL (default http://localhost:8000 — see README).
 */
const BASE_URL = process.env.BASE_URL ?? "http://localhost:3000";
const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export const SCREENSHOT_DIR = path.resolve(__dirname, "..", "docs", "screenshots");

export default defineConfig({
  testDir: "./e2e",
  // Cold analytics requests (HMM fit, walk-forward backtest) can take a while
  // on the first hit, so give each test and assertion generous headroom.
  timeout: 120_000,
  expect: { timeout: 90_000 },
  // One worker keeps screenshots deterministic and avoids hammering the
  // single-process backend with concurrent cold requests.
  workers: 1,
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    ...devices["Desktop Chrome"],
    baseURL: BASE_URL,
    viewport: { width: 1440, height: 900 },
    trace: "on-first-retry",
  },
  webServer: {
    command: "npm run dev",
    url: BASE_URL,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
    env: { NEXT_PUBLIC_API_BASE_URL: API_BASE_URL },
  },
});
