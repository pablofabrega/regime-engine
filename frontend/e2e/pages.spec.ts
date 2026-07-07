import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { SCREENSHOT_DIR } from "../playwright.config";
import { ROUTES } from "./routes";

test.beforeAll(() => {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
});

/**
 * Each product page must: render its <h1>, finish loading (no skeletons left),
 * and reach the success state (no "Failed to load." error card) when talking to
 * the live backend. A full-page screenshot is captured for the README.
 */
for (const route of ROUTES) {
  test(`${route.slug} loads end-to-end without error`, async ({ page }) => {
    await page.goto(route.path, { waitUntil: "domcontentloaded" });

    await expect(page.getByRole("heading", { level: 1, name: route.h1 })).toBeVisible();

    // Loading skeletons (.animate-pulse) are replaced by data on success or by
    // an error card on failure — wait for them all to clear before judging.
    await expect(page.locator(".animate-pulse")).toHaveCount(0);

    // The shared ErrorState component renders this exact text on any fetch
    // failure. Zero of them means every data section loaded successfully.
    await expect(page.getByText("Failed to load.")).toHaveCount(0);

    // Grow the viewport to fit the whole page, then take a normal screenshot.
    // A fullPage capture re-renders at content height and drops SVG <path>
    // fills (Recharts areas/bars) in headless Chromium; sizing the viewport
    // instead paints every chart correctly.
    const contentHeight = await page.evaluate(() => document.documentElement.scrollHeight);
    await page.setViewportSize({ width: 1440, height: Math.min(contentHeight + 24, 6000) });

    // Let Recharts finish its mount animation (~1.5s for bars/areas).
    await page.waitForTimeout(2000);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${route.slug}.png`) });
  });
}
