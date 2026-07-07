import { test, expect } from "@playwright/test";
import { ROUTES } from "./routes";

/**
 * The primary navigation flow: starting from the home page, every nav link
 * routes to the right page and renders its heading. Exercises the client-side
 * router and the shared Nav component across all seven pages.
 */
test("primary nav routes between all seven pages", async ({ page }) => {
  await page.goto("/", { waitUntil: "domcontentloaded" });

  for (const route of ROUTES) {
    await page.getByRole("link", { name: route.navLabel, exact: true }).click();
    await expect(page).toHaveURL(new RegExp(`${route.path === "/" ? "/$" : route.path}`));
    await expect(page.getByRole("heading", { level: 1, name: route.h1 })).toBeVisible();
  }
});
