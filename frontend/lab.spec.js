import { test, expect } from "@playwright/test";
test.use({
  launchOptions: process.env.HG_CHROME ? { channel: "chrome" } : {},
  baseURL: process.env.HG_URL || "http://127.0.0.1:8087",
});
test("research workspace", async ({ page }) => {
  test.setTimeout(90000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setViewportSize({ width: 1440, height: 950 });
  await page.goto("/");
  const button = (name) => page.getByRole("button", { name, exact: true });
  await expect(page.getByText("V1 prediction")).toBeVisible({ timeout: 25000 });
  await page.screenshot({ path: "../reports/overview.png", fullPage: true });
  await button("Explore structure").click();
  await button("Zoom in").click();
  await button("Reset view").click();
  await page.getByText("Forces", { exact: true }).click();
  await page.getByText("Cell", { exact: true }).click();
  await expect(page.locator("line[marker-end]")).toHaveCount(19);
  const atoms = page.locator(".stage circle");
  await atoms.last().click();
  await atoms.nth(17).click({ force: true });
  await expect(page.locator(".hint")).toContainText("Å");
  await button("Run prediction").click();
  await expect(page.getByText("XYZ · 19 atoms")).toBeVisible();
  await page.getByLabel("XYZ structure").fill("bad frame");
  await button("Run prediction").click();
  await expect(page.getByRole("alert")).toBeVisible();
  await button("Upload files").click();
  await page
    .getByLabel("Structure file")
    .setInputFiles("../examples/copper-h.xyz");
  await button("Run prediction").click();
  await expect(page.getByText("copper-h.xyz")).toBeVisible();
  await button("Screening").click();
  await button("Paste XYZ").click();
  await button("Check structures").click();
  await expect(page.getByText("Reference check")).toBeVisible();
  await button("Upload files").click();
  for (const [i, name] of ["surface", "hydrogen", "copper-h"].entries()) {
    await page
      .getByLabel("Structure file")
      .nth(i)
      .setInputFiles("../examples/" + name + ".xyz");
  }
  await button("Check structures").click();
  await expect(page.getByText("Reference check")).toBeVisible();
  await button("Evaluation").click();
  await expect(page.getByText("Validation protocol")).toBeVisible();
  await page.screenshot({ path: "../reports/evaluation.png", fullPage: true });
  const download = page.waitForEvent("download");
  await button("Export training record").click();
  expect((await download).suggestedFilename()).toBe("hydrograph.json");
  await button("Benchmarks").click();
  await expect(page.getByText("Periodic V2", { exact: true })).toBeVisible();
  await button("Architecture").click();
  await expect(page.getByText("Periodic V2")).toBeVisible();
  await page.reload();
  await button("History").click();
  await page.getByPlaceholder("Search by name").fill("copper");
  await button("Open").click();
  await expect(page.getByText("copper-h.xyz")).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  for (const name of [
    "Screening",
    "Evaluation",
    "Architecture",
    "History",
    "Benchmarks",
    "Structure explorer",
    "Overview",
  ]) {
    await button(name).click();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
  }
  await page.screenshot({ path: "../reports/mobile.png", fullPage: true });
  expect(errors).toEqual([]);
});
