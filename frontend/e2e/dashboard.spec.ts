import { expect, test } from "@playwright/test";

test("overview, navigation, and architecture are usable", async ({ page }, testInfo) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /candidate retrieval/i })).toBeVisible();
  if (testInfo.project.name === "mobile") {
    await page.getByRole("button", { name: "Menu" }).click();
  }
  await page.getByRole("link", { name: "Architecture", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Architecture" })).toBeVisible();
  await expect(page.getByLabel("NudgeIQ system architecture")).toBeVisible();
});

test("seeded recommendation flow displays provenance", async ({ page }) => {
  await page.goto("/recommendations");
  await page.getByRole("button", { name: "Request recommendations" }).click();
  await expect(page.getByText("Decision provenance")).toBeVisible();
  await expect(page.getByText("Ranking score").first()).toBeVisible();
  for (const action of ["Click", "Add to cart", "Purchase"]) {
    await page.getByRole("button", { name: action, exact: true }).first().click();
    await expect(page.getByRole("status")).toContainText(/accepted|processed/i);
  }
  const promotionImpression = page.getByRole("button", {
    name: "Record promotion impression",
  });
  if (await promotionImpression.isVisible()) {
    await promotionImpression.click();
    await expect(page.getByRole("status")).toContainText(/accepted|processed/i);
    for (const action of ["Promotion click", "Redeem promotion"]) {
      await page.getByRole("button", { name: action }).first().click();
      await expect(page.getByRole("status")).toContainText(/accepted|processed/i);
    }
  }
});

test("alert action requires confirmation", async ({ page }) => {
  await page.goto("/alerts");
  const button = page.getByRole("button", { name: "Acknowledge…" }).first();
  if (await button.isVisible()) {
    await button.click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.getByRole("button", { name: "Cancel" }).click();
  }
});

test("all primary routes render explicit states without console errors", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  for (const path of [
    "/experiments",
    "/promotions",
    "/models",
    "/monitoring",
    "/alerts",
    "/shadow",
    "/replays",
    "/pipelines",
    "/system",
    "/architecture",
    "/about",
  ]) {
    await page.goto(path);
    await expect(page.locator("h1")).toBeVisible();
  }
  await page.goto("/missing-dashboard-page");
  await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("persisted experiment and operational details load", async ({ page, request }) => {
  const resources = [
    { list: "/api/experiments", route: "/experiments", id: "experiment_id" },
    { list: "/api/monitoring/runs", route: "/monitoring", id: "monitoring_run_id" },
    { list: "/api/shadow-deployments", route: "/shadow", id: "shadow_deployment_id" },
    { list: "/api/replay-runs", route: "/replays", id: "replay_run_id" },
    { list: "/api/pipelines/runs", route: "/pipelines", id: "pipeline_run_id" },
  ];
  for (const resource of resources) {
    const response = await request.get(resource.list);
    expect(response.ok()).toBeTruthy();
    const rows = (await response.json()) as Record<string, unknown>[];
    expect(rows.length).toBeGreaterThan(0);
    await page.goto(`${resource.route}/${encodeURIComponent(String(rows[0][resource.id]))}`);
    await expect(page.getByText(String(rows[0][resource.id]), { exact: false }).first()).toBeVisible();
    await page.reload();
    await expect(page.getByText(String(rows[0][resource.id]), { exact: false }).first()).toBeVisible();
  }
});

test("unavailable dependency renders a bounded error state", async ({ page }) => {
  await page.route("**/api/models", (route) =>
    route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({ detail: "model registry unavailable" }),
    }),
  );
  await page.goto("/models");
  await expect(page.getByText("Data source unavailable")).toBeVisible();
});

test("mobile navigation remains keyboard and touch usable", async ({ page }, testInfo) => {
  await page.goto("/");
  if (testInfo.project.name !== "mobile") {
    await expect(page.getByRole("button", { name: "Menu" })).toBeHidden();
    return;
  }
  const menu = page.getByRole("button", { name: "Menu" });
  await menu.click();
  await expect(menu).toHaveAttribute("aria-expanded", "true");
  await page.getByRole("link", { name: "System" }).click();
  await expect(page.getByRole("heading", { name: "System health" })).toBeVisible();
});
