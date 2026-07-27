import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext } from "@playwright/test";

test.skip(!process.env.NUDGEIQ_CAPTURE_SCREENSHOTS, "capture workflow is opt-in");

const output = resolve("..", "docs", "images");

async function firstId(
  request: APIRequestContext,
  endpoint: string,
  field: string,
): Promise<string | null> {
  const response = await request.get(endpoint);
  if (!response.ok()) return null;
  const records = (await response.json()) as Record<string, unknown>[];
  return records.length ? String(records[0][field]) : null;
}

async function firstMatchingId(
  request: APIRequestContext,
  endpoint: string,
  field: string,
  predicate: (record: Record<string, unknown>) => boolean,
): Promise<string | null> {
  const response = await request.get(endpoint);
  if (!response.ok()) return null;
  const records = (await response.json()) as Record<string, unknown>[];
  const record = records.find(predicate);
  return record ? String(record[field]) : null;
}

test("capture optimized portfolio views", async ({ page, request }) => {
  await mkdir(output, { recursive: true });
  const views: Array<[string, string]> = [
    ["overview", "/"],
    ["recommendation-explorer", "/recommendations"],
    ["architecture", "/architecture"],
  ];
  const driftRun = await firstMatchingId(
    request,
    "/api/monitoring/runs",
    "monitoring_run_id",
    (record) => record.monitoring_type === "feature_drift",
  );
  views.push(["feature-drift", driftRun ? `/monitoring/${encodeURIComponent(driftRun)}` : "/monitoring"]);
  const dynamic: Array<[string, string, string, string]> = [
    ["experiment-comparison", "/api/experiments", "experiment_id", "/experiments"],
    ["alert-detail", "/api/alerts", "alert_id", "/alerts"],
    ["shadow-comparison", "/api/shadow-deployments", "shadow_deployment_id", "/shadow"],
    ["replay-detail", "/api/replay-runs", "replay_run_id", "/replays"],
  ];
  for (const [name, endpoint, field, route] of dynamic) {
    const identifier = await firstId(request, endpoint, field);
    views.push([name, identifier ? `${route}/${encodeURIComponent(identifier)}` : route]);
  }
  for (const [name, route] of views) {
    await page.goto(route);
    await expect(page.locator("h1")).toBeVisible();
    await expect(page.getByText("Loading verified data…")).toHaveCount(0);
    if (name === "recommendation-explorer") {
      await page.getByRole("button", { name: "Request recommendations" }).click();
      await expect(page.getByText("Decision provenance")).toBeVisible();
    }
    if (["feature-drift", "alert-detail", "shadow-comparison", "replay-detail"].includes(name)) {
      const technicalJson = page.getByText("Technical JSON");
      if (await technicalJson.isVisible()) await technicalJson.click();
    }
    await page.screenshot({
      path: resolve(output, `${name}.png`),
      fullPage: true,
      animations: "disabled",
    });
  }
});
