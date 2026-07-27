import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { App } from "./App";

afterEach(() => vi.restoreAllMocks());

it("renders the overview route with explicit evidence labels", async () => {
  vi.spyOn(window, "fetch").mockResolvedValue(
    new Response(
      JSON.stringify({
        project: "NudgeIQ",
        purpose: "Two-stage recommendation decisions.",
        environment: "demo",
        demo_mode: true,
        evidence_type: "local_demo",
        certification: "not_production_certified",
        generated_at: "2026-07-27T00:00:00Z",
        services: { api: { status: "healthy" }, postgres: { status: "healthy" } },
        active_retrieval_configuration: null,
        latest_model: null,
        latest_model_family: null,
        latest_targeting_policy: null,
        active_experiment_count: 1,
        open_alert_count: 0,
        recent_monitoring: null,
        recent_replay: null,
        recent_pipeline: null,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    ),
  );
  render(
    <MemoryRouter initialEntries={["/"]}>
      <App />
    </MemoryRouter>,
  );
  await waitFor(() =>
    expect(screen.getByRole("heading", { name: /candidate retrieval/i })).toBeInTheDocument(),
  );
  expect(screen.getAllByText(/not production certified/i).length).toBeGreaterThan(0);
});

it("renders unavailable service errors instead of a blank route", async () => {
  vi.spyOn(window, "fetch").mockResolvedValue(
    new Response(JSON.stringify({ detail: "PostgreSQL is unavailable" }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    }),
  );
  render(
    <MemoryRouter initialEntries={["/models"]}>
      <App />
    </MemoryRouter>,
  );
  await waitFor(() =>
    expect(screen.getByText("Data source unavailable")).toBeInTheDocument(),
  );
});

it("renders a useful fallback for an unknown route", () => {
  render(
    <MemoryRouter initialEntries={["/not-a-dashboard-route"]}>
      <App />
    </MemoryRouter>,
  );
  expect(screen.getByRole("heading", { name: "Page not found" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Return to overview" })).toHaveAttribute("href", "/");
});
