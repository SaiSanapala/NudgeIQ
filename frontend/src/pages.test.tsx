import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  AlertsPage,
  EntityDetailPage,
  ExperimentDetailPage,
  MonitoringPage,
  RecommendationsPage,
} from "./pages";

function json(value: unknown, status = 200): Promise<Response> {
  return Promise.resolve(
    new Response(JSON.stringify(value), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
}

afterEach(() => vi.restoreAllMocks());

describe("dashboard feature pages", () => {
  it("renders recommendation provenance, promotion evidence, and event controls", async () => {
    vi.spyOn(window, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.includes("/dashboard/users")) {
        return json({
          items: [
            {
              user_id: "1",
              label: "Warm runner",
              segment: "warm",
              total_interactions: 12,
              evidence_type: "synthetic_fixture",
            },
          ],
          page: 1,
          page_size: 50,
          total: 1,
        });
      }
      if (url.includes("/dashboard/items")) {
        return json({
          items: [
            {
              item_id: "2",
              label: "Wireless Headphones",
              category_id: "audio",
              price: 79.99,
              evidence_type: "presentation_alias",
            },
          ],
          page: 1,
          page_size: 100,
          total: 1,
        });
      }
      if (url.includes("/recommendations/1")) {
        return json({
          recommendation_request_id: "request-1",
          user_id: "1",
          experiment_id: "experiment-1",
          variant_id: "variant-1",
          assignment_id: "assignment-1",
          retrieval_configuration_id: "retrieval-1",
          ranking_model_version_id: "ranker-1",
          uplift_model_version_id: "uplift-1",
          targeting_policy_version_id: "policy-1",
          promotion: {
            enabled: true,
            offered: true,
            promotion_decision_id: "promotion-1",
            estimated_uplift: 0.02,
            expected_incremental_profit: 1.25,
          },
          recommendations: [
            {
              item_id: "2",
              rank: 1,
              score: 0.71,
              score_is_probability: false,
              provenance: {
                retrieval_sources: ["als", "item_cf"],
                source_ranks: { als: 1, item_cf: 3 },
                popularity_band: "mid_tail",
                fallback: false,
              },
            },
          ],
          generated_at: "2026-07-27T00:00:00Z",
          latency_ms: 12.5,
          cache_status: "miss",
          fallback_reason: null,
          fallback: { used: false, reason: null },
        });
      }
      return json({ event_id: "event-1", status: "accepted", attribution: { causal: false } }, 201);
    });
    render(
      <MemoryRouter>
        <RecommendationsPage />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Request recommendations" }));
    expect(await screen.findByText("Wireless Headphones")).toBeInTheDocument();
    expect(screen.getByText("Category: audio")).toBeInTheDocument();
    expect(screen.getByText("relative score")).toBeInTheDocument();
    expect(screen.getAllByText("als").length).toBeGreaterThan(0);
    expect(screen.getByText("Offer")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Purchase" }));
    expect(await screen.findByRole("status")).toHaveTextContent("purchase accepted");
    const eventCall = vi
      .mocked(window.fetch)
      .mock.calls.find(([input]) => String(input).includes("/events"));
    expect(JSON.parse(String(eventCall?.[1]?.body))).toMatchObject({ revenue: 79.99 });
  });

  it("renders monitoring drift evidence and an explicit empty state", async () => {
    vi.spyOn(window, "fetch").mockResolvedValue(
      await json([
        {
          monitoring_type: "feature_drift",
          status: "warning",
          window: "24h",
          summary: { psi: 0.22, evidence_type: "live_local" },
        },
      ]),
    );
    render(
      <MemoryRouter>
        <MonitoringPage />
      </MemoryRouter>,
    );
    expect(await screen.findByText("feature drift")).toBeInTheDocument();
    expect(screen.getByText(/distribution change/i)).toBeInTheDocument();
  });

  it("requires confirmation before acknowledging an alert", async () => {
    vi.spyOn(window, "fetch").mockResolvedValue(
      await json([
        {
          alert_id: "alert-1",
          type: "feature_drift",
          title: "Feature drift warning",
          status: "open",
          metric_name: "price_psi",
          observed_value: 0.22,
          threshold: 0.2,
        },
      ]),
    );
    render(
      <MemoryRouter>
        <AlertsPage />
      </MemoryRouter>,
    );
    await userEvent.click(await screen.findByRole("button", { name: "Acknowledge…" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("requires an actor and reason before requesting alert suppression", async () => {
    vi.spyOn(window, "fetch").mockResolvedValue(
      await json([
        {
          alert_id: "alert-1",
          type: "feature_drift",
          title: "Feature drift warning",
          status: "open",
        },
      ]),
    );
    render(
      <MemoryRouter>
        <AlertsPage />
      </MemoryRouter>,
    );
    await userEvent.click(await screen.findByRole("button", { name: "Suppress…" }));
    expect(screen.getByRole("textbox", { name: "Operator" })).toHaveValue("dashboard-operator");
    expect(screen.getByRole("textbox", { name: "Suppression reason" })).toBeRequired();
    expect(screen.getByRole("button", { name: "suppress alert" })).toBeDisabled();
  });

  it("renders unavailable detail dependencies as API errors", async () => {
    vi.spyOn(window, "fetch").mockResolvedValue(
      await json({ detail: "artifact unavailable" }, 409),
    );
    render(
      <MemoryRouter initialEntries={["/models/missing"]}>
        <EntityDetailPage
          title="Model detail"
          endpoint={(id) => `/models/${id}`}
          backTo="/models"
          evidence="artifact"
        />
      </MemoryRouter>,
    );
    await waitFor(() => expect(screen.getByText("Data source unavailable")).toBeInTheDocument());
  });

  it("does not declare an experiment winner without persisted analysis", async () => {
    vi.spyOn(window, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/variants")) {
        return json([
          {
            name: "control",
            allocation_basis_points: 5000,
            is_control: true,
            ranking_model_version_id: null,
            uplift_model_version_id: null,
            targeting_policy_version_id: null,
          },
        ]);
      }
      if (url.endsWith("/results")) return json([]);
      return json({
        experiment_id: "experiment-1",
        name: "Fixture experiment",
        status: "active",
        primary_metric: "conversion_rate",
        source: "synthetic_fixture",
      });
    });
    render(
      <MemoryRouter initialEntries={["/experiments/experiment-1"]}>
        <ExperimentDetailPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByText("Insufficient data—no winner declared"),
    ).toBeInTheDocument();
    expect(screen.getByText("conversion_rate")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Experiment variants and allocations" }))
      .toBeInTheDocument();
  });
});
