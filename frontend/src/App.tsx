import { useState } from "react";
import { Route, Routes } from "react-router-dom";
import { Sidebar } from "./components";
import {
  AboutPage,
  AlertsPage,
  ArchitecturePage,
  ExperimentsPage,
  EntityDetailPage,
  MonitoringPage,
  OverviewPage,
  PromotionsPage,
  RecommendationsPage,
  ResourcePage,
  SystemPage,
} from "./pages";

export function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  return (
    <div className="app-shell">
      <button
        className="menu-button"
        aria-expanded={menuOpen}
        aria-controls="mobile-sidebar"
        onClick={() => setMenuOpen((value) => !value)}
      >
        Menu
      </button>
      <div id="mobile-sidebar" className={menuOpen ? "sidebar-wrap open" : "sidebar-wrap"}>
        <Sidebar close={() => setMenuOpen(false)} />
      </div>
      <main id="main-content">
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/recommendations" element={<RecommendationsPage />} />
          <Route path="/experiments" element={<ExperimentsPage />} />
          <Route
            path="/experiments/:entityId"
            element={
              <EntityDetailPage
                title="Experiment detail"
                endpoint={(id) => `/experiments/${id}`}
                backTo="/experiments"
                evidence="persisted experiment"
              />
            }
          />
          <Route path="/promotions" element={<PromotionsPage />} />
          <Route
            path="/models"
            element={
              <ResourcePage
                eyebrow="Checksummed and versioned"
                title="Model registry"
                description="Artifact lifecycle and validation evidence from PostgreSQL, the application authority."
                endpoint="/models"
                columns={[
                  "model_version_id",
                  "model_name",
                  "algorithm",
                  "status",
                  "dataset_version_id",
                  "artifact_checksum",
                ]}
                evidence="validation result"
              />
            }
          />
          <Route
            path="/models/:entityId"
            element={
              <EntityDetailPage
                title="Model detail"
                endpoint={(id) => `/models/${id}`}
                backTo="/models"
                evidence="checksummed artifact metadata"
              />
            }
          />
          <Route path="/monitoring" element={<MonitoringPage />} />
          <Route
            path="/monitoring/:entityId"
            element={
              <EntityDetailPage
                title="Monitoring run"
                endpoint={(id) => `/monitoring/runs/${id}`}
                backTo="/monitoring"
                evidence="monitoring result"
              />
            }
          />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route
            path="/alerts/:entityId"
            element={
              <EntityDetailPage
                title="Alert detail"
                endpoint={(id) => `/alerts/${id}`}
                backTo="/alerts"
                evidence="alert lifecycle"
              />
            }
          />
          <Route
            path="/shadow"
            element={
              <ResourcePage
                eyebrow="Invisible comparison"
                title="Shadow deployments"
                description="Shadow output is never shown or attributed and cannot measure online lift."
                endpoint="/shadow-deployments"
                columns={[
                  "shadow_deployment_id",
                  "model_family",
                  "active_model_version_id",
                  "shadow_model_version_id",
                  "status",
                  "traffic_percentage",
                ]}
                evidence="live local"
              />
            }
          />
          <Route
            path="/shadow/:entityId"
            element={
              <EntityDetailPage
                title="Shadow deployment"
                endpoint={(id) => `/shadow-deployments/${id}`}
                backTo="/shadow"
                evidence="live local shadow"
              />
            }
          />
          <Route
            path="/replays"
            element={
              <ResourcePage
                eyebrow="Deterministic historical execution"
                title="Replay"
                description="Operational counterfactual inspection with observational—not causal—semantics."
                endpoint="/replay-runs"
                columns={[
                  "replay_run_id",
                  "dataset_version_id",
                  "experiment_id",
                  "status",
                  "processed_event_count",
                  "failed_event_count",
                  "request_count",
                ]}
                evidence="replay-derived"
              />
            }
          />
          <Route
            path="/replays/:entityId"
            element={
              <EntityDetailPage
                title="Replay detail"
                endpoint={(id) => `/replay-runs/${id}`}
                backTo="/replays"
                evidence="observational replay"
              />
            }
          />
          <Route
            path="/pipelines"
            element={
              <ResourcePage
                eyebrow="Prefect-backed lifecycle"
                title="Pipelines"
                description="Dataset resolution through validation, artifact verification, gates, and manual promotion."
                endpoint="/pipelines/runs"
                columns={[
                  "pipeline_run_id",
                  "pipeline_name",
                  "trigger_type",
                  "status",
                  "prefect_flow_run_id",
                  "error_message",
                ]}
                evidence="monitoring result"
              />
            }
          />
          <Route
            path="/pipelines/:entityId"
            element={
              <EntityDetailPage
                title="Pipeline run"
                endpoint={(id) => `/pipelines/runs/${id}`}
                backTo="/pipelines"
                evidence="Prefect lifecycle"
              />
            }
          />
          <Route path="/system" element={<SystemPage />} />
          <Route path="/architecture" element={<ArchitecturePage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<OverviewPage />} />
        </Routes>
        <footer>
          <span>NudgeIQ v1.0.0-rc1</span>
          <span>Synthetic/replay/local evidence · not production certified</span>
        </footer>
      </main>
    </div>
  );
}
