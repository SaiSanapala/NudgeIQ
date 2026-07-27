import { FormEvent, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "./api";
import {
  ConfirmationDialog,
  DataTable,
  EmptyState,
  ErrorState,
  EvidenceBadge,
  JsonViewer,
  LoadingState,
  MetricCard,
  MiniBars,
  PageHeader,
  StatusBadge,
} from "./components";
import { useApi } from "./hooks";
import type {
  DemoItem,
  DemoUser,
  Overview,
  Page,
  RecommendationResponse,
} from "./types";

export function OverviewPage() {
  const state = useApi<Overview>("/dashboard/overview");
  if (state.loading) return <LoadingState />;
  if (state.error) return <ErrorState error={state.error} retry={state.reload} />;
  if (!state.data) return <EmptyState />;
  const data = state.data;
  return (
    <>
      <PageHeader
        eyebrow="Portfolio system · local evidence"
        title="From candidate retrieval to measurable decisions"
        description={data.purpose}
        actions={<EvidenceBadge label={data.evidence_type} />}
      />
      <section className="hero-panel">
        <div>
          <p className="eyebrow">NudgeIQ control plane</p>
          <h2>One observable path through recommendations, promotions, and experiments.</h2>
          <p>
            Explore what the system served, why it served it, how outcomes are attributed, and
            whether the operating evidence is trustworthy.
          </p>
          <div className="hero-panel__actions">
            <Link className="button" to="/recommendations">
              Run recommendation demo
            </Link>
            <Link className="button button--secondary" to="/architecture">
              Trace the architecture
            </Link>
          </div>
        </div>
        <div className="health-stack" aria-label="Dependency health">
          {Object.entries(data.services).map(([name, check]) => (
            <div key={name}>
              <span>{name}</span>
              <StatusBadge status={check.status} />
            </div>
          ))}
        </div>
      </section>
      <section className="metric-grid" aria-label="Current system evidence">
        <MetricCard
          label="Active experiments"
          value={data.active_experiment_count}
          hint="Persisted PostgreSQL state"
        />
        <MetricCard
          label="Open alerts"
          value={data.open_alert_count}
          hint="Includes acknowledged and suppressed"
        />
        <MetricCard
          label="Latest model"
          value={short(data.latest_model)}
          hint={data.latest_model_family ?? "Unavailable"}
        />
        <MetricCard
          label="Retrieval configuration"
          value={short(data.active_retrieval_configuration)}
          hint="Latest completed, not implied production champion"
        />
      </section>
      <section className="split-grid">
        <article className="panel">
          <div className="panel__heading">
            <div>
              <p className="eyebrow">Recent control-plane activity</p>
              <h2>Operational evidence</h2>
            </div>
            <StatusBadge status={String(data.recent_monitoring?.status ?? "unavailable")} />
          </div>
          <dl className="definition-list">
            <div>
              <dt>Monitoring</dt>
              <dd>{short(data.recent_monitoring?.id)}</dd>
            </div>
            <div>
              <dt>Replay</dt>
              <dd>{short(data.recent_replay?.id)}</dd>
            </div>
            <div>
              <dt>Pipeline</dt>
              <dd>{short(data.recent_pipeline?.id)}</dd>
            </div>
            <div>
              <dt>Targeting policy</dt>
              <dd>{short(data.latest_targeting_policy)}</dd>
            </div>
          </dl>
        </article>
        <article className="panel evidence-note">
          <p className="eyebrow">Claim boundary</p>
          <h2>Measured locally, not production certified</h2>
          <p>
            Synthetic uplift data demonstrates causal estimators but does not establish real-world
            causal impact. Replay is observational. Ranking scores are relative scores—not purchase
            probabilities.
          </p>
          <div>
            <EvidenceBadge label="synthetic fixture" />
            <EvidenceBadge label="replay-derived" />
            <EvidenceBadge label="live local" />
          </div>
        </article>
      </section>
    </>
  );
}

export function RecommendationsPage() {
  const users = useApi<Page<DemoUser>>("/dashboard/users?page_size=50");
  const items = useApi<Page<DemoItem>>("/dashboard/items?page_size=100");
  const [userId, setUserId] = useState("1");
  const [limit, setLimit] = useState(5);
  const [category, setCategory] = useState("");
  const [channel, setChannel] = useState("web");
  const [device, setDevice] = useState("laptop");
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);
  const [eventMessage, setEventMessage] = useState("");
  const itemLabels = useMemo(
    () =>
      Object.fromEntries(
        (items.data?.items ?? []).map((item) => [
          item.item_id,
          { label: item.label, category: item.category_id, price: item.price },
        ]),
      ),
    [items.data],
  );

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setEventMessage("");
    try {
      const query = new URLSearchParams({
        limit: String(limit),
        session_id: `demo:${channel}:${device}:${category || "all"}`,
      });
      const response = await api.get<RecommendationResponse>(
        `/recommendations/${encodeURIComponent(userId)}?${query}`,
      );
      setResult(response);
    } catch (reason) {
      setError(reason instanceof Error ? reason : new Error(String(reason)));
    } finally {
      setBusy(false);
    }
  }

  async function submitEvent(itemId: string, eventType: string) {
    if (!result) return;
    setEventMessage("");
    try {
      const response = await api.post<Record<string, unknown>>("/events", {
        event_id: `demo-${eventType}-${result.recommendation_request_id}-${itemId}`,
        user_id: result.user_id,
        item_id: itemId,
        event_type: eventType,
        timestamp: new Date().toISOString(),
        recommendation_request_id: result.recommendation_request_id,
        promotion_decision_id:
          typeof result.promotion.promotion_decision_id === "string"
            ? result.promotion.promotion_decision_id
            : null,
        experiment_id: result.experiment_id,
        variant_id: result.variant_id,
        quantity: eventType === "purchase" ? 1 : null,
        revenue: eventType === "purchase" ? (itemLabels[itemId]?.price ?? null) : null,
        metadata: { source: "dashboard_demo", causal: false },
      });
      const attribution = response.attribution ? " Attribution recorded." : "";
      setEventMessage(`${eventType.replaceAll("_", " ")} accepted.${attribution}`);
    } catch (reason) {
      setEventMessage(reason instanceof Error ? reason.message : String(reason));
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Live local serving"
        title="Recommendation explorer"
        description="Inspect the complete retrieval, ranking, experiment, and promotion provenance."
        actions={<EvidenceBadge label="ranker scores are not probabilities" />}
      />
      <section className="panel request-form">
        <form onSubmit={submit}>
          <label>
            Seeded user
            <select value={userId} onChange={(event) => setUserId(event.target.value)}>
              {(users.data?.items ?? []).map((user) => (
                <option value={user.user_id} key={user.user_id}>
                  {user.label} · {user.user_id}
                </option>
              ))}
            </select>
          </label>
          <label>
            User ID
            <input value={userId} onChange={(event) => setUserId(event.target.value)} required />
          </label>
          <label>
            Limit
            <input
              type="number"
              min={1}
              max={20}
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
            />
          </label>
          <label>
            Category context (optional)
            <input value={category} onChange={(event) => setCategory(event.target.value)} />
          </label>
          <label>
            Channel
            <select value={channel} onChange={(event) => setChannel(event.target.value)}>
              <option>web</option>
              <option>email</option>
              <option>mobile</option>
            </select>
          </label>
          <label>
            Device
            <select value={device} onChange={(event) => setDevice(event.target.value)}>
              <option>laptop</option>
              <option>mobile</option>
              <option>tablet</option>
            </select>
          </label>
          <button className="button" disabled={busy}>
            {busy ? "Requesting…" : "Request recommendations"}
          </button>
        </form>
      </section>
      {error && <ErrorState error={error} />}
      {eventMessage && (
        <div className="toast" role="status">
          {eventMessage}
        </div>
      )}
      {result && (
        <>
          <section className="provenance-strip">
            <div>
              <span>Request</span>
              <code>{short(result.recommendation_request_id)}</code>
            </div>
            <div>
              <span>Experiment</span>
              <code>{short(result.experiment_id)}</code>
            </div>
            <div>
              <span>Variant</span>
              <code>{short(result.variant_id)}</code>
            </div>
            <div>
              <span>Latency</span>
              <strong>{result.latency_ms.toFixed(1)} ms</strong>
            </div>
            <div>
              <span>Cache</span>
              <strong>{result.cache_status}</strong>
            </div>
          </section>
          <section className="recommendation-grid" aria-label="Recommended items">
            {result.recommendations.map((recommendation) => (
              <article className="recommendation-card" key={recommendation.item_id}>
                <div className="recommendation-card__rank">{recommendation.rank}</div>
                <div>
                  <p className="eyebrow">
                    {(recommendation.provenance.popularity_band ?? "band unavailable").replaceAll(
                      "_",
                      " ",
                    )}
                  </p>
                  <h2>
                    {itemLabels[recommendation.item_id]?.label ?? `Item ${recommendation.item_id}`}
                  </h2>
                  <code>{recommendation.item_id}</code>
                  <p>
                    Category: {itemLabels[recommendation.item_id]?.category ?? "Unavailable"}
                  </p>
                </div>
                <div className="score">
                  <span>Ranking score</span>
                  <strong>{recommendation.score.toFixed(4)}</strong>
                  <small>relative score</small>
                </div>
                <div className="source-pills">
                  {(recommendation.provenance.retrieval_sources ?? ["unavailable"]).map((source) => (
                    <span key={source}>{source}</span>
                  ))}
                </div>
                <dl className="compact-dl">
                  <div>
                    <dt>Best source rank</dt>
                    <dd>
                      {Math.min(
                        ...Object.values(recommendation.provenance.source_ranks ?? { none: 0 }),
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt>Fallback</dt>
                    <dd>{recommendation.provenance.fallback ? "Yes" : "No"}</dd>
                  </div>
                </dl>
                <div className="card-actions" aria-label={`Events for ${recommendation.item_id}`}>
                  <button
                    className="button button--quiet"
                    onClick={() => submitEvent(recommendation.item_id, "click")}
                  >
                    Click
                  </button>
                  <button
                    className="button button--quiet"
                    onClick={() => submitEvent(recommendation.item_id, "add_to_cart")}
                  >
                    Add to cart
                  </button>
                  <button
                    className="button button--quiet"
                    onClick={() => submitEvent(recommendation.item_id, "purchase")}
                  >
                    Purchase
                  </button>
                  {Boolean(result.promotion.offered) && (
                    <>
                      <button
                        className="button button--quiet"
                        onClick={() => submitEvent(recommendation.item_id, "promotion_click")}
                      >
                        Promotion click
                      </button>
                      <button
                        className="button button--quiet"
                        onClick={() => submitEvent(recommendation.item_id, "promotion_redemption")}
                      >
                        Redeem promotion
                      </button>
                    </>
                  )}
                </div>
              </article>
            ))}
          </section>
          <section className="split-grid">
            <PromotionPanel
              promotion={result.promotion}
              onPromotionImpression={() =>
                submitEvent(result.recommendations[0]?.item_id ?? "", "promotion_impression")
              }
            />
            <article className="panel">
              <p className="eyebrow">Decision provenance</p>
              <h2>Bound to persisted versions</h2>
              <dl className="definition-list">
                <div>
                  <dt>Retrieval</dt>
                  <dd>{short(result.retrieval_configuration_id)}</dd>
                </div>
                <div>
                  <dt>Ranker</dt>
                  <dd>{short(result.ranking_model_version_id)}</dd>
                </div>
                <div>
                  <dt>Uplift</dt>
                  <dd>{short(result.uplift_model_version_id)}</dd>
                </div>
                <div>
                  <dt>Policy</dt>
                  <dd>{short(result.targeting_policy_version_id)}</dd>
                </div>
              </dl>
              <JsonViewer value={result} />
            </article>
          </section>
        </>
      )}
    </>
  );
}

function PromotionPanel({
  promotion,
  onPromotionImpression,
}: {
  promotion: Record<string, unknown>;
  onPromotionImpression?: () => void;
}) {
  const enabled = Boolean(promotion.enabled);
  return (
    <article className="panel">
      <div className="panel__heading">
        <div>
          <p className="eyebrow">Profit-aware policy</p>
          <h2>Promotion decision</h2>
        </div>
        <StatusBadge status={enabled ? "active" : "unavailable"}>
          {enabled ? (promotion.offered ? "Offer" : "No offer") : "Not enabled"}
        </StatusBadge>
      </div>
      <dl className="definition-list">
        <div>
          <dt>Estimated uplift</dt>
          <dd>{numberOrUnavailable(promotion.estimated_uplift)}</dd>
        </div>
        <div>
          <dt>Expected incremental revenue</dt>
          <dd>{moneyOrUnavailable(promotion.expected_incremental_revenue)}</dd>
        </div>
        <div>
          <dt>Expected promotion cost</dt>
          <dd>{moneyOrUnavailable(promotion.expected_cost)}</dd>
        </div>
        <div>
          <dt>Expected incremental profit</dt>
          <dd>{moneyOrUnavailable(promotion.expected_incremental_profit)}</dd>
        </div>
      </dl>
      <p className="callout">
        Estimated uplift is a model output and does not prove causal impact.
      </p>
      {enabled && Boolean(promotion.offered) && onPromotionImpression && (
        <button className="button button--secondary" onClick={onPromotionImpression}>
          Record promotion impression
        </button>
      )}
    </article>
  );
}

export function ResourcePage({
  eyebrow,
  title,
  description,
  endpoint,
  columns,
  evidence,
  detailBasePath,
}: {
  eyebrow: string;
  title: string;
  description: string;
  endpoint: string;
  columns: string[];
  evidence: string;
  detailBasePath?: string;
}) {
  const state = useApi<Record<string, unknown>[]>(endpoint);
  return (
    <>
      <PageHeader
        eyebrow={eyebrow}
        title={title}
        description={description}
        actions={<EvidenceBadge label={evidence} />}
      />
      {state.loading && <LoadingState />}
      {state.error && <ErrorState error={state.error} retry={state.reload} />}
      {state.data && (
        <section className="panel">
          <div className="panel__heading">
            <div>
              <p className="eyebrow">Bounded read model</p>
              <h2>{state.data.length.toLocaleString()} persisted records</h2>
            </div>
            <StatusBadge status={state.data.length ? "healthy" : "insufficient_data"} />
          </div>
          <DataTable
            rows={state.data.slice(0, 50)}
            columns={columns}
            caption={`${title} records`}
            rowHref={
              detailBasePath
                ? (row) =>
                    `${detailBasePath}/${encodeURIComponent(String(row[columns[0]] ?? ""))}`
                : undefined
            }
          />
          {state.data.length > 50 && (
            <p className="callout">Showing the 50 most recent records in this local demo.</p>
          )}
        </section>
      )}
    </>
  );
}

export function EntityDetailPage({
  title,
  endpoint,
  backTo,
  evidence,
}: {
  title: string;
  endpoint: (id: string) => string;
  backTo: string;
  evidence: string;
}) {
  const { entityId = "" } = useParams();
  const state = useApi<Record<string, unknown>>(endpoint(entityId));
  return (
    <>
      <PageHeader
        eyebrow="Persisted detail"
        title={title}
        description="Versioned metadata and evidence from the authoritative backend record."
        actions={<EvidenceBadge label={evidence} />}
      />
      <p>
        <Link to={backTo}>← Back to list</Link>
      </p>
      {state.loading && <LoadingState />}
      {state.error && <ErrorState error={state.error} retry={state.reload} />}
      {state.data && (
        <article className="panel">
          <div className="panel__heading">
            <div>
              <p className="eyebrow">Record identifier</p>
              <h2>{entityId}</h2>
            </div>
            <StatusBadge status={String(state.data.status ?? "available")} />
          </div>
          <JsonViewer value={state.data} />
        </article>
      )}
      {!state.loading && !state.error && !state.data && (
        <EmptyState title="Detail is unavailable" detail="The backend returned no record." />
      )}
    </>
  );
}

export function ExperimentsPage() {
  const state = useApi<Record<string, unknown>[]>("/experiments");
  return (
    <>
      <PageHeader
        eyebrow="Deterministic and sticky"
        title="Experiments"
        description="Assignments, allocation, guardrails, and analysis validity remain explicit."
        actions={<EvidenceBadge label="replay is observational" />}
      />
      {state.loading && <LoadingState />}
      {state.error && <ErrorState error={state.error} retry={state.reload} />}
      {state.data && !state.data.length && <EmptyState />}
      <section className="card-grid">
        {(state.data ?? []).map((experiment) => (
          <article className="panel" key={String(experiment.experiment_id)}>
            <div className="panel__heading">
              <div>
                <p className="eyebrow">{String(experiment.primary_metric)}</p>
                <h2>{String(experiment.name)}</h2>
              </div>
              <StatusBadge status={String(experiment.status)} />
            </div>
            <p>{String(experiment.hypothesis || "No hypothesis recorded.")}</p>
            <dl className="compact-dl">
              <div>
                <dt>Unit</dt>
                <dd>{String(experiment.unit_of_randomization)}</dd>
              </div>
              <div>
                <dt>Source</dt>
                <dd>{String(experiment.source)}</dd>
              </div>
            </dl>
            <Link className="button button--secondary" to={`/experiments/${experiment.experiment_id}`}>
              Inspect experiment
            </Link>
            <JsonViewer value={experiment} />
          </article>
        ))}
      </section>
    </>
  );
}

export function ExperimentDetailPage() {
  const { entityId = "" } = useParams();
  const identifier = encodeURIComponent(entityId);
  const experiment = useApi<Record<string, unknown>>(`/experiments/${identifier}`);
  const variants = useApi<Record<string, unknown>[]>(
    `/experiments/${identifier}/variants`,
  );
  const results = useApi<Record<string, unknown>[]>(
    `/experiments/${identifier}/results`,
  );
  const latest = results.data?.[0];
  const assignmentCounts = latest?.assignment_counts as Record<string, number> | undefined;
  const assignedUsers = assignmentCounts
    ? Object.values(assignmentCounts).reduce((total, value) => total + value, 0)
    : null;
  const error = experiment.error || variants.error || results.error;
  const loading = experiment.loading || variants.loading || results.loading;
  return (
    <>
      <PageHeader
        eyebrow="Persisted experiment evidence"
        title={String(experiment.data?.name ?? "Experiment detail")}
        description="Allocation and analysis evidence remain separate from replay and synthetic claims."
        actions={
          <StatusBadge status={String(experiment.data?.status ?? "unavailable")} />
        }
      />
      <p>
        <Link to="/experiments">← Back to list</Link>
      </p>
      <p className="muted">
        Experiment ID: <code>{entityId}</code>
      </p>
      {loading && <LoadingState />}
      {error && (
        <ErrorState
          error={error}
          retry={() => {
            experiment.reload();
            variants.reload();
            results.reload();
          }}
        />
      )}
      {!loading && !error && experiment.data && (
        <>
          <section className="metric-grid" aria-label="Experiment evidence">
            <MetricCard
              label="Primary metric"
              value={String(experiment.data.primary_metric ?? "Unavailable")}
            />
            <MetricCard
              label="Assigned users"
              value={assignedUsers}
              hint={latest ? "Persisted analysis unit" : "Insufficient analysis data"}
            />
            <MetricCard
              label="SRM status"
              value={String(
                (latest?.sample_ratio_mismatch as Record<string, unknown> | undefined)
                  ?.status ?? "Unavailable",
              )}
            />
            <MetricCard
              label="Conclusion"
              value={String(latest?.conclusion ?? "Insufficient data")}
              hint="No winner is declared without a valid persisted analysis"
            />
          </section>
          <section className="panel">
            <div className="panel__heading">
              <div>
                <p className="eyebrow">Sticky allocation</p>
                <h2>Variants and bound decision versions</h2>
              </div>
              <EvidenceBadge label={String(experiment.data.source ?? "unavailable")} />
            </div>
            <DataTable
              rows={variants.data ?? []}
              columns={[
                "name",
                "allocation_basis_points",
                "is_control",
                "ranking_model_version_id",
                "uplift_model_version_id",
                "targeting_policy_version_id",
              ]}
              caption="Experiment variants and allocations"
            />
          </section>
          {latest ? (
            <section className="split-grid">
              <article className="panel">
                <p className="eyebrow">Statistical evidence</p>
                <h2>Comparison and confidence intervals</h2>
                <JsonViewer
                  value={{
                    comparisons_to_control: latest.comparisons_to_control,
                    assignment_counts: latest.assignment_counts,
                    variant_metrics: latest.variant_metrics,
                    sample_ratio_mismatch: latest.sample_ratio_mismatch,
                  }}
                />
              </article>
              <article className="panel">
                <p className="eyebrow">Guardrails and interpretation</p>
                <h2>{String(latest.conclusion ?? "Insufficient data")}</h2>
                <JsonViewer
                  value={{
                    guardrails: latest.guardrails,
                    operational_metrics: latest.operational_metrics,
                    limitations: latest.limitations,
                    replay_only: latest.replay_only,
                  }}
                />
              </article>
            </section>
          ) : (
            <EmptyState
              title="Insufficient data—no winner declared"
              detail="No persisted experiment analysis is available. Allocation metadata remains visible, but confidence intervals, SRM, guardrails, and a conclusion are unavailable."
            />
          )}
        </>
      )}
    </>
  );
}

export function PromotionsPage() {
  const policies = useApi<Record<string, unknown>[]>("/targeting-policies");
  const models = useApi<Record<string, unknown>[]>("/uplift-models");
  return (
    <>
      <PageHeader
        eyebrow="Synthetic causal demonstration"
        title="Uplift & promotion policy"
        description="Separate likely buyers from users whose outcome may change because of an offer."
        actions={<EvidenceBadge label="no real causal-impact claim" />}
      />
      <section className="metric-grid">
        <MetricCard label="Uplift models" value={models.data?.length ?? "Unavailable"} />
        <MetricCard label="Targeting policies" value={policies.data?.length ?? "Unavailable"} />
      </section>
      <p className="callout">
        Treatment and policy assumptions are read from each versioned artifact; this page does not
        infer a discount or objective from registry counts.
      </p>
      {(policies.error || models.error) && (
        <ErrorState error={(policies.error || models.error) as Error} />
      )}
      <section className="split-grid">
        <article className="panel">
          <p className="eyebrow">Model registry</p>
          <h2>Uplift estimators</h2>
          <DataTable
            rows={(models.data ?? []).slice(0, 20)}
            columns={["model_version_id", "algorithm", "status", "dataset_version_id"]}
            caption="Uplift model versions"
          />
        </article>
        <article className="panel">
          <p className="eyebrow">Policy registry</p>
          <h2>Profit-aware policies</h2>
          <DataTable
            rows={(policies.data ?? []).slice(0, 20)}
            columns={["targeting_policy_version_id", "model_version_id", "status"]}
            caption="Targeting policies"
          />
        </article>
      </section>
    </>
  );
}

export function MonitoringPage() {
  const state = useApi<Record<string, unknown>[]>("/monitoring/runs");
  const counts = useMemo(() => {
    const grouped = new Map<string, number>();
    (state.data ?? []).forEach((run) => {
      const type = String(run.monitoring_type);
      grouped.set(type, (grouped.get(type) ?? 0) + 1);
    });
    return [...grouped].map(([label, value]) => ({ label: label.replaceAll("_", " "), value }));
  }, [state.data]);
  return (
    <>
      <PageHeader
        eyebrow="First-class operational evidence"
        title="Monitoring"
        description="System, quality, drift, recommendation, retrieval, policy, experiment, and replay checks."
        actions={<EvidenceBadge label="drift does not prove failure" />}
      />
      {state.loading && <LoadingState />}
      {state.error && <ErrorState error={state.error} retry={state.reload} />}
      {state.data && (
        <section className="split-grid">
          <article className="panel">
            <p className="eyebrow">Run coverage</p>
            <h2>Monitoring evidence by type</h2>
            {counts.length ? (
              <MiniBars values={counts} label="Persisted monitoring runs grouped by type" />
            ) : (
              <EmptyState />
            )}
          </article>
          <article className="panel">
            <p className="eyebrow">Latest reports</p>
            <h2>Status and sample evidence</h2>
            <DataTable
              rows={state.data.slice(0, 25)}
              columns={["monitoring_type", "status", "window", "summary"]}
              caption="Latest monitoring runs"
              rowHref={(row) =>
                `/monitoring/${encodeURIComponent(String(row.monitoring_run_id ?? ""))}`
              }
            />
          </article>
        </section>
      )}
      <p className="callout">
        Drift indicates distribution change; it does not by itself prove model failure.
      </p>
    </>
  );
}

export function AlertsPage() {
  const state = useApi<Record<string, unknown>[]>("/alerts");
  const [selected, setSelected] = useState<{
    alert: Record<string, unknown>;
    action: "acknowledge" | "resolve" | "suppress" | "unsuppress";
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [actor, setActor] = useState("dashboard-operator");
  const [reason, setReason] = useState("");

  async function applyAction() {
    if (!selected) return;
    setBusy(true);
    try {
      const body =
        selected.action === "suppress"
          ? { suppressed_by: actor.trim(), reason: reason.trim(), expires_in_seconds: null }
          : {};
      await api.post(`/alerts/${selected.alert.alert_id}/${selected.action}`, body);
      const pastTense = {
        acknowledge: "acknowledged",
        resolve: "resolved",
        suppress: "suppressed",
        unsuppress: "unsuppressed",
      }[selected.action];
      setMessage(`Alert ${pastTense}. The underlying condition remains monitored.`);
      setSelected(null);
      setReason("");
      state.reload();
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Auditable lifecycle"
        title="Alerts"
        description="Deduplicated conditions with evidence, recovery, acknowledgment, and suppression."
        actions={<StatusBadge status={state.data?.length ? "warning" : "healthy"} />}
      />
      {message && (
        <div className="toast" role="status">
          {message}
        </div>
      )}
      {state.loading && <LoadingState />}
      {state.error && <ErrorState error={state.error} retry={state.reload} />}
      <section className="card-grid">
        {(state.data ?? []).map((alert) => (
          <article className="panel alert-card" key={String(alert.alert_id)}>
            <div className="panel__heading">
              <div>
                <p className="eyebrow">{String(alert.type)}</p>
                <h2>{String(alert.title)}</h2>
              </div>
              <StatusBadge status={String(alert.status)} />
            </div>
            <p>
              {String(alert.metric_name)}: {String(alert.observed_value ?? "unavailable")} · threshold{" "}
              {String(alert.threshold ?? "unavailable")}
            </p>
            <div className="card-actions">
              <Link className="button button--quiet" to={`/alerts/${alert.alert_id}`}>
                Inspect alert
              </Link>
              {String(alert.status) === "open" && (
                <button
                  className="button button--secondary"
                  onClick={() => setSelected({ alert, action: "acknowledge" })}
                >
                  Acknowledge…
                </button>
              )}
              {["open", "acknowledged"].includes(String(alert.status)) && (
                <>
                  <button
                    className="button button--secondary"
                    onClick={() => setSelected({ alert, action: "suppress" })}
                  >
                    Suppress…
                  </button>
                  <button
                    className="button button--secondary"
                    onClick={() => setSelected({ alert, action: "resolve" })}
                  >
                    Resolve…
                  </button>
                </>
              )}
              {String(alert.status) === "suppressed" && (
                <button
                  className="button button--secondary"
                  onClick={() => setSelected({ alert, action: "unsuppress" })}
                >
                  Unsuppress…
                </button>
              )}
            </div>
            <JsonViewer value={alert} />
          </article>
        ))}
      </section>
      {state.data && !state.data.length && <EmptyState title="No active alert records" />}
      <ConfirmationDialog
        open={Boolean(selected)}
        title={`${selected?.action ?? "Update"} this alert?`}
        detail="This administrative transition is validated and audited by the backend. It does not change the monitored condition."
        confirmLabel={`${selected?.action ?? "Update"} alert`}
        busy={busy}
        confirmDisabled={
          selected?.action === "suppress" && (!actor.trim() || !reason.trim())
        }
        onCancel={() => setSelected(null)}
        onConfirm={applyAction}
      >
        {selected?.action === "suppress" && (
          <div className="request-form">
            <label>
              Operator
              <input value={actor} onChange={(event) => setActor(event.target.value)} required />
            </label>
            <label>
              Suppression reason
              <input value={reason} onChange={(event) => setReason(event.target.value)} required />
            </label>
          </div>
        )}
      </ConfirmationDialog>
    </>
  );
}

export function NotFoundPage() {
  return (
    <>
      <PageHeader
        eyebrow="Unknown route"
        title="Page not found"
        description="This dashboard route does not exist."
        actions={<StatusBadge status="unavailable" />}
      />
      <p>
        <Link className="button button--secondary" to="/">
          Return to overview
        </Link>
      </p>
    </>
  );
}

export function SystemPage() {
  const ready = useApi<Record<string, unknown>>("/ready");
  const version = useApi<Record<string, unknown>>("/version");
  const readiness = useApi<Record<string, unknown>>("/production-readiness");
  return (
    <>
      <PageHeader
        eyebrow="Local operations"
        title="System health"
        description="Required dependencies, runtime identity, and documented readiness evidence."
        actions={
          <StatusBadge status={String(ready.data?.status ?? (ready.error ? "degraded" : "pending"))} />
        }
      />
      <section className="split-grid">
        <article className="panel">
          <p className="eyebrow">Readiness</p>
          <h2>Required dependencies</h2>
          {ready.loading && <LoadingState />}
          {ready.error && <ErrorState error={ready.error} retry={ready.reload} />}
          {ready.data && <JsonViewer value={ready.data} />}
        </article>
        <article className="panel">
          <p className="eyebrow">Release identity</p>
          <h2>{String(version.data?.name ?? "NudgeIQ")}</h2>
          <dl className="definition-list">
            <div>
              <dt>Version</dt>
              <dd>{String(version.data?.version ?? "Unavailable")}</dd>
            </div>
            <div>
              <dt>Environment</dt>
              <dd>{String(version.data?.environment ?? "Unavailable")}</dd>
            </div>
            <div>
              <dt>Demo mode</dt>
              <dd>{version.data?.demo_mode ? "Enabled" : "Disabled"}</dd>
            </div>
          </dl>
        </article>
      </section>
      <article className="panel">
        <p className="eyebrow">Production-readiness record</p>
        <h2>Evidence boundaries</h2>
        {readiness.data ? <JsonViewer value={readiness.data} /> : <EmptyState />}
      </article>
    </>
  );
}

export function ArchitecturePage() {
  const requestSteps = [
    "Eligibility",
    "Sticky assignment",
    "Candidate retrieval",
    "Point-in-time features",
    "LambdaMART ranking",
    "Promotion policy",
    "Persistence",
    "Response",
    "Attribution",
    "Monitoring",
  ];
  const lifecycle = [
    "Validate data",
    "Temporal split",
    "Train",
    "Validate",
    "Promotion gates",
    "Shadow",
    "Approve",
    "Activate",
    "Monitor",
    "Rollback",
  ];
  return (
    <>
      <PageHeader
        eyebrow="System design"
        title="Architecture"
        description="A PostgreSQL-authoritative, artifact-verified platform with explicit evidence boundaries."
        actions={<EvidenceBadge label="portfolio reference implementation" />}
      />
      <section className="architecture-map" aria-label="NudgeIQ system architecture">
        <div className="architecture-map__lane">
          <span>Experience</span>
          <strong>React dashboard</strong>
          <strong>FastAPI</strong>
        </div>
        <div className="architecture-map__lane">
          <span>Decision path</span>
          <strong>Retrieval</strong>
          <strong>LambdaMART</strong>
          <strong>Uplift policy</strong>
          <strong>Experiments</strong>
        </div>
        <div className="architecture-map__lane">
          <span>Evidence & control</span>
          <strong>Events + attribution</strong>
          <strong>Monitoring</strong>
          <strong>Shadow + replay</strong>
        </div>
        <div className="architecture-map__lane">
          <span>State & lifecycle</span>
          <strong>PostgreSQL</strong>
          <strong>Redis</strong>
          <strong>Prefect</strong>
          <strong>MLflow</strong>
          <strong>Local artifacts</strong>
        </div>
      </section>
      <section className="split-grid">
        <Flow title="Request flow" steps={requestSteps} />
        <Flow title="Model lifecycle" steps={lifecycle} />
      </section>
    </>
  );
}

function Flow({ title, steps }: { title: string; steps: string[] }) {
  return (
    <article className="panel">
      <p className="eyebrow">Ordered and auditable</p>
      <h2>{title}</h2>
      <ol className="flow-list">
        {steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
    </article>
  );
}

export function AboutPage() {
  return (
    <>
      <PageHeader
        eyebrow="v1.0.0-rc1"
        title="About NudgeIQ"
        description="A production-style portfolio project for reasoning about recommendations, interventions, and evidence."
        actions={<EvidenceBadge label="not production certified" />}
      />
      <section className="split-grid">
        <article className="panel prose">
          <h2>What it demonstrates</h2>
          <p>
            NudgeIQ combines sparse retrieval, supervised ranking, synthetic causal-promotion
            evaluation, deterministic experimentation, event attribution, historical replay, and an
            observable MLOps lifecycle.
          </p>
          <p>
            PostgreSQL is authoritative. MLflow is linked metadata. Artifacts are checksummed before
            use. Routine selection is validation-only; TEST remains locked.
          </p>
        </article>
        <article className="panel prose">
          <h2>What it does not claim</h2>
          <p>
            This local demo does not claim production capacity, enterprise security, customer
            impact, or real causal uplift. Synthetic and replay evidence is labeled wherever it is
            displayed.
          </p>
        </article>
      </section>
    </>
  );
}

function short(value: unknown): string {
  if (value === null || value === undefined || value === "") return "Unavailable";
  const text = String(value);
  return text.length > 22 ? `${text.slice(0, 10)}…${text.slice(-7)}` : text;
}

function numberOrUnavailable(value: unknown): string {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function moneyOrUnavailable(value: unknown): string {
  return typeof value === "number"
    ? new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(value)
    : "Unavailable";
}
