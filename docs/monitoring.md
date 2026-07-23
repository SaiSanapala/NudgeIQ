# Monitoring and drift design

Milestone 8 uses two complementary paths. The request path emits low-cardinality Prometheus
metrics at `/metrics`; scheduled batch monitors read bounded PostgreSQL windows and write summary
rows plus checksummed artifacts. Monitoring is diagnostic and is never allowed to mutate serving
models.

## Windows, metrics, and alerts

`MonitoringWindow` requires timezone-aware start/end values. CLI defaults are trailing `1h`,
`24h`, or `7d` windows. Reference and current windows are recorded independently. Default data
quality rules live in `configs/monitoring.json`, including comparison direction, threshold,
severity, minimum sample, and response. Small samples yield `insufficient_data`, not a false
healthy result.

The batch service records event/rejection/request volume, observed users/items, rejection reasons,
errors, empty recommendations, fallbacks, cache hits, candidate/returned counts, latency
percentiles, catalog coverage, item concentration, source and variant distributions, promotion
offer/cost/profit summaries, and attribution counts. First-class monitors additionally cover
delayed ranking quality, retrieval-source overlap/contribution, TRAIN-derived popularity-band
exposure, experiment integrity, policy outcome/cost/profit distributions, and replay ordering and
duplicates. Metrics unavailable from persisted instrumentation are returned with an explicit
reason rather than a fabricated zero. Prometheus tracks HTTP count and latency,
operational action count, artifact load/cache behavior, and optional dependency state. Labels are
limited to endpoint templates, status class, operation, result, model family, and dependency;
user, request, event, and session identifiers are forbidden because they cause unbounded label
cardinality.

Active threshold breaches create `open` alerts. A repeated breach updates the same active alert.
Acknowledgement is explicit. Consecutive healthy checks resolve the alert; resolved history is
retained, so a future breach creates a new alert. Delivery is PostgreSQL, structured logs, CLI,
and administrative API only.

## Drift

Numeric features use Population Stability Index with reference-derived bins. Categorical features
use Jensen-Shannon divergence and additionally report unseen-category rate. Defaults are warning
at 0.10 and critical at 0.25 for both PSI and Jensen-Shannon in the development defaults.
The configured minimum sample is mandatory. Reference profiles are extracted from a persisted
ranking artifact and registry with TRAIN provenance; TEST is rejected. Candidate
profiles are checksummed and require explicit named approval. Approval archives the prior active
profile, so rotation is auditable and never automatic. Current distributions are built only from
matching, checksummed, pre-decision live or replay feature snapshots. Model, feature-set, registry,
feature-order, type, and checksum mismatches yield `insufficient_data` with feature-specific
reasons; validation rows are not substituted. Hidden synthetic truth is prohibited. Drift is evidence of a
distribution change, not proof that model quality changed.
Delayed validation/replay metrics are reported separately from live outcomes and simulated uplift
diagnostics. Live delayed-quality attribution requires a linked impression, an event timestamp at
or after display, and an event within the configured seven-day window; pre-display and late events
are excluded.

Monitoring artifacts contain `summary.json`, `metrics.csv`, `alerts.json`, `report.md`, and a
SHA-256 `manifest.json` below the Git-ignored `artifacts/monitoring/` directory. An identical run is
idempotent; changed content cannot overwrite an existing run directory.

## Commands and APIs

```bash
python -m nudgeiq.monitoring.cli system --window 1h
python -m nudgeiq.monitoring.cli data-quality --window 24h
python -m nudgeiq.monitoring.cli recommendations --window 24h
python -m nudgeiq.monitoring.cli build-reference MODEL_VERSION --source-split train
python -m nudgeiq.monitoring.cli approve-reference PROFILE_ID --approved-by operator
python -m nudgeiq.monitoring.cli reject-reference PROFILE_ID \
  --rejected-by operator --reason "incompatible profile"
python -m nudgeiq.monitoring.cli feature-drift MODEL_VERSION --window 7d
python -m nudgeiq.monitoring.cli delayed-quality --window 24h
python -m nudgeiq.monitoring.cli retrieval-sources --window 24h
python -m nudgeiq.monitoring.cli popularity-bands --window 24h
python -m nudgeiq.monitoring.cli experiment-integrity --window 24h
python -m nudgeiq.monitoring.cli policy POLICY_VERSION --window 24h
python -m nudgeiq.monitoring.cli replay-integrity REPLAY_RUN_ID --window 24h
python -m nudgeiq.monitoring.cli uplift POLICY_VERSION --window 7d
python -m nudgeiq.monitoring.cli experiment EXPERIMENT_ID
python -m nudgeiq.monitoring.cli replay REPLAY_RUN_ID
python -m nudgeiq.monitoring.cli run-all --window 24h
python -m nudgeiq.monitoring.cli list-alerts
python -m nudgeiq.monitoring.cli acknowledge-alert ALERT_ID
python -m nudgeiq.monitoring.cli resolve-alert ALERT_ID
python -m nudgeiq.monitoring.cli suppress-alert ALERT_ID \
  --suppressed-by operator --reason "controlled maintenance"
python -m nudgeiq.monitoring.cli unsuppress-alert ALERT_ID
python -m nudgeiq.monitoring.cli cleanup-serving-evidence
python -m nudgeiq.monitoring.cli cleanup-serving-evidence --apply
```

The API exposes `/monitoring/runs`, `/monitoring/run`, subject-specific monitoring routes,
`/alerts`, acknowledgement/resolution actions, and Prometheus `/metrics`. These administrative
routes assume network-layer authentication in production; the development application does not
claim built-in enterprise access control.

## Final operational controls

Retrieval monitoring reuses Milestone 4 mean-per-request Jaccard overlap and unique user-item
contribution definitions. Popularity bands always come from persisted TRAIN assignments; a missing
profile is unavailable and current outcomes never redefine it. Numeric drift uses PSI plus
Wasserstein distance and records reference/current missingness.

Live current windows come only from bounded pre-decision `feature_snapshots`; validation rows are
not substituted when instrumentation is unavailable. Replay monitoring emits
`suitable_for_analysis=false` for chronology, assignment, reconciliation, checksum, or version
failures. Alerts support operator/reason/expiry-based suppression and explicit unsuppression.
