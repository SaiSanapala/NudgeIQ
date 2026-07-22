# Milestone 8 production-readiness report

Status: **Milestone 8 remediation implemented; tag readiness depends on the verification results
below**. This is not a claim of
internet-scale capacity or production deployment certification. All measurements below were
collected on July 22, 2026 from the deterministic synthetic fixture and controlled local traffic;
none are Retailrocket or real-business benchmarks.

## Completed operational paths

- Eligible live recommendation requests can be deterministically sampled into an active shadow
  deployment. Active results are persisted and returned independently; shadow work has a bounded
  timeout, cannot emit impressions/treatments, records `shown_to_user=false`, is idempotent per
  deployment/request, and produces checksummed artifacts.
- The top-level Prefect retraining flow resolves a persisted dataset, verifies TRAIN and validation
  assignments, trains through the PostgreSQL TRAIN-only loader, verifies artifacts, links MLflow
  metadata, compares candidate/incumbent on validation, persists gates, and requires named manual
  approval. TEST is inaccessible to the flow.
- Ranking reference profiles are extracted from versioned artifacts/registries, checksummed,
  proposed, explicitly approved, and archived during controlled rotation. Automatic current-window
  extraction either runs from persisted validation feature rows or reports precise unavailability.
- Delayed quality, retrieval-source, TRAIN-derived popularity-band, experiment-integrity, policy,
  and replay-integrity monitors are first-class persisted runs with bounded windows and explicit
  unavailable-metric reasons.
- Migration `20260722_0011` adds shadow-deployment and drift-reference lifecycle metadata and is
  reversible to `20260722_0010`.

## Executed evidence

Docker Engine and Compose ran PostgreSQL, Redis, API, Prefect server/worker, and MLflow. PostgreSQL,
Redis, API, and Prefect health checks were healthy. Alembic reached `20260722_0011` online. The
top-level `candidate-retraining-evaluation` flow completed for synthetic dataset
`7955de244c8aef1fa9313372ef067e286c9bb840938ee55f301a8129a5fa1ef8`: 27 persisted TRAIN events
were fit, 18 persisted validation events were evaluated, TEST was false, MLflow run
`00723ec9c37c4644be96d7711b1dada6` registered candidate model version 25, promotion gates rejected
the tied candidate, and automatic activation remained false. Its NDCG/recall numbers are fixture
functional values, not quality claims.

The warm controlled load used 10 users, a spawn rate of 2/s, and sustained traffic for 180 seconds.
Its persisted aggregate CSV contains 3,606 HTTP requests with zero unexpected failures at 20.16 requests/s. Aggregate
latency was P50 14 ms, P95 250 ms, P99 480 ms, maximum 918 ms. Endpoint P95 values were 130 ms for
event ingestion, 160 ms for experiment results, 630 ms for monitoring, and 230 ms for
recommendations. Readiness remained healthy. During a sample, API usage was 28.6% CPU/206.7 MiB,
PostgreSQL was 13.4% CPU/130.4 MiB with six database connections, and database size was 29.6 MB.
After the run, API memory was 295.2 MiB, PostgreSQL memory 141.2 MiB, database size 43.3 MB, and
readiness remained healthy. A separate post-restart 30-second cold phase completed 507 requests
with zero unexpected failures, P50 21 ms, P95 400 ms, P99 700 ms, and maximum 1,049 ms.

At the end of the sustained phase, automatic shadowing recorded 951 eligible and 951 sampled
requests, 100% execution/completion, zero errors/timeouts/stale pending runs, 17.98 ms average
shadow latency, and 1.0 top-10 overlap because the synthetic check intentionally used equivalent
active/shadow source models. That overlap is plumbing evidence only.

Ruff lint/format and mypy passed. The final suite executed 133 tests, including Docker-backed
PostgreSQL integration and online migration cases: 133 passed, none skipped, with 80.83% coverage.
The final low-sample monitor smoke correctly reported `insufficient_data` rather than healthy.
No alert was created because no configured breach was observed. Policy/replay monitor calculations
and persistence passed deterministic unit/integration tests; no live policy or replay subject was
available after the intentional migration round-trip, so no live metric is claimed.

## Acceptance and limitations

The checked-in local acceptance policy is P95 no more than 1,000 ms, unexpected failure rate no
more than 1%, no observed database-pool timeouts, and continuously healthy readiness. The warm and
cold aggregate results satisfy the latency/failure/readiness thresholds. The application does not
currently export a database-pool timeout counter, so that acceptance input is unavailable rather
than assumed zero. Peak process memory, Redis cache hit ratio, host saturation, and a production
capacity limit were not measured. This run therefore sets `capacity_certification=false`.

The final expanded audit identified tag blockers that the earlier local completion check did not
cover: the experiment, policy, replay, retrieval-source, and popularity-band monitors do not yet
persist every required integrity/provenance metric (or an explicit unavailable row); live shadow
artifacts have no enforced retention bound and grew during sustained traffic; live shadow artifact
checksums are not verified by administrative reads; reference rotation has no explicit rejection
workflow; the retraining flow does not create a deployment for a `shadow_only` decision; and the
promotion evaluator does not currently emit `shadow_only` or `manual_review`. These omissions are
documented rather than represented as verified behavior. Delayed-quality attribution was corrected
during the audit to enforce post-display events inside the configured attribution window.

Administrative authentication, external alert delivery, high availability, disaster recovery,
secret management, immutable remote artifact storage, and production-scale capacity testing remain
deployment responsibilities outside the requested Milestone 8 code scope. Promotion always
requires a named operator. Redis/MLflow/Prefect degrade independently where documented;
PostgreSQL and checksum-valid serving artifacts remain authoritative. Synthetic uplift remains
simulation evidence and is never described as real causal impact.
