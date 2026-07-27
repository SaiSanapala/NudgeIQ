# Milestone 8 production-readiness report

Status: **Milestone 8 local verification complete**. This is not internet-scale capacity,
enterprise-security, or production-deployment certification. All measurements below were collected
on July 23, 2026 from deterministic fixture data and controlled local Docker traffic. They are not
Retailrocket or real-business benchmarks.

## Implemented controls

- Live recommendation requests persist the exact ordered, typed, pre-decision LambdaMART or policy
  feature vector. Snapshot identity includes model, feature-set, feature-registry, request, entity,
  schema, source, prediction time, missing/default indicators, and a SHA-256 checksum. Hidden uplift
  truth and post-treatment fields are rejected. Best-effort persistence is idempotent and has
  age-based retention.
- Bounded, non-impression candidate evidence records the pre-ranking order, source ranks/scores,
  source model versions, retrieval configuration, eligibility, and immutable TRAIN-derived
  popularity profile/band. This supports delayed head/mid-tail/long-tail candidate and final-ranking
  recall without redefining bands from live outcomes.
- Matching live snapshots feed drift current windows. Model, feature-set, registry, order, type, and
  checksum mismatches are explicit unavailable results. Numeric drift records PSI, Wasserstein
  distance, and missingness change; categorical drift records Jensen-Shannon divergence and unseen
  categories.
- Automatic shadow serving is deterministic and isolated from visible recommendations,
  impressions, treatments, and attribution. Failures and timeouts persist separately and do not
  fail active serving. Reads verify the manifest and every payload checksum. Detailed artifacts use
  age/count/byte retention; pending/running/investigation records are protected and PostgreSQL
  summaries remain.
- The Prefect retraining evaluation flow is TRAIN-fit/validation-select only, verifies artifacts,
  links non-authoritative MLflow metadata to PostgreSQL, supports the five promotion decisions, and
  never auto-activates a candidate. Rollback includes artifact, reference, readiness, and smoke
  verification.
- First-class delayed-quality, retrieval-source, popularity-band, experiment-integrity, policy, and
  replay-integrity monitors persist sample sizes, evidence, unavailable reasons, and suitability.
  Critical replay/integrity failures cannot be reported suitable for analysis.
- Reference candidates are checksummed and compatibility-checked, compared with the active
  reference, and explicitly approved or immutably rejected. Rotation failure does not replace the
  active reference. Alerts support deduplication, acknowledgement, suppression/expiry,
  unsuppression, recovery, and audit history.
- Integration tests use a unique temporary PostgreSQL database, MLflow namespace, and artifact
  root per run, with scoped cleanup. Registry reconciliation is report-first and cannot delete
  protected champion/candidate records.

## Executed evidence

Docker Engine 29.6.1 and Compose 5.3.0 ran PostgreSQL, Redis, API, Prefect server/worker, and MLflow.
Alembic upgraded to `20260723_0013`, downgraded to `20260722_0012`, and re-upgraded online. Ruff
format/lint and strict mypy passed. The final suite executed 148 tests: 148 passed, none skipped,
with 80.85% coverage. PostgreSQL integration databases were removed after the suite and did not
change the long-lived development registry count.

The final cold phase used 10 users at 2 users/second for 30 seconds with automatic shadow serving
and exact evidence persistence. It completed 497 requests with zero failures at 16.71 requests/s;
aggregate P50/P95/P99 were 23/550/930 ms. The final sustained phase used the same concurrency for
180 seconds and completed 2,666 requests with zero failures at 14.84 requests/s. Aggregate
P50/P95/P99 were 34/980/1,700 ms; recommendation P50/P95/P99 were 43/980/1,600 ms; event
P50/P95/P99 were 18/600/860 ms; monitoring P50/P95/P99 were 950/2,000/2,200 ms. These local
monitoring reads intentionally scan a growing development window and are not production latency
certification.

During the sustained run the API used 417.4 MiB, PostgreSQL 183.9 MiB, and Redis 10.51 MiB at the
post-run sample. PostgreSQL had six active connections against a limit of 100. Database size grew
from 85 MB to 102 MB. The run produced 8,600 candidate rows and 8,600 new exact feature snapshots.
Automatic shadow executions completed without load failures; across the retained database history,
862 completed executions had 34.77 ms average and 72.28 ms P95 shadow latency.

Serving-evidence cleanup dry-ran, removed 8,600 expired snapshots plus 8,600 expired candidate rows,
and reclaimed zero rows on the idempotent rerun. The corrected shadow retention check started with
five registered artifacts, reclaimed three older artifacts (29,534 bytes), retained the newest two
(19,691 bytes), and reclaimed zero on its second run. Unregistered directories are never removed
by registry retention.

Report-first registry cleanup reduced positively identified historical test pollution from 825 to
68 PostgreSQL model records while preserving dependent audit evidence. Final reconciliation
reported champion MLflow version 57 and candidate version 58 as healthy PostgreSQL-linked
artifacts. It still reports older unaliased missing/orphaned/incompatible records; these remain
audit-visible and are not eligible for activation.

PostgreSQL outage verification returned 503 readiness with Redis still healthy and a sanitized 503
recommendation error; after restart both readiness and serving recovered to 200. With the Prefect
server stopped, a submitted monitoring flow failed visibly, active recommendation serving remained
200, and pipeline/model/promotion registry counts stayed unchanged. After restart, the same Prefect
flow completed successfully. Docker-backed tests exercised live-endpoint shadow failure and timeout,
reference rejection and corrupt rotation, alert suppression, rollback smoke failure, candidate
training failure, experiment-integrity violations, monitoring/alert persistence failure, replay
resume/integrity, and checksum corruption.

## Limitations and remaining operational risk

This evidence is synthetic-fixture and sustained-local-load only. It does not establish production
capacity, multi-host fault tolerance, external alert delivery, disaster recovery, enterprise
authentication, rate-limit policy, immutable remote artifacts, or real causal uplift. CPU values
are point samples rather than process-integrated maxima; database pool wait/timeout duration is not
exported. Historical non-aliased registry inconsistencies remain quarantined/reportable rather than
blindly deleted. MLflow and Prefect are optional control-plane dependencies; PostgreSQL remains the
application source of truth. TEST data is not used for routine selection, hidden synthetic uplift
truth is excluded from serving snapshots, and all generated artifacts remain Git-ignored.

## Milestone 9 dashboard note

The `1.0.0-rc1` dashboard is a local demonstration and inspection client layered over the
independently usable API. Its seeded records, screenshots, and browser checks are synthetic,
replay-derived, offline, or live-local evidence as labeled; they do not extend the Milestone 8
capacity or causal claims. Node 20, clean frontend checks, Docker health, the deterministic demo,
and browser workflows are release-candidate verification—not production certification.
