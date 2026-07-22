# Milestone 7: experiments, serving, attribution, and replay

## Scope and safety claims

Milestone 7 adds controlled user-randomized experiments and a synchronous production-style
decision path. It does not add adaptive allocation, contextual bandits, automated retraining,
Kafka, Kubernetes, or a frontend. A replayed historical click or purchase was not caused by the
recommendation generated during replay. Last-touch event attribution is not causal attribution.
Promotion estimates still come from the explicitly synthetic Milestone 6 framework.

## Experiment and variants

An experiment records name/description/hypothesis, creator source and metadata, user
randomization, start/end, status, allocation, salt, eligibility, mutual-exclusion group, priority,
primary/secondary metrics, guardrails, and attribution rules. The lifecycle supports
`draft → scheduled → active ↔ paused → completed`; draft experiments may also activate directly,
and cancellation is allowed from nonterminal states. Completed and cancelled states are terminal.

The first portfolio is represented by configuration rather than hard-coded behavior:

- control: baseline retrieval ordering, no promotion;
- ranking treatment: selected retrieval plus the checksum-verified LambdaMART version;
- promotion treatment: the same retrieval/ranker plus a checksum-verified synthetic uplift model
  and profit-aware policy.

Exactly one control is required and allocations total 10,000 basis points. Activation fails if a
referenced artifact is missing, corrupt, incomplete, trained on a different dataset version, or if
an uplift model and targeting policy disagree. Once active, allocations, model/policy versions,
salt, primary metric, and attribution rules are immutable; create a new experiment version to
change them.

## Assignment, eligibility, and exclusion

The assignment bucket is:

```text
SHA256(experiment_id + ":" + user_id + ":" + assignment_salt)[0:8 bytes] mod 10000
```

Ordered cumulative allocation boundaries choose the variant. A unique `(experiment_id, user_id)`
constraint makes assignment sticky and retry-safe. Persisted PostgreSQL assignment always wins;
cache data may accelerate lookup later but never overrides it.

Eligibility can require minimum history, country, environment, and explicit exclusions. Rejected
rules return structured reason codes. Experiments sharing an exclusion group cannot both assign
the same user while active. Candidate experiments resolve by priority and then stable experiment
ID.

## Serving and transaction boundary

`GET /recommendations/{user_id}` accepts `limit`, optional explicit experiment/session context,
and an optional `Idempotency-Key` header. It:

1. resolves an active eligible experiment and persisted assignment;
2. verifies and loads the selected retrieval configuration;
3. preserves all source scores/ranks/model versions;
4. optionally computes the exact registered LambdaMART feature order and ranks candidates;
5. optionally evaluates the selected synthetic uplift/profit policy using pre-decision history;
6. opens a short persistence transaction after inference;
7. flushes the request, then inserts all impressions and the promotion decision atomically;
8. returns only after the transaction commits.

If logging fails, no untracked response is returned. Artifact corruption produces HTTP 409.
Unknown users produce 404 and invalid configuration produces 400. Ineligible known users receive
the active experiment's control retrieval behavior without an assignment, experimental exposure,
or promotion; the response records a structured fallback reason. Ranking scores are relative
ordering values and are explicitly marked as not probabilities. The response includes experiment,
variant, assignment, request, model provenance, promotion reason, and source provenance. The first
implementation records honest cache misses; PostgreSQL is authoritative.
Checksum-verified deserialized model objects are cached in-process by artifact path and manifest
checksum; every load still verifies all file checksums, so mutation or corruption cannot be hidden
by the cache. Recommendation-response and assignment caches remain disabled to avoid stale online
state; their cache status is therefore reported honestly as a miss.

## Online event schema and retry behavior

`POST /events` supports `impression`, `view`, `click`, `add_to_cart`, `remove_from_cart`,
`purchase`, `promotion_impression`, `promotion_click`, and `promotion_redemption`. Required fields
are event ID, user ID, event type, and timezone-aware timestamp. Optional links include item,
session, request, impression, promotion decision, experiment, variant, order, revenue, quantity,
and JSON metadata.

The API rejects unknown types, naive/far-future timestamps, negative revenue/quantity, missing
links, user/item mismatches, and client experiment/variant values that disagree with persisted
requests. `NUDGEIQ_EVENT_FUTURE_TOLERANCE_SECONDS` defaults to 300. Duplicate event IDs return the
previous record (HTTP 200) rather than duplicating data. Link-validation failures are recorded in
`event_ingestion_rejections` with bounded reason and source values.

## Event attribution

The initial deterministic rule is the last qualifying recommendation impression for the same user
and item, strictly before the outcome and inside its window. Timestamp ties use impression ID as a
stable tie-break. Session equality is preferred when provided. Defaults are:

- click: 30 minutes;
- add to cart: 24 hours;
- purchase: 7 days;
- promotion redemption: 24 hours.

A promotion decision is attached only when it was offered and preceded the event. Every result
stores the rule, window, configuration, revenue, and promotion cost. This is event attribution,
not evidence of causal impact.

## Analysis and statistics

User-randomized experiments aggregate at the assigned-user level. Impressions are never treated as
independent users. Reports distinguish assigned users, exposed users, requests, impressions,
clicks, carts, purchases, offers, and redemptions. They include user-level CTR/cart/conversion and
promotion rates, revenue/AOV/cost/net revenue, estimated incremental profit, clicked/purchased
rank, catalog coverage, concentration, fallback/empty/error/cache rates, and measured P50/P95/P99
latency. A metric that cannot be supported is returned as unavailable with a reason rather than
fabricated.

Binary control comparisons include absolute difference, relative lift, standard error, confidence
interval, p-value, and assignment-unit denominators. Continuous comparisons use deterministic
assignment-unit bootstrap. Sample-ratio mismatch uses configured assignment allocation—not
exposure—with a chi-square test and an explicit insufficient-sample state below 50 assignments.
Guardrails can define minimum/maximum thresholds and criticality.

Conclusions are deliberately richer than winner/loser: insufficient data, no detectable
difference, primary-metric improvement/harm, guardrail violation, SRM, invalid analysis, or
replay-only. The primary metric is declared in advance. Secondary metrics are not automatically
multiplicity-corrected, so an isolated significant secondary result does not declare success.

## Replay

Replay reads one dataset version in `(event_timestamp, event_id)` order and preserves per-user
order. The default trigger is a view no more often than every 30 minutes per user. It calls the
same serving and event-ingestion functions used by the API, using simulated event time in records
and features. Maximum speed is the CI default; acceleration metadata is versioned but does not
enter model features.

The run stores dataset/experiment/configuration IDs, trigger and attribution policy, seed, source
range, schema/code labels, checkpoints, last event, counts, runtime, throughput, artifact path, and
checksum. Request/event IDs derive from replay and source IDs, so resume is safe. Statuses are
pending, running, completed, failed, cancelled, and completed-with-errors. Unsupported historical
ratings are counted as errors rather than silently transformed. Replay does not overwrite source
events or historical purchases.

## Persistence and artifacts

Alembic revision `20260722_0009` adds experiments, variants, assignments, recommendation requests,
impressions, promotion decisions, online events, ingestion rejections, attribution results,
experiment analyses, and replay runs. Uniqueness constraints enforce sticky assignment,
idempotency, one impression per request/item, one decision per request, and one attribution per
event/type. Indexed user/item/time and foreign-key paths support lookup and attribution.

Analysis and replay details are versioned below Git-ignored `artifacts/experiments/` and
`artifacts/replay/`. Manifests record SHA-256 checksums. PostgreSQL stores summaries and artifact
references, not large event exports.

## Verification

```bash
ruff check src tests migrations
mypy src tests
pytest
alembic upgrade head
alembic downgrade 20260722_0008
alembic upgrade head
docker compose config --quiet
docker compose up -d --build
```

Docker integration uses the deterministic synthetic fixture only. Synthetic promotion output and
replay output must remain labeled; no full Retailrocket experiment lift or causal impact is
claimed.
