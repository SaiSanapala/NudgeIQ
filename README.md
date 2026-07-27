# NudgeIQ

NudgeIQ is a production-style e-commerce personalization reference platform. It retrieves and
ranks products, estimates the incremental effect of promotions in a clearly labeled simulation,
assigns controlled experiment variants, attributes outcomes, and monitors the full model lifecycle.

It answers two linked questions: “What should we recommend to this user?” and “Would a promotion
change the outcome, rather than merely subsidize a purchase that was already likely?”

The platform uses public interaction-data workflows and deterministic synthetic fixtures for
repeatable evaluation. Promotion outcomes are simulated because the source data does not contain
randomized promotion exposure.

This repository is the **Milestone 9 release candidate (`1.0.0-rc1`)**. It adds a responsive
React dashboard and deterministic local demo to the verified data, recommendation, ranking,
synthetic uplift, experimentation, replay, monitoring, shadow, and MLOps foundations.

![NudgeIQ operations overview](docs/images/overview.png)

Milestone 6 promotion estimates remain synthetic workflow verification, not real-world causal
evidence. Milestone 7 replay results are observational/simulated and do not prove that NudgeIQ
caused historical outcomes. See [the experiment and serving design](docs/experimentation.md),
[the causal promotion design](docs/causal-promotion.md), and the
[uplift model card](docs/model-card-uplift.md).

## Technology stack

- Python 3.12, FastAPI, Pydantic Settings, LightGBM LambdaMART, PyArrow/Parquet
- React 18, TypeScript, Vite, Playwright, Node 20
- PostgreSQL, SQLAlchemy 2.x, Alembic
- Redis
- Pytest, Ruff, mypy, coverage
- Docker, Docker Compose, GitHub Actions

## Local setup

1. Install Python 3.12 and Node 20, then copy the environment template:

   ```sh
   cp .env.example .env
   ```

2. Create an environment and install the project with development tools:

   ```sh
   python3.12 -m venv .venv
   . .venv/bin/activate
   make install
   ```

3. Start PostgreSQL and Redis, then apply the schema and run the API:

   ```sh
   docker compose up -d postgres redis
   make migrate
   make run
   ```

## Docker setup

Start the full stack, including the dashboard and automatic migration on API startup:

```sh
docker compose up --build
```

The dashboard is available at `http://localhost:3000`; the independent API remains available at
`http://localhost:8000`. Seed the deterministic synthetic demonstration with `make demo-setup`,
then validate it with `make verify-demo`. Stop the stack with `make docker-down`.

## Environment configuration

All configuration uses the `NUDGEIQ_` prefix. Copy `.env.example` to `.env` for local use. The relevant settings cover application metadata, debug and API binding, PostgreSQL host/port/database/user/password, Redis host/port/database, and log level. Do not commit real credentials.

## Migrations

```sh
make migrate
alembic revision --autogenerate -m "describe change"
```

The migrations create system metadata plus canonical interaction data, split assignments,
model/evaluation/retrieval registries, analysis runs, compact ranking/uplift metadata, experiment
assignments, serving logs, online events, attributions, and replay checkpoints. Large analysis rows
remain in checksummed artifacts rather than PostgreSQL.

## Data pipeline

The selected source is Retailrocket's e-commerce interaction dataset. It provides real, anonymized views, add-to-carts, and purchases over time plus limited item properties; it does not contain promotion or experiment data. See [the data-pipeline guide](docs/data-pipeline.md) for source/license, mappings, validation policy, data dictionary, temporal-leakage protections, and limitations.

```sh
make data-download
make data-validate
make data-summary
make data-ingest       # synthetic fixture; PostgreSQL required
DATASET_VERSION_ID=... make data-split
```

## Testing and quality checks

```sh
make format
make lint
make typecheck
make test
```

Integration tests automatically skip when PostgreSQL and Redis are unavailable. In CI, both services are started and migrations are exercised.

## API examples

```sh
curl http://localhost:8000/health
# {"status":"ok","service":"NudgeIQ"}

curl http://localhost:8000/ready
# {"status":"ready","checks":{"postgres":{"status":"ok"},"redis":{"status":"ok"}}}
```

`/health` is a process liveness check. `/ready` checks PostgreSQL and Redis and returns HTTP 503 with per-dependency status when either is unavailable. Every response includes an `X-Request-ID` header.

## Portfolio demo

```sh
docker compose up -d --build
make demo-setup
make verify-demo
```

The dashboard includes overview, recommendation provenance and linked events, experiments,
promotion policy, models, monitoring, alerts, shadow execution, replay, pipelines, system health,
architecture, and claim boundaries. Synthetic, replay-derived, offline, and live-local evidence is
identified in the UI. Ranking scores are relative ordering scores—not probabilities.

See the [demo guide](docs/demo-guide.md), [frontend guide](docs/frontend.md), and
[screenshot guide](docs/screenshots.md).

## Current limitations

The local release candidate is not production-capacity or enterprise-security certified. It
provides a synchronous development serving path and maximum-speed replay, not a low-latency
distributed service. PostgreSQL is authoritative; Redis cache status is recorded but the initial
correct path deliberately behaves as a miss rather than allowing stale assignments.
Event attribution is last-touch bookkeeping, not causal inference. Replay outcomes were not
caused by NudgeIQ recommendations. Promotion uplift remains based on transparent synthetic data.
There is no Kafka, Kubernetes, contextual bandit, adaptive allocation, or production traffic.
Product/context metadata remains limited by anonymized Retailrocket fields.

## Release verification

Use Node 20 (`nvm use`) and a clean Python 3.12 environment:

```sh
make verify-release
```

The command runs backend formatting, lint, strict typing, tests and coverage; frontend clean
install, lint, typing, tests and build; Compose validation; migration state; demo health; repository
artifact checks; and `git diff --check`. Browser verification is documented separately because it
requires the running seeded stack.

## Milestone 3 operational baseline workflow

Baseline training is now intentionally bound to persisted PostgreSQL split assignments. Production commands require a dataset version and always join `interactions` to `split_assignments` using that version; training accepts only the persisted `train` split and a cutoff can only further restrict it. Validation and test rows cannot enter a training query.

Artifacts are local and versioned below `artifacts/models/` (which is Git-ignored). Each contains `model.pkl` and a deterministic-keyed `manifest.json` with dataset/split identity, cutoff, model and eligibility configuration, counts, timestamp range, schema version, library version, and SHA-256 checksums. Writes refuse to overwrite an existing directory; loading verifies checksums before unpickling.

Training lifecycle is `pending` → `running` → `completed` only after artifact reload succeeds. Failures are recorded as `failed` with a bounded error message. Evaluation requires an explicit validation or test split and persists per-K aggregate metric rows. The current evaluator records Precision, Recall, NDCG, Hit Rate, MRR, catalog coverage, user coverage, average recommendation popularity, novelty, and diversity only when category metadata is sufficient. The configured eligibility policy is passed into evaluation; it is not silently replaced by a default.

Commands (PostgreSQL required):

```bash
python -m nudgeiq.recommendation.cli train-popularity DATASET_VERSION
python -m nudgeiq.recommendation.cli train-category-popularity DATASET_VERSION
python -m nudgeiq.recommendation.cli train-item-cf DATASET_VERSION
python -m nudgeiq.recommendation.cli tune-als DATASET_VERSION --config configs/als-tuning.yaml
python -m nudgeiq.recommendation.cli evaluate MODEL_VERSION --split validation
python -m nudgeiq.recommendation.cli compare
python -m nudgeiq.recommendation.cli recommend artifacts/models/popularity/MODEL_VERSION USER_ID
```

Read-only inspection endpoints are `GET /models`, `GET /models/{id}`, `GET /models/{id}/metrics`, `GET /evaluations`, `GET /evaluations/compare`, and `GET /models/{id}/recommendations/{user_id}?limit=10`. These are development/administrative inspection endpoints, not real-time serving.

Synthetic fixture results must be labelled synthetic. No full public-dataset ingestion, benchmark, or Docker integration result is claimed unless those commands are actually executed.

Evaluation uses K values 5, 10, and 20 and reports `all`, `warm`, `low_history`, and `cold` segments. Warm users have at least the configured history threshold, low-history users have between one and threshold-minus-one training interactions, and cold users have none. Eligibility flags are explicit CLI options, and the full policy is persisted with every result. JSON and Markdown reports are written under `artifacts/evaluations/`.

## Milestone 4 workflow

Current work includes sparse ALS and unified candidate retrieval. See [the baseline guide](docs/recommendation-baselines.md) and [the ALS/retrieval guide](docs/matrix-factorization-retrieval.md).

## Milestone 5 ranking workflow

The [ranking-system design](docs/ranking-system.md) defines the temporal windows, point-in-time feature registry, labels, group validation, same-pool baselines, artifacts, metrics, and limitations. The [LambdaMART model card](docs/model-card-lambdamart.md) documents intended use and failure modes.

```bash
python -m nudgeiq.ranking.cli build-dataset DATASET_VERSION RETRIEVAL_CONFIG
python -m nudgeiq.ranking.cli validate-dataset RANKING_DATASET_VERSION
python -m nudgeiq.ranking.cli train RANKING_DATASET_VERSION
python -m nudgeiq.ranking.cli tune RANKING_DATASET_VERSION --config configs/ranker-tuning.json
python -m nudgeiq.ranking.cli evaluate MODEL_VERSION --split validation
python -m nudgeiq.ranking.cli compare MODEL_VERSION
python -m nudgeiq.ranking.cli inspect-user MODEL_VERSION USER_ID
python -m nudgeiq.ranking.cli feature-report RANKING_DATASET_VERSION
```

The administrative endpoints are `GET /ranking-datasets`, `GET /ranking-datasets/{version}`, `GET /ranking-models`, `GET /ranking-models/{version}`, `GET /ranking-models/{version}/metrics`, `GET /ranking-models/{version}/features`, `GET /ranking-models/{version}/recommendations/{user_id}`, and `GET /ranking-comparisons/{version}`. They are inspection endpoints, not low-latency production serving.

Generated ranking datasets, models, tuning runs, and evaluations live below Git-ignored `artifacts/`. All synthetic-fixture reports say they are functional verification only; this repository does not claim real Retailrocket ranking results unless that workflow is actually run and recorded.

## Milestone 7 experiment, serving, and replay workflow

Experiment configuration is immutable after activation. Assignment uses SHA-256 over experiment,
user, and salt, maps to 10,000 buckets, and is persisted with a unique experiment/user constraint.
Activation checksum-verifies every retrieval, ranking, uplift, and policy artifact and rejects
mixed dataset versions. PostgreSQL remains the source of truth for assignments.

```bash
python -m nudgeiq.experiments.cli create --config configs/experiment.json
python -m nudgeiq.experiments.cli validate EXPERIMENT_ID
python -m nudgeiq.experiments.cli activate EXPERIMENT_ID
python -m nudgeiq.experiments.cli assign EXPERIMENT_ID USER_ID
python -m nudgeiq.experiments.cli analyze EXPERIMENT_ID
python -m nudgeiq.replay.cli start DATASET_VERSION EXPERIMENT_ID
python -m nudgeiq.replay.cli status REPLAY_RUN_ID
python -m nudgeiq.replay.cli resume REPLAY_RUN_ID
python -m nudgeiq.replay.cli analyze REPLAY_RUN_ID
```

The serving endpoint is `GET /recommendations/{user_id}?limit=10`. It resolves a persisted
assignment, loads the configured Milestone 4 retrieval sources, optionally applies the Milestone 5
ranker and Milestone 6 targeting policy, then commits the request, every impression, and any
promotion decision before returning. Scores are relative ranking scores—not probabilities.
`POST /events` is idempotent by `event_id`, validates linked records and assignment consistency,
and produces deterministic last-touch attribution when eligible.

Administrative endpoints cover `/experiments`, `/replay-runs`, assignments, variants, results,
guardrails, SRM, and controlled lifecycle transitions. Full contracts, attribution windows,
statistics, replay semantics, and failure behavior are in
[docs/experimentation.md](docs/experimentation.md).

## Milestone 8 operations

Milestone 8 adds Prometheus-compatible `/metrics`, versioned batch monitoring and drift reports,
managed feature-reference profiles, deduplicated alert lifecycles, Prefect 3 flows,
non-authoritative MLflow tracking, validation-only promotion gates, manual approval, audited
rollback, automatic sampled same-request shadow execution, a top-level retraining-evaluation flow,
and sustained Locust scenarios. Generated monitoring, reference, promotion, shadow, MLflow, and
load artifacts remain Git-ignored.

```bash
docker compose up -d --build
python -m nudgeiq.monitoring.cli system --window 1h
python -m nudgeiq.monitoring.cli data-quality --window 24h
python -m nudgeiq.monitoring.cli recommendations --window 24h
python -m nudgeiq.monitoring.cli build-reference MODEL_VERSION --source-split train
python -m nudgeiq.monitoring.cli delayed-quality --window 24h
python -m nudgeiq.monitoring.cli retrieval-sources --window 24h
python -m nudgeiq.monitoring.cli popularity-bands --window 24h
python -m nudgeiq.monitoring.cli cleanup-serving-evidence
python -m nudgeiq.shadow.cli cleanup --dry-run
python -m nudgeiq.shadow.cli cleanup
python -m nudgeiq.pipelines.cli cleanup-test-registry --dry-run
python -m nudgeiq.pipelines.cli retraining-evaluation retrieval \
  --dataset-version DATASET_VERSION --config configs/retraining-evaluation.json
python -m nudgeiq.pipelines.cli evaluate-promotion CANDIDATE INCUMBENT \
  --model-type ranking --candidate-metrics candidate.json --incumbent-metrics incumbent.json
```

See [monitoring and drift](docs/monitoring.md), [Prefect and MLflow](docs/orchestration.md),
[promotion and rollback](docs/model-promotion.md), [load testing](docs/load-testing.md), the
[runbooks](docs/runbooks.md), and the measured
[production-readiness report](docs/production-readiness.md). Candidate activation always requires
an explicit named approval. MLflow cannot activate a model by itself. TEST data is not used for
routine monitoring-driven selection. The readiness report records measured synthetic-fixture
evidence and remaining production-environment limitations.
