# NudgeIQ

NudgeIQ is an e-commerce personalization platform in development. It will eventually recommend and rank products, estimate the incremental effect of promotions, assign controlled experiment variants, and measure outcomes. This repository currently implements **Milestone 4: sparse matrix factorization and unified candidate retrieval**.

## Technology stack

- Python 3.12, FastAPI, Pydantic Settings
- PostgreSQL, SQLAlchemy 2.x, Alembic
- Redis
- Pytest, Ruff, mypy, coverage
- Docker, Docker Compose, GitHub Actions

## Local setup

1. Install Python 3.12 and copy the environment template:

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

Start the full stack, including automatic migration on API startup:

```sh
docker compose up --build
```

The API is available at `http://localhost:8000`. Stop it with `make docker-down`.

## Environment configuration

All configuration uses the `NUDGEIQ_` prefix. Copy `.env.example` to `.env` for local use. The relevant settings cover application metadata, debug and API binding, PostgreSQL host/port/database/user/password, Redis host/port/database, and log level. Do not commit real credentials.

## Migrations

```sh
make migrate
alembic revision --autogenerate -m "describe change"
```

The migrations create system metadata plus canonical users, items, interactions, dataset-version, ingestion-run, quality-result, and split-assignment tables.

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

## Current limitations

Milestone 4 contains offline baselines, sparse implicit ALS, and provenance-preserving candidate retrieval only. It does not contain learning-to-rank, uplift modeling, promotion decisions, experiment assignment, real-time serving, workflow orchestration, object storage, or a frontend. Product metadata is limited by the anonymized Retailrocket source. The full raw source is not downloaded or committed during tests.

## Next milestone

**Milestone 5 recommendation:** add supervised learning-to-rank over these versioned candidate pools, using training-only feature construction and validation-based configuration selection. Keep causal promotion targeting and experimentation out of scope.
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

Current work includes sparse ALS and unified candidate retrieval. See [the baseline guide](docs/recommendation-baselines.md) and [the ALS/retrieval guide](docs/matrix-factorization-retrieval.md). No learning-to-rank, uplift, experiments, or real-time serving is implemented.
