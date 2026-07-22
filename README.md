# NudgeIQ

NudgeIQ is an e-commerce personalization platform in development. It will eventually recommend and
rank products, estimate the incremental effect of promotions, assign controlled experiment
variants, and measure outcomes. This repository currently implements **Milestone 6: transparent
synthetic promotion simulation, uplift modeling, and offline profit-aware targeting policy**.

Milestone 6 output is explicitly synthetic workflow verification, not real-world causal evidence.
It does not implement live promotion decisions or experiment assignment. See
[the causal promotion design](docs/causal-promotion.md) and
[uplift model card](docs/model-card-uplift.md).

## Technology stack

- Python 3.12, FastAPI, Pydantic Settings, LightGBM LambdaMART, PyArrow/Parquet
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

The migrations create system metadata plus canonical interaction data, split assignments, model/evaluation/retrieval registries, analysis runs, and compact ranking-dataset metadata. Ranking rows remain in checksummed Parquet rather than PostgreSQL.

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

Milestone 5 contains offline candidate retrieval and LambdaMART ranking only. It does not contain calibrated purchase probabilities, promotion decisions, causal/uplift models, experiment assignment, real-time serving, event replay, workflow orchestration, object storage, or a frontend. Product/context metadata is limited by the anonymized Retailrocket source. The full raw source is not downloaded or committed during tests.

## Next milestone

**Milestone 6 recommendation:** design promotion-outcome data contracts and a leakage-safe causal/uplift evaluation plan before implementing any promotion-targeting model. Keep ranker scores explicitly non-probabilistic and preserve the locked test split until the documented final evaluation gate.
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
