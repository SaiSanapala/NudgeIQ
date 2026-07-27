.PHONY: install format lint typecheck test migrate run docker-up docker-down data-download data-ingest data-validate data-split data-summary train-als generate-candidates ranking-dataset train-ranker tune-ranker evaluate-ranker monitoring-system monitoring-all monitoring-delayed monitoring-sources monitoring-popularity reference-build retraining-evaluation list-alerts load-test frontend-install frontend-lint frontend-typecheck frontend-test frontend-build frontend-run demo-setup demo-verify demo-reset demo-run verify-demo verify-release

install:
	python3.12 -m pip install -e '.[dev]'

format:
	ruff format src tests

lint:
	ruff check src tests

typecheck:
	mypy src tests

test:
	pytest

migrate:
	alembic upgrade head

run:
	uvicorn nudgeiq.main:app --host $${NUDGEIQ_API_HOST:-0.0.0.0} --port $${NUDGEIQ_API_PORT:-8000} --reload

docker-up:
	docker compose up --build

docker-down:
	docker compose down

data-download:
	python -m nudgeiq.data.cli download

data-ingest:
	python -m nudgeiq.data.cli ingest --fixture

data-validate:
	python -m nudgeiq.data.cli validate --fixture

data-split:
	python -m nudgeiq.data.cli split $${DATASET_VERSION_ID:?set DATASET_VERSION_ID}

data-summary:
	python -m nudgeiq.data.cli summarize --fixture

train-als:
	python -m nudgeiq.recommendation.cli train-als $${DATASET_VERSION_ID:?set DATASET_VERSION_ID}

generate-candidates:
	python -m nudgeiq.retrieval.cli generate-candidates $${DATASET_VERSION_ID:?set DATASET_VERSION_ID} --sources "$${SOURCE_MODELS:?set SOURCE_MODELS}" --budgets "$${CANDIDATE_BUDGETS:?set CANDIDATE_BUDGETS}"

ranking-dataset:
	python -m nudgeiq.ranking.cli build-dataset $${DATASET_VERSION_ID:?set DATASET_VERSION_ID} $${RETRIEVAL_CONFIG_ID:?set RETRIEVAL_CONFIG_ID}

train-ranker:
	python -m nudgeiq.ranking.cli train $${RANKING_DATASET_VERSION:?set RANKING_DATASET_VERSION}

tune-ranker:
	python -m nudgeiq.ranking.cli tune $${RANKING_DATASET_VERSION:?set RANKING_DATASET_VERSION}

evaluate-ranker:
	python -m nudgeiq.ranking.cli evaluate $${MODEL_VERSION:?set MODEL_VERSION} --split validation

uplift-simulate:
	python -m nudgeiq.uplift.cli simulate $${DATASET_VERSION_ID:?set DATASET_VERSION_ID}

uplift-train-two-model:
	python -m nudgeiq.uplift.cli train-two-model $${UPLIFT_DATASET_VERSION:?set UPLIFT_DATASET_VERSION}

uplift-train-transformed:
	python -m nudgeiq.uplift.cli train-transformed-outcome $${UPLIFT_DATASET_VERSION:?set UPLIFT_DATASET_VERSION}

uplift-tune:
	python -m nudgeiq.uplift.cli tune $${UPLIFT_DATASET_VERSION:?set UPLIFT_DATASET_VERSION}

uplift-evaluate:
	python -m nudgeiq.uplift.cli evaluate $${MODEL_VERSION:?set MODEL_VERSION} --split validation

uplift-policy:
	python -m nudgeiq.uplift.cli build-policy $${MODEL_VERSION:?set MODEL_VERSION}

experiment-create:
	python -m nudgeiq.experiments.cli create --config $${EXPERIMENT_CONFIG:?set EXPERIMENT_CONFIG}

experiment-analyze:
	python -m nudgeiq.experiments.cli analyze $${EXPERIMENT_ID:?set EXPERIMENT_ID}

replay-start:
	python -m nudgeiq.replay.cli start $${DATASET_VERSION_ID:?set DATASET_VERSION_ID} $${EXPERIMENT_ID:?set EXPERIMENT_ID}

monitoring-system:
	python -m nudgeiq.monitoring.cli system --window $${WINDOW:-24h}

monitoring-all:
	python -m nudgeiq.monitoring.cli run-all --window $${WINDOW:-24h}

monitoring-delayed:
	python -m nudgeiq.monitoring.cli delayed-quality --window $${WINDOW:-24h}

monitoring-sources:
	python -m nudgeiq.monitoring.cli retrieval-sources --window $${WINDOW:-24h}

monitoring-popularity:
	python -m nudgeiq.monitoring.cli popularity-bands --window $${WINDOW:-24h}

reference-build:
	python -m nudgeiq.monitoring.cli build-reference $${MODEL_VERSION:?set MODEL_VERSION} --source-split $${SOURCE_SPLIT:-train}

retraining-evaluation:
	python -m nudgeiq.pipelines.cli retraining-evaluation retrieval --dataset-version $${DATASET_VERSION_ID:?set DATASET_VERSION_ID} --config configs/retraining-evaluation.json

list-alerts:
	python -m nudgeiq.monitoring.cli list-alerts

load-test:
	locust -f load/locustfile.py --host $${TARGET_HOST:-http://localhost:8000}

frontend-install:
	cd frontend && npm ci

frontend-lint:
	cd frontend && npm run lint

frontend-typecheck:
	cd frontend && npm run typecheck

frontend-test:
	cd frontend && npm test

frontend-build:
	cd frontend && npm run build

frontend-run:
	cd frontend && npm run dev

demo-setup:
	docker compose exec -T api python -m nudgeiq.demo.cli setup

demo-verify:
	docker compose exec -T api python -m nudgeiq.demo.cli verify

demo-reset:
	python -m nudgeiq.demo.cli reset --confirm

demo-run:
	docker compose up -d --build
	docker compose exec -T api python -m nudgeiq.demo.cli setup

verify-demo:
	./scripts/verify-demo.sh

verify-release:
	./scripts/verify-release.sh
