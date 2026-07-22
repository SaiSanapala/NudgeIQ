.PHONY: install format lint typecheck test migrate run docker-up docker-down data-download data-ingest data-validate data-split data-summary train-als generate-candidates ranking-dataset train-ranker tune-ranker evaluate-ranker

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
