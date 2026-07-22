.PHONY: install format lint typecheck test migrate run docker-up docker-down data-download data-ingest data-validate data-split data-summary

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
