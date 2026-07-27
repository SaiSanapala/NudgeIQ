#!/bin/sh
set -eu

node_major="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$node_major" -ne 20 ]; then
  echo "Node 20 is required; found $(node --version)" >&2
  exit 1
fi

ruff format --check src tests
ruff check src tests
mypy src tests
pytest --cov=src/nudgeiq --cov-fail-under=80

(cd frontend && npm ci && npm run lint && npm run typecheck && npm test && npm run build)
docker compose config --quiet
alembic current
./scripts/verify-demo.sh
git diff --check

if git ls-files artifacts data/raw data/processed frontend/node_modules frontend/dist | grep .; then
  echo "generated artifacts are tracked" >&2
  exit 1
fi

echo "release verification passed"
