#!/bin/sh
set -eu

API_URL="${NUDGEIQ_API_URL:-http://localhost:8000}"
FRONTEND_URL="${NUDGEIQ_FRONTEND_URL:-http://localhost:3000}"

docker compose exec -T api python -m nudgeiq.demo.cli verify
python3 - "$API_URL" "$FRONTEND_URL" <<'PY'
import json
import sys
from urllib.request import urlopen

api, frontend = sys.argv[1:]
for url in (
    f"{api}/health",
    f"{api}/ready",
    f"{api}/version",
    f"{api}/dashboard/overview",
    f"{frontend}/healthz",
):
    with urlopen(url, timeout=10) as response:
        if response.status != 200:
            raise SystemExit(f"{url} returned {response.status}")
        if url.endswith(("/health", "/ready", "/version", "/overview")):
            json.load(response)
print("demo verification passed")
PY
