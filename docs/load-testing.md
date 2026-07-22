# Load and resilience testing

`load/locustfile.py` exercises recommendations, idempotent event retries, experiment results when
an ID is configured, and low-frequency monitoring/readiness requests. Use only a controlled
environment with a known active experiment and synthetic fixture identifiers.

```bash
NUDGEIQ_POSTGRES_HOST=localhost NUDGEIQ_POSTGRES_PORT=5433 \
  NUDGEIQ_POSTGRES_PASSWORD=nudgeiq_dev_only \
  .venv/bin/python scripts/setup_synthetic_load.py

# Cold artifact-load phase after an API restart.
NUDGEIQ_LOAD_USER_ID=1 NUDGEIQ_LOAD_SECOND_USER_ID=2 NUDGEIQ_LOAD_ITEM_ID=1 \
  NUDGEIQ_LOAD_EXPERIMENT_ID=m8-sustained-load-synthetic \
  .venv/bin/locust -f load/locustfile.py --headless -u 10 -r 2 -t 30s \
  --host http://localhost:8000 --csv artifacts/load/m8-cold/results --only-summary

# Warm sustained phase (the checked-in configuration requires 180 seconds).
NUDGEIQ_LOAD_USER_ID=1 NUDGEIQ_LOAD_SECOND_USER_ID=2 NUDGEIQ_LOAD_ITEM_ID=1 \
  NUDGEIQ_LOAD_EXPERIMENT_ID=m8-sustained-load-synthetic \
  .venv/bin/locust -f load/locustfile.py --headless -u 10 -r 2 -t 180s \
  --host http://localhost:8000 --csv artifacts/load/m8-sustained/results --only-summary
```

Run once after clearing/restarting the application for cold artifact load and again without a
restart for warm cache behavior. Evaluate the aggregate CSV with `parse_locust_stats` and
`evaluate_load_acceptance`; the result is local evidence and always marks
`capacity_certification=false`. Report RPS, P50/P95/P99, error rate, process memory, PostgreSQL
connection observations, database/artifact growth, and unavailable metrics honestly. Known and unknown user IDs are
mixed deliberately. Corruption tests must use a copied artifact and never a registered production
artifact.

Expected resilience is: PostgreSQL loss makes readiness fail; Redis loss is degraded when
PostgreSQL remains authoritative; Prefect/MLflow loss does not take serving down; shadow failure
is isolated; monitoring/alert persistence failures are logged and leave serving untouched; corrupt
active artifacts return a clear serving error; stalled replay is alerted but not auto-cancelled.
