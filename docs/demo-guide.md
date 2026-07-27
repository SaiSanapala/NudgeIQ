# Deterministic demo guide

## Start and seed

```sh
docker compose up -d --build
make demo-setup
make verify-demo
```

Open `http://localhost:3000`. The setup uses real NudgeIQ workflows against the deterministic
synthetic fixture: ingestion, persisted temporal splits, popularity and sparse ALS training,
retrieval configuration, LambdaMART ranking, simulated uplift, profit-aware policy, active
experiment, recommendation serving, replay, monitoring, a pipeline record, and a draft shadow
deployment. Reruns resolve deterministic versions and do not silently overwrite artifacts.

Use `/recommendations` to select a seeded persona or enter a user ID. Request recommendations,
expand provenance, and submit linked outcome events. Use the remaining sections to trace the same
records through experiments, monitoring, replay, and lifecycle state.

`make demo-reset` is deliberately restricted to `NUDGEIQ_DEMO_MODE=true`, explicit confirmation,
and a dedicated database whose name ends in `_demo`. This prevents accidental deletion of a
development registry.

All causal values are simulation evidence. Replay is observational. Local measurements are not
production capacity certification.
