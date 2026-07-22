# Operational runbooks

All commands assume the repository root. Preserve artifacts and database audit history.

| Incident | Symptoms / likely causes | Diagnose | Immediate mitigation and rollback | Verify / prevent |
|---|---|---|---|---|
| API not ready | `/ready` 503; DB/Redis/artifact unavailable | `curl -i localhost:8000/ready`; `docker compose ps`; API logs | Restore required dependency; do not bypass checksum checks | `/health`, `/ready`, known-user request; alert on readiness failures |
| PostgreSQL unavailable | readiness DB failure, request 5xx | `pg_isready`; PostgreSQL logs and connections | Stop writes, restore DB, fail over only by approved procedure | `SELECT 1`, migration head, serving smoke test; backups and pool limits |
| Redis unavailable | degraded cache, more misses | `redis-cli ping`; cache counters | Continue through PostgreSQL authority; restart Redis | readiness detail and hit/miss recovery; persistence and memory policy |
| Corrupt model artifact | checksum/load errors | model registry path; verify manifest/checksums | Quarantine copy, rollback to last verified model | load prior artifact and known-user output; immutable storage |
| High recommendation latency | P95/P99 and DB/artifact latency rise | `/metrics`, request logs, pool/load state | reduce traffic, restore cache, rollback slow candidate | latency recovers at target load; promotion latency gate |
| Empty recommendations | empty rate alert | eligibility, catalog, model logs, artifact versions | use verified popularity fallback; rollback bad config | warm/cold known users; coverage gate |
| Feature drift | PSI/JSD warning/critical | checksummed drift report and samples | investigate source/schema; do not auto-promote/retrain once | repeated windows and delayed quality; version reference data |
| Ranking degradation | delayed NDCG/Recall or segment regression | validation/replay report, candidate recall | shadow candidate; rollback explicitly | same-pool baseline and segment gates |
| Uplift policy degradation | Qini/policy value/cost alerts | randomized/simulated provenance, policy report | pause offers or use no-offer policy | budget/cost and hidden-truth checks; never infer causality observationally |
| Experiment SRM | allocation mismatch | experiment SRM endpoint, assignment/exposure counts | pause experiment; inspect eligibility and logging | new versioned analysis after fix; deterministic assignments |
| Replay stalled | running without checkpoint progress | replay status/checkpoint/logs | inspect failure; resume idempotently; do not auto-cancel | checkpoint advances and duplicate prevention holds |
| Failed Prefect flow | failed flow/task state | Prefect UI/logs, `pipeline_runs` | fix root cause; rerun only idempotent explicit-version command | artifacts and registry not marked complete on failure |
| MLflow unavailable | tracking warning, local artifact succeeds | `curl localhost:5000/health`; MLflow logs | retain local authoritative artifact; retry metadata link later | linked run/model IDs; MLflow never activates alone |
| Candidate promotion | gate recommendation awaiting approval | decision report, checksums, validation provenance | approve only with named operator; shadow first when uncertain | MLflow link, registry audit, readiness and smoke test |
| Model rollback | quality/latency/artifact regression | prior approvals and artifact validation | run controlled rollback; update explicit application reference; never delete failed version | readiness, known-user output, metrics, immutable audit |
| Shadow failure or timeout | active response succeeds while shadow run is failed/timed out | shadow deployment metrics, run error, artifact checksum | pause the shadow deployment; never alter active serving | active request remains healthy; investigate candidate and timeout budget |
| Drift-reference rotation failure | candidate profile corrupt, incompatible, or insufficient | reference-profile manifest, schema, sample, active profile ID | reject/archive the candidate; keep the existing active reference | active reference is unchanged and checksummed; retry only after correction |
| Retraining-flow failure | pipeline stage failed or artifact verification stopped | `pipeline_runs`, Prefect state, candidate manifest, MLflow warning | leave incumbent active; correct the failed stage; rerun the same explicit configuration safely | no automatic activation, report checksum valid, validation-only comparison completed |
| Registry inconsistency | stale alias or missing checksum linkage | `python -m nudgeiq.pipelines.registry_cli` | review first; clean only positively identified test records with explicit confirmation | champion/candidate resolve to healthy PostgreSQL artifacts |
| Shadow storage growth | artifact count/bytes exceed retention | `python -m nudgeiq.shadow.cli cleanup --dry-run` | review protected pending/investigation rows, then run cleanup | retained bytes/count meet configured bounds |
| Suppressed alert | condition continues during operator suppression | alert evidence and expiration | unsuppress when the operator exception ends | delivery resumes or recovery resolves the alert |
