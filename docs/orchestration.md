# Prefect and MLflow operations

Prefect 3 orchestrates the existing version-explicit CLIs; it does not replace their validation,
idempotency, registry lifecycle, or checksummed artifacts. Fifteen flows cover ingestion,
splitting, baseline and ALS training, retrieval evaluation, ranking data/training, uplift
simulation/training, policy construction, experiment analysis, monitoring, drift, retraining
evaluation, and shadow evaluation. CLI tasks have a two-hour timeout and zero automatic retries:
database-writing commands are not blindly replayed. The underlying commands remain safe to rerun.

The example schedules in `src/nudgeiq/pipelines/schedules.py` cover hourly system/data-quality,
daily feature/recommendation/experiment checks, weekly uplift-policy checks, and weekly candidate
evaluation. Every schedule is disabled by default. Start the `nudgeiq-local` process worker and
deliberately create/serve deployments before enabling any schedule.

MLflow is non-authoritative metadata linkage. NudgeIQ logs dataset/feature/configuration params,
validation metrics, code/model identifiers, and the authoritative NudgeIQ manifest. Selected
versions may receive `candidate`, `shadow`, `champion`, or `archived` aliases. PostgreSQL model
metadata and the checksummed local artifact remain the application source of truth; MLflow state
alone cannot activate a model. MLflow outages return a recorded warning and do not invalidate a
locally completed artifact.

`retraining_evaluation_flow(model_family, source_dataset_version, incumbent_model_version,
configuration)` is the top-level candidate lifecycle. The current production implementation is
deliberately limited to the retrieval family with a popularity candidate. It resolves the
explicit/latest persisted dataset, records data-quality evidence, verifies persisted TRAIN and
validation assignments, fits through the TRAIN-only loader, verifies the artifact, logs MLflow
candidate metadata when available, evaluates candidate and incumbent on the same validation
definition, runs promotion gates, and writes a checksummed report. It never reads TEST and never
activates automatically; named approval remains separate. Unsupported families fail explicitly.

Docker Compose runs PostgreSQL on host port 5433 (container port 5432), Prefect Server on port
4200, a process worker, and MLflow on host port 5001
(container port 5000, configurable with `NUDGEIQ_MLFLOW_PORT`).
Prefect uses its named local state volume. MLflow uses PostgreSQL metadata and a named local
artifact volume. MLflow uses a separate `mlflow` database in the same PostgreSQL service so its
tables cannot collide with NudgeIQ's experiment tables; no MinIO or Kubernetes is introduced.
