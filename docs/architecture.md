# Architecture

NudgeIQ is a two-stage decision system with PostgreSQL as the application authority.

```text
React dashboard → FastAPI → sticky experiment assignment
                            → sparse multi-source candidate retrieval
                            → point-in-time feature vector
                            → LambdaMART ordering
                            → synthetic uplift / profit-aware offer policy
                            → requests, impressions, decisions, events, attribution

PostgreSQL ← registries, lifecycle and evidence
Redis      ← bounded operational cache
Artifacts  ← checksummed models and reports
Prefect    ← retraining/monitoring orchestration
MLflow     ← linked tracking metadata (not application authority)
```

Offline data is validated, normalized, temporally split, and versioned. Retrieval models fit
persisted TRAIN assignments; tuning and selection use validation; routine workflows keep TEST
locked. Online requests preserve retrieval, ranker, uplift, policy, experiment, and source
provenance. Background evidence persistence and shadow failures cannot replace the active result.

The dashboard is an observability and demonstration client, not part of the core API dependency
chain. Nginx serves its static bundle and proxies `/api` while FastAPI remains directly available.
