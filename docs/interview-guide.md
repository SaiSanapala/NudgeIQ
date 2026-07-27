# Interview and portfolio guide

## Résumé bullets

Concise:

- Built NudgeIQ, a versioned two-stage e-commerce recommender with sparse retrieval, LambdaMART
  ranking, controlled experiments, and an observable FastAPI/React demo.
- Implemented leakage-safe temporal data pipelines, checksummed ML artifacts, synthetic uplift
  targeting, deterministic replay, monitoring, and manual promotion controls.

Technical:

- Developed train-only popularity, item-CF, and implicit ALS retrieval with source provenance,
  reciprocal-rank fusion, temporal validation, long-tail analysis, and reproducible local artifacts.
- Built point-in-time ranking datasets and grouped LightGBM LambdaMART training with feature-order
  validation, same-candidate-pool evaluation, segmented metrics, and TEST-set protection.
- Integrated PostgreSQL-authoritative model/experiment registries with Redis, Prefect, MLflow,
  Prometheus metrics, drift references, shadow execution, rollback checks, and Docker verification.

Recruiter-friendly:

- Designed an end-to-end personalization platform that explains both what it recommends and why.
- Turned complex ML workflows into an accessible dashboard with clear evidence and failure states.
- Built a reproducible portfolio system spanning data engineering, machine learning, APIs, testing,
  experimentation, observability, and release operations.

## Project summaries

25 words:

> NudgeIQ is a reproducible e-commerce personalization platform combining two-stage recommendations,
> synthetic promotion uplift, controlled experiments, replay, monitoring, and an explainable
> operations dashboard.

50 words:

> NudgeIQ demonstrates a production-style personalization lifecycle: temporal data validation,
> sparse retrieval, LambdaMART ranking, synthetic uplift targeting, sticky experiments, event
> attribution, deterministic replay, and monitored model promotion. A FastAPI backend and React
> dashboard expose complete version provenance while clearly separating synthetic, replay, offline,
> and live-local evidence.

100 words:

> NudgeIQ is an e-commerce personalization reference platform built to make machine-learning
> decisions reproducible and inspectable. PostgreSQL-backed temporal splits protect training,
> sparse popularity, item-CF, and ALS models generate candidates, and LightGBM LambdaMART orders a
> bounded pool using point-in-time features. A transparent randomized simulation demonstrates
> uplift and profit-aware promotion policies without claiming real causal impact. Sticky controlled
> experiments persist recommendations, impressions, outcomes, and attribution; replay remains
> explicitly observational. Prefect, MLflow, monitoring, drift profiles, alerts, shadow execution,
> and manual promotion controls cover operations. The React dashboard traces every model,
> configuration, source, score, fallback, and evidence boundary.

## Spoken explanations

30 seconds: NudgeIQ is a two-stage recommendation and experimentation platform. Sparse models
retrieve candidates, LambdaMART ranks them, and a separately labeled synthetic uplift model
demonstrates when an offer might change behavior. Every decision is versioned, persisted, monitored,
and inspectable through FastAPI and React.

60 seconds: Start with normalized interactions and leakage-safe temporal splits. Popularity,
item-CF, and ALS train only on persisted TRAIN assignments and feed a provenance-preserving
retriever. A point-in-time LambdaMART model ranks that candidate pool. Since the source lacks
randomized promotion data, NudgeIQ uses a transparent treatment simulation for uplift and
profit-aware policy evaluation, never as a real causal claim. Deterministic assignments, linked
events, attribution, replay, monitoring, shadow execution, Prefect, and MLflow complete the
lifecycle. The dashboard makes the versions, evidence source, and failure states visible.

Two minutes: explain the same flow in four boundaries—data correctness, candidate retrieval,
ranking/policy decisions, and operational evidence. Emphasize PostgreSQL authority, checksummed
artifacts, validation-only selection, TEST protection, source provenance, point-in-time features,
randomized synthetic treatment, sticky assignment, idempotent events, observational replay, and
manual promotion. Close with limitations: no production traffic/capacity certification, real
promotion outcomes, enterprise identity layer, Kafka, Kubernetes, or adaptive allocation.

## Interview questions

1. **How is temporal leakage prevented?** Production training joins interactions to persisted TRAIN
   assignments; historical features accept a cutoff; validation selects configurations; TEST is
   excluded from routine selection.
2. **Why two stages?** Sparse retrieval obtains high-recall bounded candidates efficiently, then a
   supervised ranker spends richer features only on that pool.
3. **Why not compare raw source scores?** Their scales differ, so retrieval retains raw scores for
   provenance and combines source rank with reciprocal-rank normalization.
4. **How are cold users handled?** Personalized sources fail truthfully and deterministic
   popularity fallback serves eligible catalog items.
5. **Is uplift real causal evidence?** No. Treatment is randomized in a transparent simulation; it
   verifies causal machinery but cannot establish real-world promotion impact.
6. **Why is PostgreSQL authoritative over MLflow?** Application lifecycle, artifact validity, and
   activation need transactional consistency. MLflow is linked tracking metadata.
7. **What does replay prove?** Determinism and operational behavior on historical events—not the
   causal effect of recommendations.
8. **How do failed shadows affect users?** They are best-effort background comparisons. Active
   output alone is visible and attributable.
9. **What would you productionize next?** Identity/authorization, managed secrets, distributed
   serving and artifact storage, real randomized promotion data, capacity tests, and SLOs—only after
   validating the use case and risk controls.
