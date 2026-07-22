# Milestone 5: two-stage ranking system

NudgeIQ first retrieves a bounded candidate pool with the validation-selected Milestone 4 configuration, then orders that same pool with LightGBM LambdaMART. Retrieval answers “which items might matter?”; ranking answers “in what order should these already-eligible candidates appear?” No catalog cross join or random off-policy catalog negatives are introduced.

## Temporal construction and test protection

The persisted `TRAIN` timeline is subdivided at a global, deterministic timestamp boundary. Tied timestamps stay on one side. Retrieval sources are rebuilt from the earlier TRAIN prefix, features use only events at or before that cutoff, and labels use strictly later events through the end of TRAIN (or an explicit horizon). This provides one exact historical context per eligible user without pretending that a full-TRAIN model existed earlier.

Validation contexts use retrieval models fitted on all persisted TRAIN assignments; their outcomes come only from persisted validation. Tuning accepts validation only. The dataset builder and tuning CLI expose no test option, and the test split is not read or evaluated during selection. A later, explicitly locked final evaluation may add that gate; Milestone 5 does not.

The default label window runs to the end of its temporal split because Retailrocket histories are sparse. `label_horizon_hours` can impose a shorter future window. The cutoff is exclusive for labels: `feature_cutoff < label_timestamp <= label_window_end`. The same event cannot be both a feature and its own label.

## Groups, labels, and negatives

Each query group is one user at one prediction timestamp. Candidate IDs are unique within the group, rows are contiguous and deterministic, group sizes sum to row count, and groups cannot mix users or splits. Every retrieved candidate is retained as an example; zero-label candidates are not sampled by default.

Engagement relevance grades purchase=4, add-to-cart=3, click=1, rating=1, and view/no later interaction=0. Purchase-focused relevance grades purchase=4 and every other event=0. Multiple future events use their maximum grade. Groups without a recovered positive remain in the artifact and are reported separately, so retrieval failures are not hidden as ranking exclusions.

## Point-in-time features

`src/nudgeiq/ranking/registry.py` is the authoritative feature registry. Each entry records its entity level, source, calculation, null policy, version, leakage risk, online availability, and initial-ranker use. The initial numeric feature set contains:

- user history counts, category breadth, recency, and cold indicator;
- item interaction/click/cart/purchase counts and popularity share;
- user-item history, purchase indicator, recency, and category affinity;
- per-source raw score, rank, reciprocal-rank score, and retrieval indicator;
- number of sources, best rank, aggregate reciprocal rank, source agreement, and fallback;
- UTC prediction hour and weekday.

Every aggregation receives an explicit cutoff and rejects later events. Full-dataset popularity, CTR, conversion, or affinity is never reused historically. Price, device, page, session, and reliable brand/category diversity are unavailable in the current normalized fixture and are not fabricated.

Feature order is part of the dataset and model manifests. Load and prediction reject a missing, reordered, or incompatible feature vector. Ranking scores are relative ordering scores—not purchase probabilities.

## Training, tuning, and evaluation

LambdaMART uses the `lambdarank` objective, CPU execution, fixed seed, one worker, and real query group sizes. Configuration bounds cover estimators, learning rate, leaves/depth, child samples, feature/bagging fractions, and regularization. Tuning accepts 1–12 approved configurations and selects by validation NDCG@10, Recall@20, MRR@20, smaller leaf count, then deterministic trial ID. Test metrics cannot influence selection.

Evaluation compares LambdaMART with raw candidate/reciprocal-rank order and ALS-, item-CF-, popularity-, and category-only order over identical candidate groups. At K=5, 10, and 20 it reports Precision, Recall, graded NDCG, Hit Rate, MRR, catalog/user coverage, novelty, and average recommendation popularity. It also records candidate recall before ranking, groups with no recovered positive, fewer-than-K groups, an oracle upper bound, cold/low-history/warm segments, popularity-band sample sizes/recall/exposure, score distributions, feature missingness/distributions, and gain/split feature importance. Diversity is marked unavailable with a reason when category metadata is insufficient.

Feature importance describes model use, not causality. No score calibration or causal interpretation is implemented.

## Artifacts, registry, and failure behavior

Ranking dataset directories contain `ranking.parquet`, `feature-registry.json`, `summary.json`, and `manifest.json`. Ranker directories contain checksummed pickle state, LightGBM text model, feature order, configuration, and manifest. Tuning and evaluation reports are versioned under `artifacts/ranking/`. Generated artifacts are Git-ignored.

`ranking_dataset_versions` stores summary metadata and artifact references only. LambdaMART uses the existing `model_versions` lifecycle: pending, running, then completed only after checksum verification, reload, and exact prediction reproduction. Failed writes remain failed. Aggregate metrics use `evaluation_results`; ranking rows and individual recommendations are not stored in PostgreSQL.

Synthetic fixture outputs validate function, not quality or production performance. No real-dataset metric is included unless measured. Learning-to-rank is offline inspection only; promotion modeling, experiments, replay, and production serving remain out of scope.
