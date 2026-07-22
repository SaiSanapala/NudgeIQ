# Milestone 4: ALS and unified candidate retrieval

NudgeIQ uses CPU implicit ALS (`implicit`) over a CSR user-item matrix made solely from persisted `TRAIN` assignments. External user and item IDs are sorted before index assignment and written with every artifact, so database primary-key layout is irrelevant. See the [ALS model card](model-card-als.md) for intended use and failure modes.

The default confidence is `alpha × sum(event_weight)` (alpha 20). Weights are view=1, click=2, add-to-cart=4, purchase=8, and rating=1; `remove_from_cart` contributes zero. Optional half-life decay and log scaling are explicit ALS configuration values. Validation and test assignments are rejected by the shared training-event guard before matrix construction or fitting.

ALS artifacts use the existing checksummed local artifact format and add `user_mapping.json`, `item_mapping.json`, `configuration.json`, and matrix statistics to the manifest. The CPU OpenMP runtime is included in the Docker image. Exact bitwise repeatability can still vary across `implicit`/BLAS versions; local defaults use a fixed seed and one thread.

Known users are served from ALS factors. Unknown users do not receive invented factors: they fall back to training-only global popularity. New items do not have ALS factors and remain unavailable to ALS until a future retrain.

Unified retrieval accepts versioned source models from the same dataset version and bounded per-source budgets. It preserves raw score, rank, source model version, and every source that emitted an item. Scores are normalized as reciprocal rank (`1/rank`), because raw ALS, cosine, and popularity scores are not comparable. Candidates are deduplicated by `(user_id, item_id)` and tie-break by normalized-source total, best rank, then item ID. Existing eligibility policy is passed to every source.

Commands:

```bash
python -m nudgeiq.recommendation.cli train-als DATASET_VERSION --configuration '{"factors":64,"iterations":20}'
python -m nudgeiq.retrieval.cli generate-candidates DATASET_VERSION \
  --sources '{"als":"MODEL_VERSION","item_cf":"MODEL_VERSION"}' \
  --budgets '{"als":50,"item_cf":40}'
python -m nudgeiq.retrieval.cli inspect-user RETRIEVAL_CONFIGURATION USER_ID --limit 100
```

Inspection endpoints are `GET /models/{id}/similar-items/{item_id}`, `GET /retrieval-configurations`, `GET /retrieval-configurations/{id}`, and `GET /retrieval-configurations/{id}/candidates/{user_id}`. They are development/admin tools, not production serving.

Candidate recall and source-ablation reports are deliberately not claimed until a retrieval configuration is evaluated against a persisted later split. No benchmark result is included in this repository; synthetic test output is not a production measurement.

## Validation-only tuning and retrieval analysis

`tune-als` accepts a bounded YAML search (an approved explicit list is preferred) and rejects every split except persisted validation. Each trial calls the same persisted-TRAIN loader used by production training; validation is used only for evaluation. Selection is deterministic: validation NDCG@10, Recall@20, user coverage, fewer factors, then the deterministic trial ID. Runtime is reported but cannot decide an otherwise equal trial because wall-clock timing is not reproducible. The test split has no tuning option and is never inspected.

```bash
python -m nudgeiq.recommendation.cli tune-als DATASET_VERSION --config configs/als-tuning.yaml
python -m nudgeiq.retrieval.cli run-ablations DATASET_VERSION \
  --sources '{"als":"...","item_cf":"...","category":"...","popularity":"..."}' \
  --budgets '{"als":50,"item_cf":40,"category":30,"popularity":20}'
```

Tuning artifacts live under `artifacts/tuning/als/`; ablation artifacts live under `artifacts/retrieval/ablations/`. Both contain checksummed manifests, machine-readable results, and a short Markdown summary. Results are also discoverable through the compact `analysis_runs` registry; individual candidates remain outside PostgreSQL.

Retrieval overlap is mean per-user Jaccard overlap: `|A ∩ B| / |A ∪ B|`, averaged over evaluation users. Popularity bands are defined using TRAIN interactions only: head items begin the first 20% of cumulative interaction volume, mid-tail the next 30%, and long-tail the remainder. Small/empty bands carry their sample size and must not be interpreted as stable estimates.

The ablation selector considers Candidate Recall@100, user coverage, fewer sources, then configuration name. It is a validation-stage recommendation for later ranking work—not a claim that more sources always help. Cold users retain fallback behavior; ALS never invents factors for them.
