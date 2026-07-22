# Model card: LightGBM LambdaMART ranker

**Intended use.** Offline ordering of a bounded, eligibility-filtered NudgeIQ candidate pool for validation and development inspection. It is not a purchase-probability model, causal model, promotion policy, or online serving endpoint.

**Training data.** Query groups are produced from one dataset version and one retrieval configuration. Historical TRAIN-prefix interactions produce candidates and point-in-time features; strictly later TRAIN events produce ranker labels. Persisted validation is used only for tuning and comparison. Test is locked during Milestone 5.

**Algorithm and configuration.** LightGBM `LGBMRanker` with `lambdarank`, graded labels, real group sizes, CPU execution, fixed random seed, and bounded estimator/tree/regularization settings. The exact feature order, configuration, code/schema versions, retrieval provenance, and library versions are checksummed with the artifact.

**Evaluation.** Validation reports Precision, Recall, NDCG, Hit Rate, MRR, coverage, novelty, popularity, retrieval failure, history segments, long-tail samples, same-pool baseline comparisons, and an oracle bound at K=5/10/20. Diversity is unavailable when metadata is unreliable. Synthetic-fixture results are never a real-data benchmark.

**Strengths.** Learns nonlinear within-query ordering while retaining source scores, ranks, agreement, and fallback provenance. Strict temporal windows and persisted split identity reduce leakage risk. Cold candidates can still come from truthful retrieval fallback.

**Limitations and failure modes.** Quality is bounded by candidate recall. Sparse users, new items, missing metadata, position/selection bias in logged interactions, and tiny groups can degrade learning. A positive future event is association, not proof that a recommendation caused it. Historical source rebuilding is limited to one global TRAIN cutoff in the initial design rather than many rolling contexts.

**Product and ethical concerns.** Popularity and engagement labels may amplify exposure bias, narrow discovery, and favor highly active users or categories. Feature importance is not causal evidence. Do not infer sensitive preferences, use scores as probabilities, or deploy without controlled online evaluation, monitoring, privacy review, and appropriate product safeguards.
