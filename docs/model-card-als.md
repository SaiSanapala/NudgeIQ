# Model card: implicit ALS

**Intended use.** Offline candidate generation for users with persisted training history; it is not a final ranker or production-serving endpoint.

**Training data and algorithm.** CPU `implicit` alternating least squares trains only from persisted `TRAIN` interaction assignments. The CSR confidence matrix aggregates weighted implicit interactions (view 1, click 2, cart 4, purchase 8, rating 1) and uses `alpha × strength` by default. Default local configuration is factors 64, regularization 0.05, 20 iterations, alpha 20, fixed seed, and one ALS thread.

**Strengths.** Learns collaborative item/user representations without a dense user-item matrix and can retrieve relevant catalog candidates for known users.

**Limitations and failure modes.** It cannot personalize unknown users or retrieve new items without retraining; those users fall back to training-only popularity in the unified retrieval layer. Factor quality depends on sparse historical behavior and can amplify existing exposure concentration. Results may vary across BLAS/implicit versions despite fixed mappings and random seed.

**Evaluation and concerns.** Evaluate with only later persisted validation/test assignments and record the eligibility policy. Inspect cold-user, long-tail, and catalog-coverage results rather than relying solely on aggregate ranking metrics. Do not infer user preferences or suitability for sensitive categories from this model alone.
