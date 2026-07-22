# Model card: synthetic promotion uplift estimators

**Intended use:** offline verification of causal uplift data, evaluation, and profit-aware targeting
plumbing for a single percentage discount.

**Training data:** randomized synthetic promotion contexts derived only from persisted TRAIN
assignments. Validation selects configuration. TEST is untouched.

**Algorithms:** two probabilistic logistic outcome models and a transformed-outcome random forest.
The latter uses the known randomized assignment probability. Exact feature order is recorded and
enforced on reload.

**Evaluation:** observed-outcome IPW Qini, cumulative gain, uplift@10/20/30%, ATE, deciles, policy
value, and simulation-only PEHE/true-effect correlation. The primary selection metric is observed
Qini, not hidden truth.

**Strengths:** randomized treatment, deterministic generation, point-in-time feature allowlist,
hidden-truth isolation, reproducible artifacts, and explicit promotion costs.

**Limitations and failure modes:** simulated response functions may not resemble real customers;
small samples create unstable treatment-arm and decile estimates; overlap assumptions must be
validated on real experiments; transformed outcomes have high variance; targeting can amplify
unequal access to discounts. Feature importance and uplift estimates are not causal proof in source
commerce data.

**Product concerns:** do not deploy this policy or describe its results as measured incremental
impact. Real randomized experiments, eligibility/fairness review, legal review, guardrails, and
monitoring are required in a later milestone.
