# Milestone 6: synthetic promotion uplift

Milestone 6 models one binary treatment: receipt of a configurable percentage discount (10% by
default). Control means no offer. The outcome is a purchase attributed within 24 hours. Uplift is
the conditional difference between treated and untreated purchase probability; it is not ordinary
purchase propensity.

## Simulation and causal limits

Retailrocket has no randomized promotion exposure, so this milestone creates transparent synthetic
promotion contexts from persisted TRAIN and validation interactions. Treatment is assigned by a
seeded Bernoulli draw with probability 0.5 and never depends on features, propensity, potential
outcomes, or estimated uplift. Context features are computed before the decision timestamp. The
hidden control probability is a stable logistic function of multiple engagement, price, recency,
and relevance terms. The heterogeneous effect combines price sensitivity, cart abandonment,
moderate intent, recommendation relevance, baseline-propensity saturation, and prior purchase.
Probabilities are clipped to safe bounds.

Only the realized potential outcome is written to `uplift.parquet`. `p_control_true`,
`p_treated_true`, `tau_true`, and simulated potential outcomes are isolated in
`hidden-truth.parquet`, with separate checksums. An explicit feature allowlist rejects hidden truth,
treatment, outcomes, costs, revenue, and profit as model inputs. Hidden truth is used only for
diagnostics such as PEHE and is never used for model or policy selection.

These results are synthetic workflow verification. They are not evidence that a promotion causes
real customer behavior.

## Temporal protection and models

Models fit only promotion contexts sourced from persisted TRAIN assignments. Validation is used for
bounded selection; TEST is rejected and remains locked. The initial estimators are separate treated
and control logistic models and a transformed-outcome random forest using the known randomized
assignment probability. A separate propensity model ignores treatment for policy comparison.

The bounded tuner tries four declared configurations and selects by observed-outcome IPW Qini,
then uplift at the top 20%, then deterministic identifiers. Simulation truth does not select models.

## Evaluation and policies

Qini and cumulative gain use inverse-propensity-weighted observed outcomes. Reports include uplift
at 10/20/30%, ATE, deciles, treated/control rates, incremental conversions, and simulation-only
true-effect diagnostics. Small synthetic samples can produce noisy estimates; sample sizes remain
visible.

Expected incremental profit is `uplift × order value × gross margin - predicted treated purchase
probability × order value × discount rate`. Policies include none, all, seeded random, propensity,
uplift, profit, and budget-constrained profit. Logged-policy value uses known randomized assignment
probabilities. The oracle true-uplift policy is simulation diagnostics only and is never deployable.

## Commands

```bash
python -m nudgeiq.uplift.cli simulate DATASET_VERSION
python -m nudgeiq.uplift.cli validate-dataset UPLIFT_DATASET_VERSION
python -m nudgeiq.uplift.cli train-two-model UPLIFT_DATASET_VERSION
python -m nudgeiq.uplift.cli train-transformed-outcome UPLIFT_DATASET_VERSION
python -m nudgeiq.uplift.cli tune UPLIFT_DATASET_VERSION
python -m nudgeiq.uplift.cli evaluate MODEL_VERSION --split validation
python -m nudgeiq.uplift.cli compare MODEL_VERSION
python -m nudgeiq.uplift.cli build-policy MODEL_VERSION
python -m nudgeiq.uplift.cli evaluate-policy POLICY_VERSION
python -m nudgeiq.uplift.cli inspect-context MODEL_VERSION CONTEXT_ID
```

Administrative endpoints are `/uplift-datasets`, `/uplift-models`, model metrics/deciles/curves and
context inspection, plus `/targeting-policies` and policy metrics. They are read-only; there is no
production promotion-decision endpoint and no experiment assignment.

