# Milestone 3 baseline recommenders

All recommenders fit only `split_name=train` events for a selected dataset version. Validation and test events are future outcomes only. Default weights: view=1, click=2, add-to-cart=4, purchase=8, rating=1. Time-decayed popularity uses `2^(-age_days/half_life_days)`.

Implemented models: weighted popularity, category popularity with global fallback, and sparse item-to-item cosine CF. The default eligibility policy excludes inactive items and prior purchases. Purchase-focused relevance uses purchases; engagement-focused relevance uses clicks, carts, and purchases.

The synthetic fixture is for correctness checks only. No full Retailrocket model was trained, so no real performance or runtime is claimed.

Production training reads only persisted PostgreSQL `train` assignments for one explicit dataset version. Registry records move through pending, running, and either completed or failed; completion occurs only after manifest and model checksums are verified. Evaluation requires an explicit validation or test split and an explicit eligibility policy. Results use K=5, 10, and 20 and are separated into warm (at or above the configurable history threshold), low-history (one to threshold-minus-one interactions), and cold (no training history) cohorts. Missing category metadata makes diversity unavailable rather than assigning a fabricated value.

## Model cards

### Popularity

Cold-start-safe global fallback; explainable but head-item biased. It can create popularity feedback loops.

### Category popularity

Uses only training-period category affinity with global backfill. It is interpretable but depends on category completeness and can over-specialize.

### Item-to-item CF

Uses sparse co-interactions and blockwise cosine similarity with bounded neighbor retention. Users without usable history receive the training-only global-popularity fallback; sparse/long-tail items may still lack useful neighbors.
