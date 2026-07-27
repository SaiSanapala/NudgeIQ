# Data and claims

Retailrocket supplies anonymized views, carts, purchases, timestamps, and limited item metadata.
It does not supply randomized promotion treatment. NudgeIQ therefore labels promotion/uplift
results as synthetic simulation evidence and isolates hidden treatment truth from model features.

Evidence labels:

- **synthetic fixture** — deterministic functional verification;
- **offline validation** — temporal validation results, not online performance;
- **replay-derived** — deterministic observational re-execution, not causal evidence;
- **live local** — behavior measured on the developer stack;
- **unavailable / insufficient data** — a result was not supported and is not synthesized.

No customer, revenue, production traffic, business-impact, or real causal-lift claim is made.
Ranking scores are not purchase probabilities. Routine model selection does not access TEST.
