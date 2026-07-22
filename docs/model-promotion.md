# Model promotion, shadowing, and rollback

Promotion evaluation is validation-only. `configs/promotion-gates.json` supplies environment-
specific retrieval, ranking, uplift, and policy gates. Artifact checksum failure, TEST use, or
hidden synthetic-truth contamination is a hard rejection. Missing evidence produces
`insufficient_data`; it never becomes an automatic pass.

Gate results persist candidate/incumbent metrics, thresholds, failures, warnings, and a checksummed
comparison artifact. A `promote` result is only a recommendation. Activation requires an explicit
named approver through the CLI or API, re-verifies the artifact, records the approval, and links
the version to MLflow when available. Rejected and partial evidence cannot be approved.

```bash
python -m nudgeiq.pipelines.cli evaluate-promotion CANDIDATE INCUMBENT \
  --model-type ranking --candidate-metrics candidate.json --incumbent-metrics incumbent.json
python -m nudgeiq.pipelines.cli approve-promotion DECISION_ID --approved-by operator
python -m nudgeiq.pipelines.cli reject-promotion DECISION_ID --approved-by operator
python -m nudgeiq.pipelines.cli rollback DECISION_ID --approved-by operator
python -m nudgeiq.pipelines.cli shadow ACTIVE SHADOW --active-items a,b --shadow-items a,c
```

Shadow output is never shown and shadow failures do not change the active response. An active
shadow deployment deterministically samples eligible live recommendation requests, records the
active result first, and executes configured shadow retrieval in an isolated bounded background
task. Request/deployment idempotency prevents duplicate runs. Records contain candidate and top-K
overlap, rank correlation, active/shadow latency, fallback disagreement, completion/error/timeout
state, provenance, and checksummed artifacts. Lifecycle is draft, active, paused, completed, or
cancelled; configuration is not editable after activation. Shadow predictions cannot establish
online conversion lift.

Rollback validates the prior incumbent artifact, creates an immutable approved rollback decision,
and preserves both versions. NudgeIQ serving configurations remain explicit/versioned; operators
must update the controlled application/experiment reference and verify `/ready` and a known-user
recommendation. No version is deleted.

Gate results support `promote`, `reject`, `shadow_only`, `manual_review`, and
`insufficient_data`. Shadow-only may create a draft deployment but never activates it. Rollback now
verifies the artifact, PostgreSQL, MLflow alias, and a smoke inference before recording readiness.
