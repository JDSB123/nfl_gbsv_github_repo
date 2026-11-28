# ADR: Pre-event model artifact compatibility

Date: 2026-10-05 UTC

## Status

Accepted.

## Context

A model artifact can remain structurally valid while having been produced before a
point-in-time eligibility remediation or with an earlier production variant. In
particular, the local 2026-10-05 pipeline artifact predates the quarantine of
schedule-derived QB, coach, and referee fields and does not identify the policy
or target-specific model variant that produced its rows.

Serving a numerical probability or distribution from such an artifact as though
it were produced by current code would make an unsupported pre-event claim.
Checking only for known unsafe column names is insufficient: a future policy
change can alter eligibility even if the old row contains no presently-known
unsafe field.

## Decision

1. `MODEL_INPUT_POLICY_VERSION` is the authoritative version of pre-event input
   eligibility semantics.
2. Every prediction row must declare both `model_input_policy_version` and
   `model_variant`.
3. `model_quality.json` records the same policy version per target and at the
   top level; `pipeline_run.json` records it with the full production-variant
   map.
4. Serving permits a prediction only when its policy version exactly matches the
   active policy and its model variant matches the active route for its target.
   Otherwise it emits an explicit `DATA_QUALITY_BLOCK`.
5. Public diagnostics retain compatibility metadata and the block reason but
   redact model probabilities, score distributions, and artifact-line values
   from an incompatible artifact.
6. The pre-remediation 1H/1Q joint-moneyline routing is withdrawn. All 15
   targets use `independent:curated_ridge` until a policy-versioned bake-off
   supplies replacement target-specific evidence.

## Consequences

- Legacy artifacts are auditable but not usable as current model evidence.
- The 15-cell response invariant remains intact: an incompatible cell is
  represented explicitly rather than omitted or substituted.
- No source, quote, weather, or injury data is fabricated to create a compatible
  replacement artifact.
- A fresh audited pipeline run is required before the dashboard can expose
  current compatible model estimates again. It must not reuse old selection
  evidence after a policy change.
- Re-adopting a full-feature or joint route requires a recorded bake-off under
  the active policy version and the existing promotion gates; this ADR does not
  weaken CLV, calibration, or staking rules.

## Verification

- Unit tests cover policy-version stamping, stale-artifact blocks,
  variant-mismatch blocks, unsafe-column blocks, diagnostics redaction, and
  pipeline-manifest metadata.
- The reproducible focused command is:
  `uv run python -m pytest --no-cov tests/unit/test_models.py tests/unit/test_learners_bakeoff.py tests/unit/test_picks.py tests/unit/test_cli.py`
