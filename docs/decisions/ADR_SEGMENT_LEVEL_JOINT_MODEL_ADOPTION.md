# ADR: Segment-level joint-model adoption

Date: 2026-10-05 UTC

## Status

Accepted for production configuration and artifact interpretation.

## Context

`walk_forward_joint_score_predict()` produces five internally coherent outputs for
one segment from one bivariate score distribution: moneyline, spread, total, away
team total, and home team total. The 2026-10-04 bake-off selected joint variants
by individual target. For FG, this persisted joint away/home team-total predictions
beside independently fitted FG moneyline, spread, and total predictions.

That routing retained target-level bake-off gains but discarded the identities that
make the joint model useful. In the reviewed 2026-10-05 artifact, the served FG
cells showed a maximum absolute mismatch of 15.9895 points between the two team
means' sum and the served FG total mean, and 6.4642 points between their difference
and the served FG spread mean. This is a routing issue, not evidence that the joint
distribution implementation is internally incoherent.

## Decision

1. A target that uses a `joint:*` learner is a **target-specific estimator** unless
   all five cells in its segment are persisted from the same joint invocation.
2. A segment may be described as joint/coherent only when its moneyline, spread,
   total, away-team-total, and home-team-total values are supplied together by one
   compatible joint configuration.
3. Partial joint outputs must not be combined with independent outputs under a
   segment-level coherence claim.
4. Until a whole-segment bake-off establishes a benefit and promotion evidence for
   all required cells, FG uses `independent:curated_ridge` for all five targets.
5. The retained 1H and 1Q moneyline joint routes are target-specific only; they do
   not represent a served coherent segment distribution.

## Consequences

- The two FG team-total joint overrides are removed from `PRODUCTION_VARIANTS`.
- Existing artifacts generated before this change remain historical evidence, not
  evidence of the revised configuration. A future audited `weekly-dry-run` is
  required before publishing replacement artifacts.
- The five-cell invariant remains unchanged. This decision adds no market and does
  not alter any promotion, CLV, or staking threshold.

## Verification

- `tests/unit/test_learners_bakeoff.py` proves a single joint invocation prices all
  five cells coherently and that the production FG configuration contains no partial
  joint overrides.
- `docs/audits/MODEL_AND_FEATURE_REVIEW_2026-10-05.md` records the measured
  pre-decision mismatch and its evidence source.