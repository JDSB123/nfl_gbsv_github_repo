# Optional unvalidated targets do not block readiness (2026-11-20)

**Owner decision (2026-11-20, 12:56 PM CST):** stop requiring 1Q totals (`over_1q`) for
the official-pick and staking readiness check. Keep them research only until they validate,
so that FG and 1H are not held up.

## Rule

1. **Segment tiers.** FG and 1H are core segments; 1Q is optional
   (`readiness_strict.OPTIONAL_TARGET_SEGMENTS`).
2. **Unvalidated optional targets don't block.** A required target in an optional segment
   whose served rows are still stub quality is excluded from the stub blocker and reported
   as `excluded_unvalidated_optional_targets`. A stub target in a core segment still blocks.
3. **Excluded is not promoted.** The rows keep their stub `model_quality`, and
   `picks._build_pick_row` turns any stub quality into `DATA_QUALITY_BLOCK` before the edge
   is considered. Excluded targets are never a lean, an official bet or a stake.
4. **Validation brings it back.** When a target passes the stats revalidation
   (`stats_revalidation.json`, read by `stats_card_source.revalidated_targets()`), its rows
   are no longer stub, so it is required again automatically.

The rule is by segment and validation state, not by a per-target exception. With today's
artifacts, the only excluded target is `over_1q`, which failed the 2026-11-19 revalidation
and the 2026-11-19/20 rebuild attempt (`/workspace/q1fix/NOTES.md`): its NLL and Brier are
not better than naive on 2023-25 or 2026.

## Unchanged

- **CLV gate:** `policy.STAKING_CLV_GATE = 0.50`, `staking_allowed`.
- **Unlock rejection:** the `GBSV_NFL_UNLOCK_STAKING` rejection
  (`REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE`).
- **Hard-coded policy:** `staking_policy = "PASS"` in board and picks.
- **Deploy check:** `deployment_validation`'s `PASS` check.
- No staking policy is enabled. The staking draft is not merged.
- **Row and game coverage** is still required for every target, including excluded ones.

## Serving effect

When readiness passes, `/api/nfl/picks` takes the ready path:
- `serving_status=READY` and `ready_semantics=card_published`;
- `staking_ready=false`, `staking_policy=PASS` and `official_bets=[]`;
- `staking_blockers` states that staking is PASS until CLV promotion and the
  sizing/exposure/kill-switch evidence exist.

## Tests

- `tests/unit/test_readiness_optional_targets.py`: the exclusion; a core stub still
  blocks; the segment rule; turning the tier off restores the blocker; `over_1q` is served
  as stub; and an `over_1q` row with a large edge and an unlock request stays
  `DATA_QUALITY_BLOCK`, with 0 leans and 0 official bets.
- `test_readiness_strict.py` and `test_readiness_derived_targets.py` updated.
- `test_function_app.py`: the ready path keeps staking PASS.
