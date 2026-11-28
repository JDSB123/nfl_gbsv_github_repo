# ADR: Forward-CLV validation activates regression serving (LEAN eligibility)

Date: 2026-10-09 UTC

## Status
ACCEPTED, 2026-10-09 UTC. Additive serving change. As of acceptance **zero**
regression cells qualify (no cell passes the forward-CLV gate), so this change
promotes **nothing** today; it removes a dead-code gap so the engine can activate
the moment a cell genuinely earns it.

## Context
Two layers decide whether a regression cell (spread / total / team-total) becomes
an actionable research LEAN:

1. **Promotion (pipeline):** `src/gbsv_nfl/cli.py::_apply_clv_gate` already upgrades
   a regression target's `model_quality` to `candidate_v4_forward_clv_gate`
   (`CLV_CANDIDATE_QUALITY`) when it passes the pre-registered forward
   closing-line-value gate (ADR_CLV_BENCHMARK_METHODOLOGY, Option B): mean signed
   CLV lower-95 BCa bound > 0 AND beat-close-rate ≥ 0.50 over ≥ 200 forward
   same-book two-sided games.

2. **Serving (pick card):** `src/gbsv_nfl/evaluation/picks.py::_score_row` Gate 2
   previously blocked **every** regression cell with an edge, unconditionally,
   with reason *"regression model lacks market-relative validation; research lean
   disabled"* — even a cell promoted via the forward-CLV gate.

Consequence: the forward-CLV promotion was **dead code on the serving side**. A
regression cell could pass the economically meaningful validation bar and still be
blocked from ever surfacing as a LEAN.

Verified on the 2026-10-08 retrain: no target passes the forward-CLV gate
(best `home_win` lower-95 = +0.0006 but beat-rate only 0.174; every regression
cell fails on CLV lower-bound and/or beat-rate, several on the ≥200-game minimum).

## Decision
In `_score_row`, treat a regression cell as market-relative validated **iff** its
`model_quality == CLV_CANDIDATE_QUALITY` (i.e. promoted via the forward-CLV gate).
Such a cell with edge ≥ `MIN_TRACKING_EDGE` emits a `LEAN`
("forward-CLV-validated model edge; staking policy remains PASS"). Every other
regression cell (stub, or `candidate_v2_ridgecv_market_anchor` that only beats a
training-mean baseline) stays blocked exactly as before.

Rationale: beating a training-mean baseline is **not** proof of beating the
sportsbook. Only the forward-CLV gate measures a real closing-line edge, so only
it unlocks serving. Thresholds are pre-registered and unchanged; nothing here
tunes a gate to make a cell pass.

Staking policy remains `PASS`. A LEAN is research/tracking only and does not emit
a stake; the staking override still requires separate CLV + risk-policy evidence.

## Consequences
- Promotes nothing today (no cell passes the gate) — behavior is unchanged in
  practice, confirmed by tests and the live card (`validated_actionable_count = 0`).
- When a cell eventually clears the forward-CLV gate, it becomes an actionable
  research LEAN automatically, with an auditable reason.
- Additive and reversible: revert the `clv_validated` branch in `_score_row` to
  restore the prior unconditional block.

## Related serving-side surfacing
Same change set adds an additive, read-only `model_projection` block to the pick
card (`_model_projection`) that renders the engine's per-cell projections in plain
English and labels each `ACTIONABLE` (forward-CLV validated) or `RESEARCH_ONLY`.
It never reconciles independent models into a single scoreboard (see
ADR_SEGMENT_LEVEL_JOINT_MODEL_ADOPTION) and never emits a stake.
