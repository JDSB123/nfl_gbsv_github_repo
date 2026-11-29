# ADR: Model-skill benchmark — closing line vs opening-line CLV

Date: 2026-10-01 UTC

## Status
ACCEPTED — Option B, 2026-10-04 UTC. Implemented exactly as pre-registered
(see "Implementation record"). The closing-line gate is unchanged; the CLV path
is an additive OR-path. As of acceptance **zero** targets qualify via CLV.

## Context
Classification promotion (`promote_classification_quality` in
`src/gbsv_nfl/models/quality.py`) gates on `skill_vs_market > 0`, where the
market baseline is `market_home_prob_novig`. In
`src/gbsv_nfl/models/baseline.py::_merge_market_anchors` that field resolves to a
live consensus pre-kickoff quote when present, otherwise the nflverse schedule
**closing** moneyline (tagged `schedule_close`).

Historical seasons (2022–2025) have no live captures, so ~99% of training rows
(1371/1379 `home_win`) are benchmarked against the **closing** line — the
sharpest, most efficient price available. Measured result on the 2026-09-30
retrain:

- FG `home_win` logloss 0.610 vs closing 0.608 (`skill_vs_market = -0.004`) → STUB.
- `home_win_1h` +0.003, `home_win_1q` +0.006 → marginal CANDIDATES only.

Independent confirmation from the read-only CLV diagnostic
(`gbsv-nfl reports clv`, persisted per run as `clv_report.json`): across 986
scored games the model's picked sides beat the close only **23.4%** of the time
(mean signed CLV −0.0013); every one of the 15 cells sits below 0.50.

Conclusion: the model is approximately **as good as the closing line but does not
beat it**. Asking an out-of-sample model to beat the closing line is effectively
an efficient-market bar that public-data models should not be expected to clear.

The economically meaningful bar is **CLV versus the opening line**: did the price
the model would have taken at an early snapshot beat the closing no-vig
probability? That requires two comparable same-book, two-sided pre-kickoff prints
and is only computable on forward 2026 captures (now accumulating via
`clv_report.json`).

## Decision (Option B accepted)
Option A — **Keep closing-line gate (status quo).** Models stay STUB until they
genuinely beat the close. Honest and conservative; likely keeps all required
targets unpromoted indefinitely.

Option B — **Add an opening-line CLV gate as a parallel, additive signal.**
Promote a target only when it beats the close OR demonstrates a statistically
significant positive forward CLV. The closing-line check is never weakened; CLV
is an additional path, not a replacement. Concrete, pre-registered acceptance
rule for the CLV path (all conditions required):

1. **Minimum sample:** `games_scored >= 200` forward 2026 same-book two-sided
   no-vig prints for that exact cell (segment × market). 200 is chosen so the
   standard error on a per-game signed-CLV mean of the observed magnitude
   (|mean| ≈ 0.001–0.005, per-game sd ≈ 0.03–0.05) can resolve a real edge from
   zero; below this the lower 95% bound cannot clear 0 for realistic effects.
2. **Significance:** the **lower** bound of a one-sided 95% confidence interval
   on mean signed CLV (BCa bootstrap, 10k resamples, game-level) must be `> 0`.
   A positive point estimate alone is insufficient (mirrors the existing paired
   95% MSE gate used for regression targets).
3. **Direction consistency:** `beat_close_rate >= 0.50` on the same sample, so a
   positive mean is not driven by a few outliers against a majority of losses.
4. **Closing-line check unchanged:** the existing `skill_vs_market > 0` gate is
   evaluated independently and is never relaxed; CLV is strictly an OR-path.

A target promotes iff `skill_vs_market > 0` **OR** (1 ∧ 2 ∧ 3) hold.

Option C — **Replace the closing-line baseline with the opening line.** Rejected
as written: unilaterally swapping to a weaker baseline to make targets pass is
gate-gaming and is prohibited by AGENTS.md.

## Current forward-2026 evidence (2026-10-01 run, `clv_report.json`)

Per-cell computable CLV sample and result to date. `beat%` = beat-close rate;
`mean` = mean signed CLV. None of the 15 cells yet satisfies the Option B rule.

| segment | market          | scored | beat% | mean    | meets rule? |
|---------|-----------------|-------:|------:|--------:|-------------|
| 1Q      | spread          |     53 | 26.4% | -0.0025 | no (N, beat%, bound) |
| 1Q      | total           |     53 | 13.2% | -0.0046 | no |
| 1Q      | moneyline       |     53 | 24.5% | -0.0024 | no |
| 1Q      | away_team_total |     38 | 34.2% | -0.0032 | no |
| 1Q      | home_team_total |     42 | 33.3% | -0.0021 | no |
| 1H      | spread          |     50 | 34.0% | -0.0003 | no |
| 1H      | total           |     51 | 21.6% | -0.0017 | no |
| 1H      | moneyline       |     53 | 30.2% | -0.0018 | no |
| 1H      | away_team_total |     50 | 30.0% | -0.0032 | no |
| 1H      | home_team_total |     47 | 38.3% | -0.0027 | no |
| FG      | spread          |     65 | 27.7% | -0.0012 | no |
| FG      | total           |     61 | 11.5% | -0.0024 | no |
| FG      | moneyline       |    264 | 17.8% | +0.0005 | no (N ok; beat% 17.8% ≪ 50%, bound not > 0) |
| FG      | away_team_total |     51 | 41.2% | +0.0011 | no (N 51 < 200) |
| FG      | home_team_total |     51 | 35.3% | -0.0002 | no |

Only FG moneyline has reached the N≥1200-game raw-print volume noted elsewhere,
but only 264 games are two-sided-scorable and its beat-close rate (17.8%) and
near-zero mean fail conditions 2 and 3. Segment and team-total cells remain far
below N=200. **Zero targets qualify today.**

## Recommendation
Defer implementation. Do not change any gate now. Adopt the Option B rule above
as the *pre-registered* criterion so it cannot be tuned post-hoc to force a pass,
and continue accumulating forward `clv_report.json`. Revisit when any cell first
reaches `games_scored >= 200`; evaluate that cell against conditions 2–3 then.
On current trajectory (segment/team-total cells gain ~1 game/slate) only FG
markets will approach the threshold within the 2026 season.

## Implementation sketch (only if Option B is accepted by sign-off)
Additive, isolated, and reversible — no change to existing paths:

- Add `promote_clv_quality(target, clv_rows) -> PromotionResult` in
  `src/gbsv_nfl/models/quality.py`, independent of
  `promote_classification_quality`. It consumes the already-joined per-game
  signed CLV values from `clv_report.per_prediction_clv` (no new data source,
  no derived prices treated as quotes).
- In the promotion caller, a target is promoted if the existing closing-line
  gate passes **OR** `promote_clv_quality` passes; the closing-line function is
  not modified.
- Persist the CLV-gate inputs/outputs (N, mean, lower-95, beat_close_rate) into
  `model_quality.json` under a new `clv_gate` block for auditability.
- Unit tests must include a fixture where N<200 and where lower-95≤0 both FAIL,
  proving the gate cannot be gamed by a positive point estimate alone.

## Implementation record (2026-10-04)
- `src/gbsv_nfl/models/quality.py`: `clv_gate_metrics`, `bca_lower_bound`,
  `promote_clv_quality`; constants `CLV_GATE_MIN_GAMES=200`,
  `CLV_GATE_MIN_BEAT_RATE=0.50`, 10k BCa resamples, fixed seed, label
  `candidate_v4_forward_clv_gate`.
- `src/gbsv_nfl/cli.py::_apply_clv_gate`: evaluated after real CLV metrics are
  attached; applied only when the closing-line gate failed. Inputs/outputs are
  persisted under `clv_gate` in `model_quality.json`.
- `tests/unit/test_clv_gate.py`: proves N<200 fails, positive point estimate with
  lower-95 ≤ 0 fails, outlier-driven mean fails beat-rate, genuine edge passes.

## Sign-off
| Role | Name | Decision (A / B / defer) | Date |
|------|------|--------------------------|------|
| Product owner | repo owner (chat directive "all", authorising all four improvement paths incl. this gate) | B | 2026-10-04 |
| Modeling | implemented by agent under the owner directive above; no independent modeling reviewer | B | 2026-10-04 |

Note: the Modeling row is not an independent review. If an independent reviewer
later rejects Option B, revert `_apply_clv_gate` wiring (single call site).

## Non-goals
- Not a staking policy; staking stays hard-PASS.
- Does not weaken or remove the existing closing-line skill check.
- Does not promote any currently-stub target.
- No derived/implied prices are treated as sportsbook quotes.

## Evidence / commands
- `uv run gbsv-nfl reports clv --pipeline-dir data/pipeline/<run>` — read-only CLV over a
  retained Stack B pipeline run (legacy). Without `--pipeline-dir` the command now reads the
  bet ledger (see `docs/decisions/ADR_RETIRE_STACK_B.md`, follow-ups).
- `data/pipeline/<date>/clv_report.json` — persisted per run.
- `uv run gbsv-nfl pipeline weekly-dry-run --season 2026` — regenerates
  `model_quality.json` and `clv_report.json`.
