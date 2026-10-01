# ADR: Model-skill benchmark — closing line vs opening-line CLV

Date: 2026-10-01 UTC

## Status
PROPOSED — requires explicit human sign-off before any gate change. Nothing in
this ADR is implemented. The current promotion gates are unchanged.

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

## Decision (proposed, not accepted)
Option A — **Keep closing-line gate (status quo).** Models stay STUB until they
genuinely beat the close. Honest and conservative; likely keeps all required
targets unpromoted indefinitely.

Option B — **Add an opening-line CLV gate as a parallel, additive signal.**
Promote a target only when it beats the close OR demonstrates a statistically
significant positive forward CLV over a minimum sample (e.g. N≥... games, lower
95% bound > 0). The closing-line check is never weakened; CLV is an additional
path, not a replacement.

Option C — **Replace the closing-line baseline with the opening line.** Rejected
as written: unilaterally swapping to a weaker baseline to make targets pass is
gate-gaming and is prohibited by AGENTS.md.

## Recommendation
Defer. Do not change any gate now. Continue accumulating forward
`clv_report.json` until there is a sufficient 2026 sample to evaluate Option B on
evidence. Revisit this ADR with that data.

## Non-goals
- Not a staking policy; staking stays hard-PASS.
- Does not weaken or remove the existing closing-line skill check.
- Does not promote any currently-stub target.
- No derived/implied prices are treated as sportsbook quotes.

## Evidence / commands
- `uv run gbsv-nfl reports clv` — read-only CLV over the latest pipeline run.
- `data/pipeline/<date>/clv_report.json` — persisted per run.
- `uv run gbsv-nfl pipeline weekly-dry-run --season 2026` — regenerates
  `model_quality.json` and `clv_report.json`.
