# Stats projection revalidation, rerun 2026-11-19 (2026 holdout weeks 1-10)

**Trigger:** card cells blocked with "statistics projection requires its own validation
after the QB identity correction" (`stats_identity_revalidation_stub`). On 2026-10-23
these targets failed the revalidation: home_team_total, home_cover_1h, home_cover_1q and
over_1q. The protocol treats 2026 as the primary holdout, and that holdout grew from 94
games (week 7) to 150 (week 10).

**Protocol and gate:** unchanged. This is the same script,
`scripts/research/stats_reval_20261023/backtest.py`, and the same gate as
`STATS_REVALIDATION_2026-10-23.md`:
- **Tuning:** walk-forward, tuned on 2018-2022 and frozen on data up to 2022.
- **2023-25:** MAE and discrete NLL must beat the training mean, Brier must not be worse
  than the prior-period base rate, MAE must be within 3% of the tuning period, and ECE
  must not be worse than tuning + 0.02.
- **2026:** MAE and NLL must beat naive, and Brier must not be worse than naive.
- **Spread targets:** winner % must be above always-home on both holdouts.
- **1H/1Q:** the shipped coefficients must also beat naive on 2026.
- **Leakage:** market lines never enter the projections.

**Inputs:**
- FG projections: `stats_ensemble_v5_joint` pregame walk-forward for 2017-2025, plus
  2026 weeks 1-10.
- nflverse games and pbp 2015-2026, refreshed 2026-11-19 at 12:11 PM CST.

**Run command:**
`BT_DIR=... BT26_DIR=... NFV=... OUT=scripts/research/stats_reval_20261119/results.json
PYTHONPATH=src .venv/bin/python scripts/research/stats_reval_20261023/backtest.py`
(run at 6:53 PM CST).

**How it is wired:** `src/gbsv_nfl/evaluation/stats_revalidation.json` is a validation
artifact. It records the passed and failed lists, the per-target gate and the sha256 of
`results.json`. `stats_card_source.revalidated_targets()` reads it and fails closed: a
missing or malformed artifact, or a target without a passing gate entry, validates
nothing.

| Target | Pass | 23-25 MAE (naive) | 23-25 NLL (naive) | 2026 MAE (naive) | 2026 NLL (naive) | 2026 Brier (naive) | Failed checks |
|---|---|---|---|---|---|---|---|
| home_cover | yes | 10.21 (11.1) | 4.015 (4.083) | 9.716 (10.94) | 3.932 (4.036) | 0.213 (0.2541) |  |
| over | yes | 10.36 (10.7) | 3.997 (4.032) | 10.98 (11.29) | 4.038 (4.068) | 0.2386 (0.2499) |  |
| home_team_total | yes | 7.383 (7.936) | 3.659 (3.733) | 7.223 (7.446) | 3.588 (3.638) | 0.2383 (0.2504) |  |
| away_team_total | yes | 7.347 (7.808) | 3.645 (3.689) | 7.768 (8.354) | 3.693 (3.777) | 0.2273 (0.2516) |  |
| home_cover_1h | yes | 8.04 (8.442) | 3.737 (3.777) | 7.348 (7.962) | 3.625 (3.705) | 0.2209 (0.2495) |  |
| over_1h | yes | 6.96 (7.05) | 3.598 (3.603) | 6.86 (6.934) | 3.559 (3.571) | 0.2384 (0.2419) |  |
| home_team_total_1h | yes | 5.551 (5.771) | 3.361 (3.391) | 4.531 (4.954) | 3.182 (3.247) | 0.2297 (0.2498) |  |
| away_team_total_1h | yes | 5.153 (5.347) | 3.291 (3.31) | 5.105 (5.494) | 3.307 (3.35) | 0.2299 (0.2384) |  |
| home_cover_1q | yes | 5.078 (5.168) | 3.278 (3.298) | 4.883 (4.97) | 3.227 (3.245) | 0.2402 (0.2609) |  |
| over_1q | no | 4.4 (4.417) | 3.127 (3.125) | 4.19 (4.211) | 3.078 (3.075) | 0.2509 (0.2498) | recent_nll_beats_naive, recent_brier_not_worse_than_naive, holdout_2026_nll_beats_naive, holdout_2026_brier_not_worse_than_naive |
| home_team_total_1q | yes | 3.625 (3.713) | 2.889 (2.903) | 3.442 (3.511) | 2.809 (2.826) | 0.2461 (0.25) |  |
**Outcome:**
- **Newly validated:** home_team_total, home_cover_1h and home_cover_1q move to
  `stats_derived_validated_v1` (`VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`). Their cells
  become PASS research rows that show probability and edge. They are never a lean or a
  stake.
- **Still a stub:** over_1q. It fails 2023-25 NLL and Brier against naive and 2026 NLL
  and Brier against naive. The 1Q total projection has no accuracy over the training
  mean.
  - **Card readiness:** over_1q is a required target, so the card's
    `staking_blockers: model quality is still stub for required targets: over_1q` stays.
  - **Root cause:** the 1Q total ridge carries no signal beyond the mean (2026 MAE 4.19
    vs naive 4.21; NLL 3.078 vs 3.075).
- **Unchanged:** staking stays PASS, and the CLV gate and the pick-path gating are not
  touched.
