# Stats projection revalidation after the QB identity correction (2026-10-23)

Question: after the QB identity correction (`gsis_or_unique_name_v2`, PR 912) the card
blocked every spread, total and team-total cell with "statistics projection requires its
own validation after the QB identity correction". Which of those targets pass a
walk-forward revalidation of the exact card derivation?

Reproduce: `PYTHONPATH=src .venv/bin/python scripts/research/stats_reval_20261023/backtest.py`
(protocol in the module docstring; full numbers in `results.json`).

- FG projections: `stats_ensemble_v5_joint` pregame walk-forward from
  `scripts/research/score_gap/backtest_joint.py --mode pregame` re-run on main `a5537f0`
  (after the identity fix) for 2017-2026; 2026 through week 7 (94 games, nflverse refreshed
  2026-10-23).
- 1H/1Q projections: `stats_segment_ridge_v1` features; ridge refit walk-forward on seasons
  < S for tuning (2018-2022) and frozen on 2015-2022 for 2023-2025 and 2026. The shipped
  coefficients (fit 2015-2025) must also beat naive on 2026, their only out-of-sample year.
- Derivation under test: the card's Normal(mu, sigma) with its sigmas (FG_SIGMA_MARGIN,
  FG_SIGMA_TOTAL, `_sigmas(seg)`), unchanged.
- Gate: 2023-2025 MAE and discrete NLL beat the training mean, Brier not worse than the
  prior-period base rate, MAE within 3% of the tuning period, ECE not worse than tuning
  + 0.02; 2026 holdout MAE, NLL beat naive and Brier not worse than naive; spread targets
  also need winner % above always-home on both holdouts. Brier/ECE are on the accuracy
  event (home win for margins, above the training mean for totals/team totals).
- Market evidence (FG spread/total vs nflverse closing line) is reported, not gated.

| Target | Pass | 23-25 MAE (naive) | 23-25 NLL (naive) | 23-25 Brier (naive) | 23-25 ECE | 2026 MAE (naive) | 2026 NLL (naive) | 2026 Brier (naive) | Winner % 23-25 / 2026 (always-home) | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| FG home_cover | yes | 10.22 (11.10) | 4.014 (4.083) | 0.2220 (0.2476) | 0.046 | 9.68 (9.74) | 3.903 (3.955) | 0.2296 (0.2506) | 0.630 / 0.570 (0.549 / 0.516) |  |
| FG over | yes | 10.36 (10.70) | 3.997 (4.032) | 0.2398 (0.2492) | 0.024 | 11.43 (11.90) | 4.043 (4.082) | 0.2345 (0.2482) |  |  |
| FG home_team_total | no | 7.39 (7.94) | 3.660 (3.733) | 0.2291 (0.2500) | 0.037 | 7.56 (7.39) | 3.629 (3.630) | 0.2532 (0.2500) |  | holdout_2026_mae_beats_naive, holdout_2026_brier_not_worse_than_naive |
| FG away_team_total | yes | 7.33 (7.81) | 3.643 (3.689) | 0.2287 (0.2490) | 0.048 | 7.26 (7.81) | 3.634 (3.714) | 0.2280 (0.2517) |  |  |
| 1H home_cover_1h | no | 8.04 (8.44) | 3.737 (3.777) | 0.2342 (0.2489) | 0.024 | 7.19 (7.57) | 3.585 (3.654) | 0.2278 (0.2481) | 0.615 / 0.576 (0.548 / 0.576) | holdout_2026_winner_beats_naive |
| 1H over_1h | yes | 6.96 (7.05) | 3.598 (3.603) | 0.2418 (0.2468) | 0.014 | 6.92 (7.13) | 3.589 (3.607) | 0.2351 (0.2387) |  |  |
| 1H home_team_total_1h | yes | 5.55 (5.77) | 3.361 (3.391) | 0.2415 (0.2500) | 0.023 | 4.73 (5.02) | 3.205 (3.250) | 0.2407 (0.2501) |  |  |
| 1H away_team_total_1h | yes | 5.15 (5.35) | 3.291 (3.310) | 0.2371 (0.2421) | 0.056 | 4.81 (5.27) | 3.264 (3.314) | 0.2221 (0.2296) |  |  |
| 1Q home_cover_1q | no | 5.08 (5.17) | 3.278 (3.298) | 0.2418 (0.2568) | 0.037 | 4.82 (4.84) | 3.211 (3.224) | 0.2365 (0.2724) | 0.588 / 0.583 (0.529 / 0.639) | holdout_2026_winner_beats_naive shipped_coefs_2026 |
| 1Q over_1q | no | 4.40 (4.42) | 3.127 (3.125) | 0.2509 (0.2495) | 0.011 | 4.29 (4.29) | 3.093 (3.090) | 0.2531 (0.2488) |  | recent_nll_beats_naive, recent_brier_not_worse_than_naive, holdout_2026_mae_beats_naive, holdout_2026_nll_beats_naive, holdout_2026_brier_not_worse_than_naive shipped_coefs_2026 |
| 1Q home_team_total_1q | yes | 3.62 (3.71) | 2.889 (2.903) | 0.2448 (0.2496) | 0.040 | 3.51 (3.52) | 2.815 (2.827) | 0.2521 (0.2521) |  |  |

Market evidence (FG, vs nflverse closing line; coin-flip Brier 0.25):
- Spread: Brier 0.2622 (2023-25) / 0.2636 (2026); side hit 0.498 / 0.466.
- Total: Brier 0.2558 / 0.2755; side hit 0.499 / 0.383.

Outcome:
- Promoted to `stats_derived_validated_v1` (`VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`):
  away_team_total, away_team_total_1h, home_cover, home_team_total_1h, home_team_total_1q, over, over_1h. These cells move from DATA_QUALITY_BLOCK to PASS research rows
  with probability and edge shown.
- Still blocked (`stats_identity_revalidation_stub`): home_cover_1h, home_cover_1q, home_team_total, over_1q.
- No target is promoted to LEAN/BET: the FG spread/total probabilities are worse than the
  closing line (Brier above 0.25, side hit below 50%), and 1H/1Q have no validated skill
  vs closing lines (SEGMENT_STATS_MODEL_2026-10-20.md). The serving status stays
  DEGRADED_RESEARCH_ONLY while required target `over_1q` remains a stub.

## Board vs card moneyline side

Symptom (2026-10-23 card/board): IND @ MIN board `moneyline_side=home_ml`, card `IND ML`;
KC @ SEA board `home_ml`, card `KC ML`. Spreads and totals matched.

Root cause: `board_sides.projection_sides` set the moneyline side from the sign of the
predicted margin (the projected winner), while the card (`picks._score_row`) picks the side
whose model probability beats the displayed price's no-vig probability. MIN was a 67.5%
model favourite priced at 71.6% (-286/+241), so the card's value side was IND.

Fix: the board's moneyline side is now the stats-only win probability (derived from the
predicted score; `home_win_prob`, else Normal CDF of the margin, the card's fallback)
against the displayed price's no-vig probability. That is the same rule as every other
side (projection vs the line shown) and identical to the card's
`p_model_home >= p_market_home_no_vig` choice on the same board quote
(`tests/unit/test_board_sides.py`).

## Future-week games showing Sept 10 William Hill quotes

Symptom: BAL @ BUF (week 8) and 17 other week 8-9 games displayed William Hill quotes
stamped 2026-09-10 01:07 UTC (2026-09-09 for NE @ MIA, CHI @ SEA); the board already
nulled their edges (`stale_quote_markets`), but the line itself looked current.

Root cause: the hourly capture (`capture_next_odds_snapshots`) spends its
`scheduled_odds_max_events_per_run=16` event budget on the nearest kickoffs (13 week-7
games + 3 week-8 games on 2026-10-23 07:00 UTC). Every later game was never re-quoted, so
the newest row in the SQL store for it was the preseason bulk print, and the board's
45-day ranked read correctly returned that newest row.

Fix:
- After the detail capture, one sport-wide `/odds` request for the FG featured markets
  (h2h/spreads/totals; 3 credits x regions per hour) persists fresh FG quotes for every
  listed game not captured in detail (`capture_featured_slate_odds`, best effort, never
  blocks the detail capture, logged as `FEATURED_SLATE_CAPTURE`).
- Any displayed quote older than 24h is now explicitly marked `quote_status:
  "STALE_GT_24H"` on the preview/segment row (alongside `stale_quote_markets`), with
  edges/fire still withheld.
