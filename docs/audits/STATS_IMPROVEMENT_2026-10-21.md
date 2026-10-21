# NFL stats-only model improvement audit — 2026-10-21

Scope: stats-only score predictions (`stats_ensemble_v5_joint`). Markets are never inputs;
props stay off. All numbers below are walk-forward and reproducible with
`scripts/research/stats_improvement_20261021/{build.py,exp.py}` (nflverse cache + the
pregame walk-forward backtest files `bt_pregame_2017..2026.csv`).

## Protocol
- Inputs per game are strictly pre-kickoff (rolling stats use `shift(1)`; player value and QB
  form use `merge_asof(..., allow_exact_matches=False)` on game date).
- Feature history starts 2015; model rows start 2017 (first season with base predictions).
- Walk-forward annual refit: season S is predicted by a model fit on 2017..S-1 (2026 uses 2017-2025).
- Hyperparameters (ridge alpha) are tuned only on 2019-2022 folds. Calibration (Platt/isotonic)
  is fit only on 2018-2022 predictions.
- 2023-25 is the secondary check (855 games), 2026 wk1-6 the primary holdout (93 games).
- Winner % = sign(pred margin) vs result; Brier on home-win prob (tie = 0.5).

Reproduced baseline differs slightly from the brief (2026: 93 games here; brief's 57.1 / 9.73 /
11.53 / .232). Production's win prob is a N(margin, 11.75) simulation: Brier 0.2216 (23-25) and
0.2277 (2026) on these rows.

## Results (win prob = Platt on predicted margin, fit 2018-22)

| Variant | 23-25 win% | 23-25 margin MAE | 23-25 total MAE | 23-25 Brier | 2026 win% | 2026 margin MAE | 2026 total MAE | 2026 Brier |
|---|---|---|---|---|---|---|---|---|
| Frozen v5_joint (baseline) | 63.7 | 10.213 | 10.364 | 0.2207 | 57.0 | 9.684 | 11.504 | 0.2263 |
| Task 2: annual refit, component stack | 66.1 | 10.137 | 10.327 | 0.2189 | 57.0 | 9.740 | 11.322 | 0.2312 |
| Task 2: annual refit, joint features | 65.5 | 10.135 | 10.282 | 0.2185 | 55.9 | 9.810 | 11.390 | 0.2365 |
| Task 2: annual refit, stack+features | 65.5 | 10.124 | 10.276 | 0.2186 | 55.9 | 9.698 | 11.370 | 0.2352 |
| Task 3a: + QB CPOE/EPA (career EWM) | 63.9 | 10.200 | 10.367 | 0.2210 | 59.1 | 9.523 | 11.500 | 0.2261 |
| Task 3b: + value-weighted absences | 64.0 | 10.208 | 10.352 | 0.2204 | 60.2 | 9.664 | 11.509 | 0.2245 |
| Task 4: + OL/DL line-play matchups | 63.9 | 10.221 | 10.362 | 0.2206 | 57.0 | 9.684 | 11.487 | 0.2263 |
| Tasks 3+4 combined (residual on frozen) | 64.6 | 10.206 | 10.352 | 0.2202 | 63.4 | 9.596 | 11.488 | 0.2238 |
| Annual refit stack + tasks 3+4 | 64.7 | 10.144 | 10.295 | 0.2190 | 61.3 | 9.506 | 11.375 | 0.2275 |

Paired MAE change vs frozen (mean, SE):

| Variant | 23-25 margin | 23-25 total | 2026 margin | 2026 total |
|---|---|---|---|---|
| Task 2: annual refit, component stack | -0.076 (0.048) | -0.037 (0.036) | +0.056 (0.142) | -0.183 (0.125) |
| Task 2: annual refit, joint features | -0.078 (0.068) | -0.082 (0.071) | +0.126 (0.192) | -0.115 (0.195) |
| Task 2: annual refit, stack+features | -0.089 (0.060) | -0.088 (0.058) | +0.014 (0.167) | -0.134 (0.154) |
| Task 3a: + QB CPOE/EPA (career EWM) | -0.013 (0.035) | +0.003 (0.001) | -0.161 (0.080) | -0.004 (0.003) |
| Task 3b: + value-weighted absences | -0.005 (0.012) | -0.012 (0.007) | -0.021 (0.044) | +0.005 (0.027) |
| Task 4: + OL/DL line-play matchups | +0.007 (0.006) | -0.002 (0.003) | -0.000 (0.015) | -0.017 (0.025) |
| Tasks 3+4 combined (residual on frozen) | -0.008 (0.035) | -0.012 (0.008) | -0.088 (0.103) | -0.016 (0.039) |
| Annual refit stack + tasks 3+4 | -0.069 (0.052) | -0.069 (0.031) | -0.178 (0.154) | -0.130 (0.106) |

## Findings
1. **Calibration (task 5): shipped.** The sim's MARGIN_SD=11.75 was fit in-sample on 2016-22 and is
   overconfident out of sample (2026: 52-57% favourites won ~40-44%; 23-25 80%+ bucket 86% predicted
   vs 78% actual). Platt on the joint margin (a=0.128357, b=-0.035295, fit 2018-22; equivalent
   to a ~13.3-pt margin SD) improves Brier 0.2216 -> 0.2207 (23-25) and 0.2277 -> 0.2263 (2026).
   Isotonic overfits (worse on 2026: 0.2302 on the combined model), so Platt is used.
   `ensemble.home_win_prob` is now the calibrated value on the joint path; the raw sim value is kept
   as `home_win_prob_sim`. Margins, totals and cover/over sims are unchanged.
2. **Annual retraining (task 2): not shipped.** Refitting the stack every year helps 2023-25 (winner
   63.7 -> 66.1%, margin MAE -0.08) but not the 2026 holdout (margin MAE +0.06, Brier worse). Totals
   improve in both windows (-0.04 / -0.18) but within ~1.5 SE. Caveat: 2017-22 component
   predictions are in-sample for the 2016-22 fit, so stack refits trained on them over-trust them.
3. **QB CPOE / value-weighted injuries (task 3).** Career-EWM starter CPOE + EPA/dropback
   (from nflverse PBP, keyed by gsis id, blind-starter names) is the strongest single add:
   2026 margin MAE -0.161 (SE 0.080, ~2 SE), winner 57.0 -> 59.1%, with no 23-25 worsening
   (-0.013). Value-weighted absences (Out/Doubtful players x trailing 6-game snap share, by
   position group, non-QB) are small: 2026 winner 60.2%, Brier 0.2245, MAE -0.02.
   Pressure-to-sack for QBs was built but not used in the final groups.
4. **OL/DL line play (task 4): no gain.** EWM pressure rate ((sack+QB hit)/dropback), sack rate
   and run-stuff rate (designed runs for <=0 yds) as offense-vs-defense matchups: ~0 on every metric.
5. **Combined residual (QB+INJ+LINE on frozen)**: winner 63.7->64.6% / 57.0->63.4%, all MAEs and
   Brier better in both windows, but margin gain is <1 SE. It passes the ship rule on paper but is
   not yet plumbed into the live predict path (needs live PBP career-QB and snap-share inputs).

## Live accuracy tracker (task 5)
New timer `stats_accuracy_timer` (daily 11:50 UTC) freezes the last board preview published
strictly before each kickoff and writes
`tracking/stats_accuracy/season=2026/{pregame_predictions,summary}.json` (winner %, margin/total
MAE, Brier, reliability bins, by week). First local run (read-only): only week 6 has archived
pre-kickoff boards; 14 games: winner 42.9%, margin MAE 8.36, total MAE 10.53, Brier 0.289;
79 earlier 2026 games have no archived pregame board.

## Weather (task 1)
See PR "fix(weather): bound Visual Crossing fetches". Root cause: the pipeline fetched Visual
Crossing for every remaining game of the season (~200 per run; 2,212 calls Oct 17-20), exhausting
the daily quota (429s from 2026-10-19 07:30 UTC), so 18/32 near-term games had no forecast. Fix:
only games within 8 days, soonest first. `pregame_weather_timer` was working correctly: it was
first deployed 2026-10-20 20:25 UTC, after MNF, so no game was 22-26 h out until TNF (first due
hour 2026-10-21 22:25 UTC). Daily pipeline runs are Mon/Thu/Sat/Sun 03:00 UTC, so Tue-Wed
forecasts are expected to be ~2 days old.

## Not done / next
- Integrate the QB-CPOE residual (and optionally injuries) into the live predict path, then re-check
  on 2026 wk7+.
- Depth charts are only cached for 2015-18 + 2026, so depth order was not used; player value is
  snap share (+ PBP production was not separately weighted).

## Update: QB CPOE/EPA + snap-weighted injury residual shipped to the live path
Production code: `gbsv_nfl.models.stats_residual` (features + coefficients), wired in
`pipeline/board.py::_apply_qb_injury_residual` before market comparison. PBP aggregates now
carry per-QB `cpoe_sum`/`cpoe_n` (cache key `pbp_units_v3_cpoe`). Inputs use exactly the
windows production loads: pbp S-2..S, snap counts S-1..S, nflverse injuries S. Only the home
margin moves (points shift +-adj/2, total unchanged); the win prob is re-derived with the same
Platt calibration. Board/pick-card schema unchanged; one new `components.qb_injury_residual` key.

Live-code walk-forward backtest (`live_residual_{agg,bt,fit,parity}.py`, alpha=1000 tuned on
2019-22, annual refit; production coefs = fit on 2017-2025):

| Window | Model | win% | margin MAE | total MAE | Brier |
|---|---|---|---|---|---|
| 2023-25 (855) | frozen + Platt | 63.7 | 10.213 | 10.364 | .2207 |
| 2023-25 (855) | + live residual | 64.7 | 10.182 | 10.364 | .2202 |
| 2026 wk1-6 (93) | frozen + Platt | 57.0 | 9.684 | 11.504 | .2263 |
| 2026 wk1-6 (93) | + live residual | 63.4 | 9.531 | 11.504 | .2226 |

Paired margin MAE change: 2023-25 -0.032 (SE 0.039); 2026 -0.153 (SE 0.099). The research
prototype was 2026 9.523 (QB only) / 9.596 (QB+INJ+LINE). Parity: the board helper reproduces
the backtest adjustment on all 93 2026 games (max |diff| 0.0005 pts, rounding).
