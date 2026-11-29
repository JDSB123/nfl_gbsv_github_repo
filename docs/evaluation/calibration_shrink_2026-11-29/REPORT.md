# Calibration slopes shrunk to 0 (2026-11-29)

**Bottom line.** The data cannot tell any of the three re-estimated calibration slopes (FG cover,
FG over, FG team totals) apart from 0. Their walk-forward 95% intervals all include 0. The rule,
committed before scoring (`docs/decisions/ADR_CALIBRATION_SHRINK.md`, commit `5c92194`), sets all
three to 0.

From now on, the board's value probability for those markets is the market's two-way no-vig.
The edge is 0, fire is 1 (the canonical rating is `null`, reason `NO_SIGNAL_BEYOND_MARKET`), and
there is no lean. On 2023-25, the old cover slope rated 245 of 836 games fire >= 2. Those games
covered 47.8% and lost 8.7% flat at the closing price.

## Reproduce

```bash
# replay tables + nflverse cache from scripts/fit/run_joint_refit.sh (read in place, not written)
uv run python scripts/fit/calibration_shrink.py --mode pregame \
    --bt .cache/bt_pregame --games .cache/nflverse/games.csv \
    --out docs/evaluation/calibration_shrink_2026-11-29/results.json
# sensitivity only (hindsight inputs: actual starters, observed weather)
uv run python scripts/fit/calibration_shrink.py --mode sched \
    --bt .cache/bt_sched --games .cache/nflverse/games.csv \
    --out docs/evaluation/calibration_shrink_2026-11-29/results_sched_sensitivity.json
```

- **Inputs.** The script reads the replay tables and `games.csv` and records their sha256 values
  in `results.json`.
- **Estimation.** It reuses `joint_refit.refit` and asserts that the cover and over `a_hat`
  equal that refit's own Platt slopes. Both match the 2026-11-28 report's 0.19838 and 0.18764.
- **Runtime.** About 4 s.
- **Code.** `src/gbsv_nfl/models/calibration_shrink.py`; tests in
  `tests/unit/test_calibration_shrink.py`.

## Rule (pre-registered; full text in the ADR)

- **Estimate.** `a_hat` is the slope-only Platt MLE on walk-forward out-of-fold training rows:
  - cover: nested 2019-22;
  - over: 2018-22;
  - team totals: 2019-22, two rows per game, against a derived x.5 line.
- **Standard error.** `se = max(Fisher, sandwich clustered by season-week)`.
- **Shrinkage.** `a* = max(0, a_hat) * max(0, 1 - (1.96 * se / a_hat)^2)`.
- **Scoring.** 2023-25 was scored once, after the rule was committed.

## 1. Estimates (training seasons only, point-in-time `pregame` replay)

| Market | n | Clusters | a_hat | SE Fisher | SE cluster | z | 95% CI | a* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FG cover (`CAL_COVER`) | 1,081 | 86 | 0.198 | 0.224 | 0.204 | 0.89 | -0.241 to 0.637 | **0** |
| FG over (`CAL_OVER`) | 1,357 | 107 | 0.188 | 0.238 | 0.232 | 0.79 | -0.279 to 0.655 | **0** |
| FG team totals (`SEGMENT_CALIBRATION` fg) | 2,210 | 86 | -0.005 | 0.111 | 0.107 | -0.05 | -0.224 to 0.213 | **0** |

- **The committed slopes are inside these intervals.** The committed cover slope 0.314 and over
  slope 0.033 fall inside the intervals. The data cannot separate them from 0, or from each
  other, which explains the instability the 2026-11-28 refit saw.
- **Sensitivity (`sched`, hindsight inputs).** The result does not change: cover 0.136
  (z 0.55), over 0.409 (z 1.57), team totals 0.097 (z 0.77). All give a* = 0.

## 2. Production constants

| Constant | Before (rollback) | After |
| --- | --- | --- |
| `stats_joint_coefs.CAL_COVER["a"]` | 0.31386 | **0.0** |
| `stats_joint_coefs.CAL_OVER["a"]` | 0.03268 | **0.0** |
| `SEGMENT_CALIBRATION[("fg", "team_total")]` | (0.1062, -0.0262) | **(0.0, -0.0262)** |
| `SEGMENT_FIRE_THRESHOLDS[("fg", "team_total")]` | (0.035, 0.0231, 0.0124, 0.0082) | **None** (as for the existing slope-0 market 1Q team total) |
| `FG_CALIBRATION_METHOD` / `stats_joint_coefs.CAL_METHOD` | `platt_walk_forward_2018_2022` | **`platt_oof_shrunk_v1_2026_11_29`** |
| FG team-total `calibration_method` | `segment_platt_logit_slope_2023_24_analytic` | **`platt_oof_shrunk_v1_2026_11_29`** |
| Platt diagnostics `method` | `platt_2018_2022_walk_forward_b0` | **`platt_oof_shrunk_v1_2026_11_29`** (+ `slopes`) |

The residual SDs (11.75 / 13.5) are unchanged. They still price the push mass and the
labelled raw-Normal diagnostic.

## 3. 2023-25 test, scored once (committed served projection, pushes excluded)

### FG cover (n = 836, all with a two-way closing price)

| | Slope | Stats-only LL / Brier | Value vs close LL / Brier | Fire >= 2: games, hit, ROI at close | Lean (edge >= 0.03): games, hit, ROI |
| --- | --- | --- | --- | --- | --- |
| Coin | | 0.6931 / 0.2500 | | | |
| Close no-vig | | | 0.6934 / 0.2501 | | |
| Committed | 0.314 | 0.6942 / 0.2505 | 0.6945 / 0.2507 | 245 (29.3%), 47.8%, **-8.7%** | 124 (14.8%), 51.6%, -1.4% |
| **Shrunk** | **0** | 0.6931 / 0.2500 | 0.6934 / 0.2501 | **0** | **0** |

The edge-sign hit rate against the close is 49.4% (it does not depend on a positive slope).

### FG over (n = 848)

| | Slope | Stats-only LL / Brier | Value vs close LL / Brier | Fire >= 2 | Lean |
| --- | --- | --- | --- | --- | --- |
| Coin | | 0.6931 / 0.2500 | | | |
| Close no-vig | | | 0.6933 / 0.2501 | | |
| Committed | 0.033 | 0.6931 / 0.2500 | 0.6932 / 0.2500 | 0 | 0 |
| **Shrunk** | **0** | 0.6931 / 0.2500 | 0.6933 / 0.2501 | 0 | 0 |

- **Hit rate.** The edge-sign hit rate is 50.4%.
- **The committed over slope was already near zero.** At 0.033 it never reached a 0.02 edge,
  so on totals the change only relabels: the output is now exactly the market instead of within
  0.0001 log loss of it.

### Refit projection (the same rows, the 2026-11-28 `pregame` refit)

- **Cover, committed slope.** Fire >= 2 hit 235 games at 49.4%, ROI -5.6%. Leans hit 110 games
  at 50.9%, ROI -2.7%.
- **Shrunk slope.** No fire and no leans.
- **Over.** No fire either way.

### FG team totals: derived line, no sportsbook price

- **Sample.** 1,710 team scores, scored against a benchmark line, the x.5 nearest the
  close-implied team score. The line is not a quote.
- **Stats-only log loss.** Committed slope 0.6926, shrunk 0.6931, coin 0.6931.
- **That gap is not out of sample.** The committed team-total slope was fit on 2023-24, so 2 of
  the 3 test seasons are in its own fit.
- **2025 only** (out of sample for it, 570 team scores): committed 0.6932, shrunk 0.6931.
- **Bucket count.** The committed slope put 86 team scores (28 in 2025) at |P - 0.5| >= 0.02.
  The shrunk slope puts none there.

## 4. What changed on the board and the card

**FG spread/total (`board_preview`).**
- `p_stats = 0.5` for every game, so the value probability equals the book's no-vig exactly
  (`market_anchored_prob` returns the market unchanged when the signal is 0.5).
- Every `*_edge_prob` is 0, `fire_rating` is 1 and `research_fire_rating` is `null`.
- `best_edge_side` and `best_edge_prob` are `null`. Only a positive edge names a best-edge side.
  `board_sides` still publishes the projection side, with basis `projection_vs_line`.
- `lean_vs_market_side` is `null`.
- `projected_spread_side` still says where the projection points, as a direction, not a lean.
- New fields: `spread_calibration_slope`, `total_calibration_slope`, `value_signal_status`
  (`NO_SIGNAL_BEYOND_MARKET`) and `value_signal_unavailable_reason`.

**Canonical `fire_ratings`.**
- Spread, total and FG team totals now return `rating: null`, `status: UNRATED`, reason
  `NO_SIGNAL_BEYOND_MARKET`, label "Not rated: model adds no information beyond the market
  price".
- Before, FG spread could reach a research rating of 2-5.

**FG team totals.**
- The edge is 0, `best_edge_side` is `null` and fire is 1.
- New fields: `{home,away}_team_total_calibration_method`, `_calibration_slope` and
  `_value_signal_status`.

**Pick card** (`/api/nfl/picks`).
- FG spread, total and team-total rows carry the board's live `calibration_slope`.
- With slope 0 the card prices the cell at the displayed book's no-vig:
  `p_model_pick == p_market_pick_no_vig`, `edge` 0, side = the projection side, decision `PASS`.
- New fields: `value_signal_status`, and `raw_normal_p_model_pick_diagnostic` (the raw Normal,
  kept as a labelled diagnostic).
- These rows were already never leans or stakes (stats-derived or stub gates), but their `edge`
  field showed the raw Normal edge. It no longer does.

**`market_comparison`.**
- `spread_lean` / `total_lean` stay as projection directions, now labelled
  `lean_basis: projection_vs_line`, with `value_signal_status` alongside.
- The Platt diagnostics give 0.5, carry the live `method` label and add `slopes`.

**Unchanged:** projections, score models, sides, push mass, staking (`PASS`), eligibility gates
and 1H/1Q (edges already withheld).

## 5. What was not re-estimated, and why

| Entry | Status |
| --- | --- |
| `SEGMENT_CALIBRATION` 1H/1Q (spread, total, moneyline, team totals) | **Not re-estimated.** It needs historical 1H/1Q two-way prices (the original fit used 2023-24 closing main-book lines) and the Monte Carlo fitter. Neither is in the repo, and nflverse has no period lines. Values unchanged. Their edges are already withheld (`GATED_SEGMENTS`, `NO_SKILL_SEGMENTS`) |
| `SEGMENT_CALIBRATION` fg/moneyline (0.9934) | **Left unchanged.** It reaches no published field: `align_fg_win_probs` overwrites the FG win probability and ML edges with the Normal public margin |
| FG moneyline edge | **Out of scope here.** It is a raw Normal win probability minus the no-vig price, with no calibration slope. It stays research-only through the fire gate (`VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`). A market-relative test with the nflverse moneyline closes is the obvious follow-up |
| `MC_TO_ANALYTIC_BETA` | Unchanged; 0 x beta = 0 |

## Caveats

- **The committed slopes cannot be re-derived.** Their fitter is not in the repo, so the rule
  replaces them with the in-repo out-of-fold estimate, shrunk. It does not shrink the committed
  numbers themselves.
- **This is not a finding that the model has no skill.** It finds no information beyond the
  close that this test can detect with about 1,100-1,400 out-of-fold games per market. A future
  refit can restore a positive slope only by clearing the same rule.
- **The fitter's "committed" column now reads zero.** `joint_refit` reports
  `log_loss_committed_cal` against the live constants, so re-running `fit_joint.py` now shows the
  committed calibration at the coin value. The 2026-11-28 results record the pre-shrink numbers.
- **Board inputs differ from `pregame`.** Live, the board uses forecasts and nflverse projected
  starters, so its inputs sit between `pregame` and `sched`. The rule gives 0 in both modes.
