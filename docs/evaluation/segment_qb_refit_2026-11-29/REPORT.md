# Segment and QB-adjust fitters, now in the repo (2026-11-29)

**What this is.** Three served coefficient sets had no fitter in this repo:
- `segment_score_coefs` (the 1H/1Q ridge team-points model)
- `SEGMENT_PARAMS` and `SEGMENT_CALIBRATION` in `pipeline/board_preview_segments.py`
- the `stats_qb_adjust` linear stacks

This change adds one for each, following the joint-refit pattern
(`docs/evaluation/joint_refit_2026-11-28/REPORT.md`). For each one it shows how close the refit
comes to the committed values, and it scores committed and refit values on later seasons.

**Production is unchanged.** No production constant is edited. The refit values are published
here as candidates only.

## Reproduce

```bash
bash scripts/fit/run_joint_refit.sh        # builds the FG replay tables .cache/bt_{pregame,sched}
bash scripts/fit/run_segment_qb_refit.sh   # fetch, then the four fitters below (~2 min on 4 CPUs)
# The run published here read the existing caches in place (no download, no manifest rewrite):
SKIP_FETCH=1 NFLVERSE_CACHE=<repo>/.cache/nflverse BT_ROOT=<repo>/.cache \
  EXTRA_PBP_CACHE=<worktree>/.cache/segment_qb/nflverse_2026 bash scripts/fit/run_segment_qb_refit.sh
```

| Output dir | Constant | Fitter (module / script) |
| --- | --- | --- |
| `segment_scores/` | `segment_score_coefs.COEFS` | `models/segment_score_refit.py` / `scripts/fit/fit_segment_scores.py` |
| `segment_params/` | `SEGMENT_PARAMS` | `models/segment_params_refit.py` / `scripts/fit/fit_segment_params.py` |
| `segment_calibration/` | `SEGMENT_CALIBRATION` (partial) | `models/segment_calibration_refit.py` / same script |
| `qb_adjust/{pregame,sched}/` | `MARGIN_STACK`, `TOTAL_STACK` | `models/qb_adjust_refit.py` / `scripts/fit/fit_qb_adjust.py` |

Each directory holds `coefficients.json` (the candidate), `results.json` (protocol, input
sha256s, games per season, metrics) and a copy of `nflverse_manifest.json`.

**Shared checks** (in `models/refit_common.py`). The fitters refuse to run on inputs that fail any
of these:
- **Coverage.** Every completed REG/POST game in `games.csv` must have exactly one pbp row per
  team, with the same date and the same final score. The pbp must hold no extra games (only an
  in-progress holdout season may, and those games are counted and dropped).
- **Measured agreement.** The pbp and schedule finals match for all 2014-2026 games.
- **Replay tables.** They must cover exactly each season's completed games (2016-25: 267-285 per
  season), be on the joint path and come from one mode.
- **One outcome per game.**
- **Atomic publish.** Each output directory is staged and then swapped in.
- **Deterministic.** A second full run gave byte-identical output directories.

**Inputs.**
- nflverse cache `games.csv` and pbp 2014-25 (sha256 in each `results.json`).
- FG replay tables `bt_pregame` / `bt_sched`.
- For the out-of-sample segment-score check, the 2026 pbp fetched 2026-11-29 (sha256
  `99f21c7d...6d6f`; 168 completed 2026 games in the cached `games.csv`).

nflverse files are mutable. The sha256 values make drift detectable but do not pin the data.

**Point in time.**
- Segment-score features are EWMAs of each team's games dated strictly before the game.
- Segment outcomes (1Q/1H/FG points) come from pbp and are used only as labels.
- The FG projection is the `pregame` replay: data strictly before each week, and the last starter
  unless the QB is listed Out/Doubtful.
- Closing lines define calibration events only and are never model inputs.
- All train/test splits are by season.

## 1. `segment_score_coefs` (1H/1Q ridge team points)

**Protocol** (from `segment_score_coefs` and `docs/audits/SEGMENT_STATS_MODEL_2026-10-20.md`):
- Team-game rows from pbp 2015 onward, built with the production aggregator.
- Two team rows per game; 31 inputs (15 EWMA variables for offense and defense, plus `is_home`).
- Ridge on inputs standardized with sample sd (ddof=1, which reproduces the committed `is_home`
  scale of 0.500041); predictions floored at 0.
- Hyperparameters chosen on expanding walk-forward folds 2017-22 (fold S is fit on 2015..S-1).
- Production fit on 2015-2025.
- The original grid and selection metric are not documented. The grid used here is alpha
  {1, 10, 100, 1000, 10000} × half-life {3, 4, 6, 8, 12}.
- Pooled RMSE reproduces two of the three committed choices:

| Selection | Half-life | alpha h1 | alpha q1 |
| --- | --- | --- | --- |
| Committed | 6 | 100 | 1000 |
| Walk-forward RMSE (used) | 6 | 1000 | 1000 |
| Walk-forward MAE | 8 | 100 | 100 |

All of these choices are within 0.003-0.015 points of each other in walk-forward error. The first
16 games of 2015 have no prior game and are dropped, leaving 6,024 team rows for 2015-25. A variable a team has not
yet observed falls back to the league mean of rows dated strictly before the game. On this
data that never happens (0 filled values, 0 games dropped).

**Reproduction.** Committed hyperparameters, fit on 2015-25, compared with the committed
coefficients:

| | h1 | q1 |
| --- | --- | --- |
| Coefficient correlation | 0.991 | 0.997 |
| Same sign | 31 / 31 | 29 / 31 (the two flips are on terms below 0.002) |
| Max abs coefficient diff | 0.168 | 0.027 |
| Intercept (refit / committed) | 11.501 / 11.499 | 4.454 / 4.450 |
| Prediction diff, 2023-25 (mean / max abs, pts) | 0.103 / 0.50 | 0.022 / 0.10 |

The only material input drift is in the EPA and success-rate variables. Their mean is 0.011 today
against 0.0015 committed, and their sd is 0.089 against 0.103. The scoring and pace means match
within 0.02. This looks like an upstream nflverse pbp revision of EPA and success, but it cannot
be confirmed because the original inputs were not hashed.

**Holdout** (team-points MAE). The paired difference against committed is per game, with its
standard error:

| Period | Seg | Committed | Refit 2015-22 | Refit 2015-25 | Naive train mean | Refit 2015-25 − committed |
| --- | --- | --- | --- | --- | --- | --- |
| 2023-25 (855 games; committed in sample) | 1H | 5.323 | 5.350 | 5.325 | 5.559 | +0.001 ± 0.007 |
| | 1Q | 3.495 | 3.510 | 3.494 | 3.584 | −0.000 ± 0.001 |
| 2026 (168 games; out of sample for all) | 1H | **4.916** | 4.956 | 4.950 | 5.295 | +0.034 ± 0.018 |
| | 1Q | 3.462 | **3.444** | 3.458 | 3.531 | −0.004 ± 0.002 |

The margin and total MAE, RMSE and bias for each period are in `segment_scores/results.json`. For
2026 the model under-predicts 1H points by about 0.3 per team for both the committed and refit
coefficients.

## 2. `SEGMENT_PARAMS` (shares, residual SDs, rho)

**Protocol.**
- Prediction: the replayed served FG projection (`pregame`), with home = (total + margin) / 2 and
  away = (total − margin) / 2.
- Share: ratio of means per side. FG is fixed at 1.
- SD: sample sd of (segment points − share × predicted FG points). Rho: correlation of the home
  and away residuals.
- Train 2016-22 (1,906 games), test 2023-25 (855 games).
- The committed values were fit on "3,106 games 2015-2026" against an earlier stats-only
  projection. The replay starts in 2016, so that sample cannot be rebuilt exactly. The
  all-seasons fit (2016-25) is the closest analogue.

| Seg | Home share | Away share | Home SD | Away SD | Rho |
| --- | --- | --- | --- | --- | --- |
| 1H committed | 0.5244 | 0.4866 | 6.901 | 6.727 | −0.149 |
| 1H refit 2016-22 | 0.5157 | 0.4922 | 6.888 | 6.865 | −0.154 |
| 1H refit 2016-25 | 0.5142 | 0.4933 | 6.887 | 6.721 | −0.151 |
| 1Q committed | 0.2052 | 0.1861 | 4.450 | 4.221 | −0.164 |
| 1Q refit 2016-22 | 0.2029 | 0.1864 | 4.483 | 4.307 | −0.167 |
| 1Q refit 2016-25 | 0.2003 | 0.1892 | 4.435 | 4.241 | −0.163 |
| FG committed | 1 | 1 | 9.466 | 9.285 | 0.051 |
| FG refit 2016-25 | 1 | 1 | 9.408 | 9.333 | 0.038 |

**Reproduction.**
- The SDs and rho reproduce within about 0.02 (1H, 1Q) and 0.06 (FG).
- The shares differ. Against today's joint projection the 1H home share is 0.514-0.516, not
  0.524.
- The committed shares therefore over-project the home side and under-project the away side. On
  2023-25 they give a 1H margin bias (actual − projected) of −0.52 points; the refit shares give
  −0.19.

**Holdout, 2023-25, discrete Normal NLL** (paired refit − committed, per game):

| Seg | Home | Away | Margin | Total |
| --- | --- | --- | --- | --- |
| 1H | −0.0008 ± 0.0011 | +0.0020 ± 0.0012 | −0.0003 ± 0.0012 | +0.0004 ± 0.0004 |
| 1Q | −0.0001 ± 0.0004 | +0.0016 ± 0.0011 | +0.0006 ± 0.0008 | +0.0007 ± 0.0005 |
| FG | −0.0001 ± 0.0003 | +0.0003 ± 0.0005 | 0.0000 | +0.0003 ± 0.0002 |

All differences are within 2 SE. The test-period residual SDs (1H away 6.39, 1Q away 4.09) are
below both the committed and the refit values, so both are slightly conservative out of sample.

## 3. `SEGMENT_CALIBRATION` (partial)

**What can be fit.** Platt `sigmoid(a·logit(p_raw) + b)` on the production Monte Carlo
`P(side | no push)`:
- The Monte Carlo is `_simulate`/`_cond` with 10,000 draws, run with the committed
  SEGMENT_PARAMS on the `pregame` projection.
- Fit on 2023-24, holdout 2025, slope clamped ≥ 0, as documented.
- FG moneyline: event = home win, games with nflverse closing moneylines, ties excluded. All games
  had closes.
- Team totals, pooled home and away: synthetic line = floor(share × FG-close-implied team score)
  + 0.5. This is a benchmark line, not a sportsbook quote.

| Cell | Committed (a, b) | Refit (a, b) | 2025 holdout log loss: raw / committed / refit | n |
| --- | --- | --- | --- | --- |
| 1H team total | 0.2603, −0.0271 | 0.2520, −0.0258 | 0.7034 / 0.6928 / 0.6928 | 570 |
| 1Q team total | 0.0, −0.1826 | 0.0, −0.1936 | 0.7106 / 0.6906 / 0.6907 | 570 |
| FG moneyline | 0.9934, −0.0499 | 0.9091, −0.0269 | 0.6366 / 0.6351 / 0.6344 | 284 |
| FG team total | 0.1062, −0.0262 | 0.2946, −0.0502 | 0.7113 / 0.6940 / 0.6960 | 570 |

The 1H/1Q team-total calibration reproduces closely. FG moneyline is close. The FG team-total
slope does not reproduce (0.29 against 0.11), and the committed value scores better on the 2025
holdout. (The FG team-total slope is set to 0 separately by
`docs/decisions/ADR_CALIBRATION_SHRINK.md`.)

**What cannot be fit, and the missing input.** 1H/1Q spread and total need historical closing
two-way no-vig main-book 1H/1Q lines for 2023-2025:
- line plus both prices,
- same book and same snapshot,
- the main books in `MAIN_BOOKS`.

nflverse `games.csv` carries FG closes only, and the repo's odds cache holds only 2026
observations. 1H/1Q moneyline cannot be fit either, because the committed protocol reuses the
1H/1Q spread coefficients. These six cells are listed under `not_fit` in
`segment_calibration/coefficients.json`. Nothing was substituted for the missing lines.

**Diagnostic, not a candidate.** Calibrating the 1H/1Q moneyline Monte Carlo P directly against
outcomes needs no prices:

| Cell | Slope a | 2025 log loss: raw / committed (spread reuse) / direct | n |
| --- | --- | --- | --- |
| 1H moneyline | 1.27 | 0.6619 / 0.6877 / 0.6664 | 261 |
| 1Q moneyline | 1.45 | 0.6756 / 0.6904 / 0.6741 | 224 |

So the reused spread slopes (0.06 and 0.16) flatten moneyline probabilities that carry real
outcome information. This says nothing about edge against the market, and 1H/1Q stays gated.

## 4. `stats_qb_adjust` linear stacks

**Protocol.**
- OLS with an intercept: margin ~ `stacked` + `qb_value_diff`; total ~ `v3_total` +
  `qb_value_sum` + `backup_sum`.
- The inputs are the replayed values production computed on data strictly before each game.
- Train 2016-22 (the replay starts in 2016; the documented fit used 2015-22), test 2023-25.
- The QB-value hyperparameters (half-lives 16/4, replacement −0.05, shrink 50, backup rule) are
  not re-searched, because the replay records only the production configuration.
- A second fit, `oof_base`, uses out-of-fold joint bases from `joint_refit.refit`: the nested
  walk-forward stacked margin for 2019-22 and the out-of-fold v3 total for 2018-22. It is scored
  on the refit joint base.
- The replay's served values match the committed stack applied to the replay inputs (max diff
  0.001 margin, 0.007 total, from rounding).

| Stack | Margin: intercept / margin / qb_diff | Total: intercept / total / qb_sum / backup_sum |
| --- | --- | --- |
| Committed | 0.645 / 0.954 / 6.23 | 26.88 / 0.407 / 9.84 / −2.16 |
| Refit `pregame` | 0.330 / 1.045 / −2.27 | 5.79 / 0.860 / 6.66 / −0.72 |
| Refit `sched` | 0.491 / 0.947 / 5.26 | 5.64 / 0.877 / 6.61 / −1.00 |
| Refit `pregame`, OOF base | 0.687 / 0.926 / 1.51 | 14.71 / 0.680 / 10.12 / −1.22 |

**Reproduction.** Only the `sched` margin stack comes close (0.947 / 5.26 against 0.954 / 6.23).
No total stack reproduces the committed 0.407 shrink. The documented fit predates the QB identity
correction and the `cold` gating (`stats_qb_adjust` says those metrics must be revalidated). Its
base total was therefore not today's `v3_total`, and the original stack cannot be rebuilt from
repo inputs.

**Holdout, 2023-25, 855 games** (MAE in points; paired difference against the base projection):

| Mode | Market | Base | Committed stack | Refit stack | Close |
| --- | --- | --- | --- | --- | --- |
| `pregame` | Margin | **10.152** | 10.187 (+0.036 ± 0.030) | 10.166 (+0.014 ± 0.016) | 9.786 |
| `pregame` | Total | 10.364 | 10.342 (−0.022 ± 0.055) | **10.288** (−0.076 ± 0.033) | 10.120 |
| `sched` | Margin | 10.103 | 10.092 (−0.011 ± 0.029) | **10.085** (−0.018 ± 0.022) | 9.786 |
| `sched` | Total | 10.310 | 10.318 (+0.008 ± 0.058) | **10.291** (−0.019 ± 0.032) | 10.120 |

**Findings.**
- On point-in-time inputs the QB margin adjustment does not help: committed is 0.036 worse than
  the unadjusted stacked margin.
- The documented gains (margin 10.125 → 10.088, total 10.385 → 10.330) do not reproduce in either
  mode.
- The refit total stack is the one result beyond 2 SE: −0.076 ± 0.033 against base on `pregame`.
  It is still 0.17 points behind the close.
- With the refit joint base the same comparison gives −0.060 ± 0.032 (committed-base fit) and
  −0.008 ± 0.041 (OOF-base fit). The gain depends on fitting the stack on in-sample bases.

## Decision

1. **Keep every committed production constant.**
   - Segment scores: the refit is no better on 2026 out of sample (1H +0.034, 1Q −0.004).
   - SEGMENT_PARAMS: NLL is within noise.
   - SEGMENT_CALIBRATION: half of it cannot be refit, and the refit half matches or loses.
   - QB stacks: the only gain over the committed stack (refit total) is not robust to the OOF
     base.
2. **These fitters are now the source of truth for any refit of these constants.** Any change
   must come from `scripts/fit/run_segment_qb_refit.sh` on `pregame` inputs, with the regenerated
   `results.json` committed.
3. **Follow-ups worth a pre-registered test:**
   - Refit SEGMENT_PARAMS shares against the current joint projection (1H home 0.516, not 0.524),
     which removes most of the 1H margin bias.
   - Drop or refit the QB margin adjustment on point-in-time inputs.
   - Calibrate 1H/1Q moneyline directly instead of reusing the spread slopes.
   - Acquire archived 1H/1Q closing lines so that 1H/1Q spread and total calibration can be
     refit.

## Caveats

- **Segment scores.** The original hyperparameter grid and selection metric are unknown; RMSE
  reproduces two of the three choices. EPA and success inputs differ in level from the original
  fit (likely an nflverse revision). The committed coefficients are in sample for 2023-25, so
  only 2026 (168 games, season in progress) is out of sample for both sides.
- **SEGMENT_PARAMS.** The replay's 2016-22 projections are in sample for the committed joint
  coefficients (fit 2016-22), so train residual SDs can be optimistic. The original sample
  (2015-2026, an earlier projection) cannot be rebuilt.
- **SEGMENT_CALIBRATION.**
  - Six of the ten cells cannot be fit without archived 1H/1Q closing lines.
  - Team-total events use synthetic lines, as in the committed protocol, not sportsbook team
    totals.
  - The raw Monte Carlo seeds use nflverse game ids, not canonical ids.
- **QB adjust.** The QB-value hyperparameters are fixed at production values. The `pregame`
  starter is approximated as in the joint refit (last starter unless listed Out/Doubtful).
- **Upstream data.** Injury and QB inputs inherit the joint replay caveats: the final weekly
  injury report has no publication timestamp, and there is no archived weather.
