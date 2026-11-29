# ADR: Round-2 model fixes by pre-registered rules (QB stacks, 1H/1Q shares, 1H/1Q moneyline calibration, FG moneyline vs market)

Date: 2026-11-29 UTC

## Status

Accepted. The four rules below were committed and pushed before any real-data number was computed
with them:
- commit `56d96c0`: `src/gbsv_nfl/models/model_fixes_round2.py`;
- spec `docs/evaluation/model_fixes_2026-11-29/rules.json`.

Results are in `docs/evaluation/model_fixes_2026-11-29/REPORT.md`.

## Context

`docs/evaluation/segment_qb_refit_2026-11-29/REPORT.md` listed follow-ups that each needed a
pre-registered test:
- **QB margin adjustment.** It is 0.036 MAE worse than the bare stacked margin on point-in-time
  2023-25 inputs.
- **1H home share.** The committed 0.5244 is above its refit (0.514-0.516).
- **1H/1Q moneyline calibration.** It reuses the spread slopes (0.06 / 0.16), which flattens
  informative probabilities.
- **FG moneyline edge.** It is raw Normal minus the no-vig price, and was never tested against the
  market.

`ADR_CALIBRATION_SHRINK.md` set the pattern: commit the rule first, then score the test seasons
once.

## Pre-registered rules

These settings apply to all four rules:
- **SE.** max(paired iid SE, cluster-robust SE by (season, week), with the G/(G-1) factor).
- **Threshold.** z = 1.959964.
- **Seasons.** Train 2016-22, test 2023-25, on the pregame (point-in-time) replay.
- **Frozen values.** The rules score frozen pre-round-2 values (`PRE_ROUND2`), never the live
  constants.
- **Market data.** Closing lines and prices define events and benchmarks only.

### 1. qb_stack (MARGIN_STACK, then TOTAL_STACK)

- **Candidates.**
  - `committed`.
  - `drop`: serve the base projection (the stacked margin, the v3 total).
  - `refit_oof`: OLS on out-of-fold joint bases from `joint_refit.refit`.
- **Training rows.** Nested walk-forward `cal_stacked` 2019-22 for the margin, `oof_total`
  2018-22 for the total.
- **Metric.** MAE on the out-of-fold seasons after the first; `refit_oof` is scored walk-forward.
- **Choice.**
  - A candidate qualifies if mean(|err_K| − |err_drop|) + z·se < 0.
  - If none qualifies, serve drop. Otherwise serve the qualifier with the lower MAE; a tie goes to
    committed.
  - If `refit_oof` is served, it is fit on all out-of-fold rows.
- **Why default to drop.** Neither stack had an in-repo fitter, and its documented gains do not
  reproduce. A term earns its place by beating the simpler model.

### 2. segment_shares (1H/1Q home/away shares)

- **Fit.** Ratio-of-means shares on 2016-22, against the FG projection served after rule 1. The
  SDs and rho are unchanged.
- **Adopt** per segment unless, on 2023-25, either of these is worse:
  - any paired discrete-Normal NLL (home, away, margin, total), by more than z·se;
  - the absolute margin bias, by more than z·se(bias).

### 3. segment_ml_outcome_calibration (1H/1Q moneyline stats-only probability)

- **Form.** Slope-only sigmoid(a·logit(p_raw)) on the production analytic P(home leads | not
  tied).
- **Fit.** Walk-forward out-of-fold segment-ridge predictions for 2017-22, with the production
  hyperparameters, then the ADR_CALIBRATION_SHRINK positive-part shrink.
- **Adopt** per segment if 2023-25 log loss (ridge fit on 2015-22) beats the committed spread-reuse
  slope by more than z·se.
- **Scope.** This is a display probability only. The market-combination slope and the 1H/1Q edge
  gate are unchanged.

### 4. fg_moneyline_market

- **Form.** P(home win) = sigmoid(logit(p_close) + a·(logit(p_model) − logit(p_close))).
  - p_model = Normal(served margin after rule 1, 11.75).
  - p_close = the no-vig price from the nflverse closing moneylines.
- **Training rows.** Out-of-fold 2019-22. Ties and games without both moneylines are excluded.
- **Shrink.** a* = max(0, a_hat)·max(0, 1 − (z·se/a_hat)²).
- **Meaning.** a = 1 is the value served before this ADR; a = 0 is the market.

## Outcome (added after the one-time test)

| Rule | Training estimate | Decision | Served before (rollback) | Served now |
| --- | --- | --- | --- | --- |
| qb_stack margin | committed −0.014 ± 0.032, refit +0.149 ± 0.056 vs drop | drop | 0.644964 / 0.954268 / 6.230461 | 0 / 1 / 0 |
| qb_stack total | committed −0.029 ± 0.055, refit +0.108 ± 0.053 vs drop | drop | 26.882434 / 0.406899 / 9.836012 / −2.159153 | 0 / 1 / 0 / 0 |
| segment_shares 1H | 0.5175 / 0.4814 | adopt (test non-inferior) | 0.5244 / 0.4866 | 0.5175 / 0.4814 |
| segment_shares 1Q | 0.2036 / 0.1822 | adopt (1Q margin NLL +1.89 SE, under the bar) | 0.2052 / 0.1861 | 0.2036 / 0.1822 |
| 1H moneyline outcome slope | a_hat 1.002, se 0.107 → 0.9573 | adopt (−0.028 ± 0.008 log loss) | spread reuse 0.0601 (MC) | 0.9573 (analytic, display only) |
| 1Q moneyline outcome slope | a_hat 1.044, se 0.203 → 0.8934 | adopt (−0.012 ± 0.004) | spread reuse 0.1569 (MC) | 0.8934 (analytic, display only) |
| FG moneyline market slope | a_hat 0.009, se 0.145, CI −0.28 to 0.29 → 0 | shrink to 0 | 1.0 (raw Normal) | 0.0 |

- **sched sensitivity.** The hindsight `sched` replay gives the same choices.
- **FG cover/over slopes.** With the new projection they still shrink to 0: cover a_hat 0.274
  (se 0.213), over −0.052 (se 0.253).
- **QB-change subgroup.** This check is report-only; it was requested after the result and is not
  part of the rule.
  - In the 333 test games where either team's pregame QB changed, no difference exceeds 1.96 SE.
  - The dropped margin sits closer to the close than the committed one did (2.72 against 2.95
    points).
  - Details are in the REPORT.

## Consequences

**FG projection.**
- The served margin is the joint stacked margin. The served total is the v3 total, so the slope
  goes from 0.407 to 1 and the intercept is dropped.
- The QB inputs are still computed and published, with weight 0 (`qb_adjust.stack_rule`,
  `stack_status = STACK_DROPPED_NO_OUT_OF_FOLD_EVIDENCE`).
- The served roof effect (TEN@DAL) is now 4.363 points instead of 1.775.
- FG spread, total and team-total value probabilities were already the market (slope 0), so no
  edges appear.

**1H/1Q.**
- The new shares apply only when direct ridge scores are unavailable.
- The outcome-calibrated moneyline probability is published as `stats_home_win_prob` (flat rows)
  and `stats_outcome_calibrated_prob` (blocks). It is also `home_win_prob` when there is no two-way
  price.
- Edges stay withheld.

**FG moneyline.**
- `value_home_win_prob` is the no-vig price. Moneyline edges are 0 and fire is 1.
- `value_signal_status.moneyline` is `NO_SIGNAL_BEYOND_MARKET`, and the canonical rating is null
  with that reason.
- `moneyline_best_edge_side` is named only for a positive edge; otherwise `board_sides` publishes
  the projection side.
- `home_win_prob` stays the stats-only Normal, because the card and accuracy tracking read it.
- The card prices FG moneyline at the market: edge 0, `calibration_slope` 0, with the raw value
  kept as a diagnostic.

**Unchanged:** market-combination slopes, 1H/1Q gating, staking (PASS) and the eligibility gates.

**Rollback.**
- Restore the "Served before" values. They are in comments in `stats_qb_adjust`,
  `board_preview_segments` and `stats_joint_coefs`.
- Remove `SEGMENT_OUTCOME_CALIBRATION`.
- Tests opt into the old FG moneyline edge with the `pre_round2_fg_moneyline` fixture.

**Re-entry.** A stack, share or slope changes again only by re-running these rules on training
out-of-fold rows, with the evaluation committed.

**Side effect on older evaluations.** `joint_refit._served_margin` and `segment_calibration_refit`
read the live constants. Re-running the earlier calibration-shrink or segment/QB refit scripts
therefore no longer reproduces their published numbers. Their tests pin the committed JSON.

## Owner override (2026-11-29)

The owner restored the pre-shrink slopes so the dashboard shows fire ratings again:
- `CAL_COVER` a = 0.31386;
- `CAL_OVER` a = 0.03268;
- `SEGMENT_CALIBRATION` FG team total = 0.1062, with its fire thresholds;
- `CAL_MONEYLINE_MARKET` a = 1.0.

The live calibration label is `platt_walk_forward_2018_2022` again.

**The evidence is unchanged.** The pre-registered rules still give slope 0, recorded in the
results JSON and in the `*_SHRUNK` constants. On 2023-25, the restored ratings lost to the closing
line:
- cover, fire ≥ 2: 47.8% covered, −8.7% flat;
- FG moneyline, edge ≥ 0.02: 44.8% won, −6.8% flat.

The fire gate still marks these ratings research only. They are not validated against the market,
and staking stays PASS.

**Undoing the override.** Set the constants back to the `*_SHRUNK` values. The slope-0 behaviour
stays covered by the `shrunk_calibration` test fixture.

The QB-stack, segment-share and 1H/1Q moneyline decisions are not affected.
