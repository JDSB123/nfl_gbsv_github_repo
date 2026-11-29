# ADR: Shrink calibration slopes toward zero by a pre-registered rule

Date: 2026-11-29 UTC

## Status

Accepted. The rule in "Pre-registered rule" was committed (code constants in
`src/gbsv_nfl/models/calibration_shrink.py` and this section) before the 2023-25 test seasons
were scored with it. Results are recorded in
`docs/evaluation/calibration_shrink_2026-11-29/REPORT.md`.

## Context

The board turns the stats projection into a value probability with

    P_value = sigmoid(logit(P_market_no_vig) + logit(p_stats))

where `p_stats = sigmoid(a * edge / sd)` for FG spread/total (`stats_joint_coefs.CAL_COVER` /
`CAL_OVER`) and `p_stats = sigmoid(a * beta * logit(p_raw))` for the segment markets
(`board_preview_segments.SEGMENT_CALIBRATION`, `MC_TO_ANALYTIC_BETA`). The slope `a` is the
only thing that moves a price away from the market. With `a = 0` the value probability is the
market probability, the edge is zero and fire is 1.

The joint refit (`docs/evaluation/joint_refit_2026-11-28/REPORT.md`) showed, on 2023-25
point-in-time replay, that the closing line beats the stats model on margin and total MAE, that
the edge-sign hit rate against the close is 49-50%, and that cover/over log loss is at or worse
than a coin flip. The fitted slopes also moved a lot between fits (cover 0.314 / 0.198 / 0.136,
over 0.033 / 0.188 / 0.409). The committed slopes were fitted by a research script that is not
in the repo, so their standard errors are unknown.

A slope picked as a point estimate, with no account of its sampling error, publishes edges the
evidence does not support. Edges against the close must not be presented as betting value
unless the data say the model knows something the close does not.

## Pre-registered rule

Fixed before the 2023-25 seasons were scored with it. Nothing below may be tuned on 2023-25.

1. **Estimate.** For each market, fit the slope-only Platt slope `a_hat` by maximum likelihood
   on walk-forward **out-of-fold** rows from the training seasons only, from the in-repo refit
   on point-in-time (`pregame`) replay inputs (`gbsv_nfl.models.joint_refit.refit`):
   - FG cover: nested walk-forward stack, folds 2019-22, `edge = served margin - close`,
     `sd = 11.75`, pushes excluded.
   - FG over: folds 2018-22, `edge = served total - close`, `sd = 13.5`, pushes excluded.
   - FG team totals (the only `SEGMENT_CALIBRATION` entry the repo has inputs for; see
     "Segments"): folds 2019-22, home and away team score from the same OOF served margin and
     total, against a **derived** line (the half point nearest the close-implied team score,
     `(total_line +/- spread_line) / 2`, rounded to x.5), `x = logit(Normal(pred - line,
     sigma_team))`, `sigma_team = 9.3755` (`_sigmas("fg")["team"]`). The derived line is a
     benchmark, not a sportsbook quote, exactly as in the original 2023-24 fit.
2. **Standard error.** `se = max(se_fisher, se_cluster)`: the observed-information SE at
   `a_hat`, and a cluster-robust sandwich SE with clusters = (season, week) (games in a week
   share league-wide shocks; home and away team totals of one game are in the same cluster),
   with the `G / (G - 1)` small-sample factor. The larger one is used.
3. **Shrink.** Positive-part shrinkage with the two-sided 95% critical value
   `z = 1.959964`:

       a* = max(0, a_hat) * max(0, 1 - (z * se / a_hat)^2)

   - `a* = 0` exactly when the 95% interval for `a` includes 0 (`|a_hat| / se <= z`) or when
     `a_hat < 0` (a slope that says the model is anti-informative is not served as a reversed
     signal).
   - Above the threshold the slope is shrunk continuously, so a small change in the data
     cannot flip a market from "no signal" to the full point estimate.
   - As evidence grows (`se -> 0`) `a* -> a_hat`.
4. **Serve.** Production takes `a*`. For segment entries, `SEGMENT_CALIBRATION` stores a slope
   on the Monte Carlo probability, so the served constant is `a* / beta` (0 stays 0). The old
   value is kept in a comment and in this ADR for rollback.
5. **Score once.** Then score 2023-25 once, for committed versus shrunk slopes, with the
   committed (served) projection: log loss and Brier of the stats-only calibrated probability
   (vs coin) and of the market-anchored value probability (vs the close's two-way no-vig),
   edge-sign hit rate against the close, the number of games that would get fire >= 2
   (`edge >= 0.02`) or a tracking lean (`edge >= MIN_TRACKING_EDGE = 0.03`), their hit rate and
   their flat-stake return at the closing price. The test result does not feed back into
   `a*`.

### Why this rule

- **Asymmetric cost.** A false edge is published as a value rating against a price with about
  4.5% juice; a missed real edge costs nothing on a research board. The rule should default to
  "no information beyond the market" and require evidence to leave it.
- **Positive-part shrinkage rather than a hard threshold.** "Zero unless the 95% CI excludes
  0" is the same zero region, but above it serves the raw point estimate, which jumps. The
  positive-part form (James-Stein style, with `z^2 * se^2` in place of `se^2`) is continuous
  and still returns `a_hat` when the slope is precisely estimated.
- **The larger SE.** NFL games within a week are not independent draws; the sandwich SE
  guards against understated Fisher SEs, and taking the max never makes the rule less
  conservative.
- **OOF only.** The committed slopes have no in-repo fitter and no SE. The refit's walk-forward
  OOF edges are the only training-season edges that are out of sample, and they are what the
  refit protocol already uses for its own slopes.

## Segments

`SEGMENT_CALIBRATION` (fit on 2023-24 Monte Carlo probabilities; no fitter in the repo):

| Entry | Inputs in repo? | Action |
| --- | --- | --- |
| `fg` / `team_total` | Yes: replay projections, nflverse closes and final scores (derived line, as the original fit) | Re-estimated with the rule above |
| `fg` / `moneyline` | nflverse moneyline closes exist, but this entry reaches no published field: `align_fg_win_probs` overwrites the FG win probability and ML edges with the Normal public margin | Left unchanged; documented |
| `1h` / `1q` (spread, total, moneyline, team totals) | No: historical 1H/1Q prices (the 2023-24 closing two-way main-book lines the original fit used) and the fitter are not in the repo; nflverse has no period lines | Left unchanged. Their edges are withheld anyway (`GATED_SEGMENTS`, `NO_SKILL_SEGMENTS`) |

## Outcome (added after the one-time test)

The rule above was committed first (commit `5c92194`); the numbers below came after it.

| Slope | a_hat (OOF) | se | 95% CI | a* | Served before (rollback) | Served now |
| --- | --- | --- | --- | --- | --- | --- |
| FG cover `CAL_COVER["a"]` | 0.198 | 0.224 | -0.241 to 0.637 | 0 | 0.31386 | **0.0** |
| FG over `CAL_OVER["a"]` | 0.188 | 0.238 | -0.279 to 0.655 | 0 | 0.03268 | **0.0** |
| FG team totals `SEGMENT_CALIBRATION[("fg","team_total")]` | -0.005 | 0.111 | -0.224 to 0.213 | 0 | (0.1062, -0.0262) | **(0.0, -0.0262)** |

- **Sensitivity.** The `sched` replay (hindsight inputs) also gives 0 for all three: z is 0.55,
  1.57 and 0.77.
- **The 2023-25 test supports the result.** The committed cover slope put 245 of 836 games at
  fire >= 2. They covered 47.8% and returned -8.7% flat at the closing price, and the value log
  loss was 0.6945 against 0.6934 for the close. With a = 0 the value probability is the close
  itself.
- **Full numbers.** See `docs/evaluation/calibration_shrink_2026-11-29/REPORT.md` and
  `results.json`.

## Consequences

**Pricing.**
- **FG spread/total and FG team totals.** The value probability equals the displayed book's
  two-way no-vig. Every edge is 0, the headline and legacy fire is 1, and the canonical
  `fire_ratings` rating is `null` with reason `NO_SIGNAL_BEYOND_MARKET`.
- **No lean.** `lean_vs_market_side` is `null`, and `best_edge_side` is published only for a
  positive edge. The projection side is still published as a direction (`projected_spread_side`,
  `board_sides` with basis `projection_vs_line`).

**Labels in published payloads.**
- `calibration_method` is now `platt_oof_shrunk_v1_2026_11_29` (FG, and the FG team-total
  blocks).
- Also published: `spread_calibration_slope`, `total_calibration_slope`, `value_signal_status`,
  and the slopes in the Platt diagnostics.

**Pick card.**
- FG spread, total and team-total cells carry `calibration_slope`.
- At slope 0 the card prices them at the market: edge 0, side = the projection side, decision
  never LEAN or BET.
- The raw Normal stays as `raw_normal_p_model_pick_diagnostic`.

**Unchanged.**
- 1H/1Q slopes; their edges are already withheld.
- The FG moneyline entry, which no published field reads.
- Projections, staking (`PASS`) and eligibility gates.

**Rollback.** Restore the values in the "Served before" column and the label
`platt_walk_forward_2018_2022`. `tests/conftest.py::pre_shrink_calibration` applies exactly
these values for the positive-slope mechanics tests.

**Re-entry.** A slope can become positive again only through this rule: a re-estimate on
training-season OOF rows that clears `z > 1.96` after shrinkage, with the evaluation committed.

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
