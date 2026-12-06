# Model Outputs Data Contract v2

**Domain:** Modeling
**Serving schemas:** `nfl-pick-card-v2`, `nfl-fetch-v2`

## Invariant

Every pipeline run evaluates exactly 15 targets per game:

| Segment | Moneyline | Spread | Total | Away team total | Home team total |
| --- | --- | --- | --- | --- | --- |
| FG | `home_win` | `home_cover` | `over` | `away_team_total` | `home_team_total` |
| 1H | `home_win_1h` | `home_cover_1h` | `over_1h` | `away_team_total_1h` | `home_team_total_1h` |
| 1Q | `home_win_1q` | `home_cover_1q` | `over_1q` | `away_team_total_1q` | `home_team_total_1q` |

Missing, unpromoted, stale, or unquoted targets remain explicit `DATA_QUALITY_BLOCK` rows.
No target is omitted and no unsupported target is replaced with another segment.

## Classification predictions

Moneyline rows contain:

- `game_id`, `target`, `fold_id`;
- `p_raw`, `p_calibrated`, `side`;
- `actual` (`null` for unplayed games; strict JSON never writes `NaN`);
- `train_positive_rate`, `train_row_count`;
- `market_home_prob_novig`, `market_anchor_column`, and `market_anchor_source`;
  the column must match the target (`market_home_prob_novig` for FG,
  `market_home_prob_novig_1h` for 1H, and `market_home_prob_novig_1q` for 1Q);
- `model_feature_family`, count, and exact columns;
- `model_quality` and `model_quality_blockers`;
- `clv=null` unless the strict same-book CLV evaluator has qualifying evidence.

Promotion requires sample depth, valid probabilities, acceptable log loss, positive skill over
the fold's training-rate baseline, and—for moneyline targets—positive walk-forward skill over
the no-vig market baseline. Failure yields `walk_forward_logistic_stub`.

The moneyline blend uses the matching segment market probability only when it exists. If that
direct anchor is absent, `p_calibrated` remains the model-only probability; it must not use a
fabricated 0.5 value or a different segment's FG market price.

## Continuous outcome predictions

Spread, game-total, and team-total rows use leakage-safe walk-forward RidgeCV models:

- spreads model home scoring margin;
- totals model combined points;
- home/away team totals model that team's points directly;
- `mu` is the predicted continuous outcome;
- `sigma` is training-residual uncertainty;
- `ridge_alpha` is selected inside each training fold;
- `line_used` is optional in artifacts and is never fabricated;
- `line_source`, `line_bookmakers`, `line_observation_ids`,
  `line_provider_timestamp_utc`, `line_ingested_at_utc`, and
  `line_provenance_complete` describe the line used to price the row;
- serving derives cover/over probabilities at the modal direct two-sided sportsbook line;
- integer lines use continuity correction and expose `p_push`.

Promotion requires minimum rows, positive RMSE skill over the fold training mean, plausible
one-sigma coverage, and a positive paired MSE improvement lower bound at 95% confidence.
This establishes score-prediction quality, **not** a sportsbook market edge. Failure yields
`walk_forward_ridge_stub`.

`schedule_close` is an historical reference, not a direct sportsbook quote. It is retained as a
separate line source with empty direct-quote provenance and cannot support a claim of observed
same-book market edge.

Team-total lines are always direct `away_team_total` or `home_team_total` quotes. They are never
derived algebraically from spread and game total.

## Model quality artifact

`data/pipeline/<date>/model_quality.json` contains per target:

- `model_kind`;
- `model_quality`;
- `quality_blockers`;
- `prediction_count`, `fold_skip_count`;
- machine-readable `metrics`:
  - classification: model/constant/market log loss, skill, Brier, ECE;
  - regression: model/training-mean RMSE, skill, MAE, one-sigma coverage, paired MSE gain and its
    95% lower bound, priced-line count, direct-provenance-complete line count, and
    schedule-close line count.

A green test run does not promote a model; the artifact metrics do.

`candidate_v2_ridgecv_market_anchor` (and later point-in-time family versions) must not
be interpreted as market-relative validation. Until a pre-registered market-relative
method exists, regression prediction rows retain their direct-quote diagnostics but
cannot emit a research `LEAN`; serving returns `DATA_QUALITY_BLOCK` when their raw edge
would otherwise qualify.

Rows whose `model_feature_columns` include a known schedule-derived QB, coach, or referee
identity feature without verified publication timing are also blocked. Such source fields may
remain in feature artifacts for audit but cannot enter a pre-event model.

## Pre-event input-policy compatibility

Every prediction row emitted by a current producer must declare:

- `model_input_policy_version`: the exact pre-event eligibility policy used to build the
  model input frame;
- `model_variant`: the exact configured estimator route for the target, such as
  `independent:curated_ridge`.

`model_quality.json` and `pipeline_run.json` also record the input-policy version; the pipeline
manifest records the complete target-to-variant mapping. Serving requires both the exact active
input-policy version and the active configured variant. A missing or mismatched value produces an
explicit `DATA_QUALITY_BLOCK`; it is not treated as a compatible legacy artifact.

Public diagnostics retain the reason and non-sensitive audit metadata for a blocked artifact, but
redact its probability, distribution, and line values. This prevents an obsolete or unsafe model
score from being displayed as current evidence while preserving enough detail to remediate it.

Changing the pre-event eligibility policy invalidates prior model-variant adoption evidence. A
joint or full-feature route can return only after a new bake-off under the current
`model_input_policy_version` records the required target-specific evidence.

## Offline replay backtests

`gbsv-nfl models offline-backtest` is a network-free evaluation path. It requires an explicit
manifest mapping every requested season and source (`schedule`, `team_stats`, `injuries`, and
`period_boxes`) to a content-addressed local raw payload. The loader verifies each decompressed
SHA-256 before provider normalization and records those references plus local odds/weather-store
hashes in `backtest_report.json`. Its artifacts are evaluation-only and cannot promote, stake, or
deploy models.

## CLV

`same_book_two_sided_clv()` requires:

1. one bookmaker;
2. two distinct pre-kickoff timestamps;
3. both sides at each timestamp;
4. identical comparable lines for spread/total markets.

Signed CLV is `close_no_vig_probability - open_no_vig_probability` for the selected side.
Changed lines are reported unavailable because no line-value equivalence is assumed. Cross-book
averages and single-sided prices are not CLV.

Both the provider timestamp and the local ingestion timestamp must be pre-kickoff. This keeps a
late backfilled historical print from being treated as information available before the event.

## Pick-grade price references

Research-card unit accounting uses the card's `selected_price` when available.
`selected_price_source=median_consensus_book_price_at_line_used` denotes a
contemporaneous consensus-derived reference at the selected line, not an executable
single-book price; its resulting grade is explicitly marked `price_assumed=true`.
Only the legacy stored-moneyline fallback is marked as a non-assumed price. When no
reference exists, non-moneyline grading uses the labelled `-110` default assumption.
This preserves realized-outcome comparability without presenting a derived consensus
price as a sportsbook quote.

Grade summaries separate `units_stored_moneyline_price`,
`units_consensus_price_reference`, and `units_default_assumption`; their legacy
aggregate `units_assumed_price` is not evidence that every assumed-price grade used
the `assumed_price_american` fallback. `price_source_counts` makes this provenance
auditable per report.

## Joint score models

A single joint-score invocation is coherent across all five cells of its segment. A target that
uses a `joint:*` learner by itself is a target-specific estimator, not a claim that the complete
served segment is coherent. A segment may make that claim only when all five persisted cells are
from the same compatible joint invocation; see
[ADR_SEGMENT_LEVEL_JOINT_MODEL_ADOPTION.md](../decisions/ADR_SEGMENT_LEVEL_JOINT_MODEL_ADOPTION.md).

### Dashboard score projection contract

`nfl-model-diagnostics-v1` includes `games[].score_projection`. It is deliberately separate from
the 15-cell market board and is not a staking, `LEAN`, or market-price payload.

- `score_projection.available` and `score_projection.coherent` are true only when **every** 1Q,
  1H, and FG segment passes the segment contract below.
- `score_projection.segments[]` always includes 1Q, 1H, and FG. A segment is available only
  when all five of its active target rows:
  1. match the current input policy and active production route;
  2. use the same `joint:<learner>` route and score-model feature family;
  3. carry equal, finite `joint_score` metadata (`mu_home`, `mu_away`, `sigma_home`,
     `sigma_away`, `rho`);
  4. have a candidate-quality result with no target-level quality blockers.
- A valid segment publishes `home_expected_points`, `away_expected_points`,
  `total_expected_points`, `margin_expected_points`, `model_route`, feature family, and
  target-level quality metadata.
- An unavailable segment publishes a machine-readable `source_status`, the fixed reason
  “No validated coherent score projection is available from the active target models.”, and
  `null` for every numeric score. Independent spread, total, team-total, and moneyline means
  must never be reconciled, rounded, or displayed as a score forecast.

The active current-policy routes are independent curated estimators, so the current production
surface correctly reports score projections as unavailable. Evaluation-only joint or PBP values
cannot change this state.

### Board public projection contract (`predictions/latest.json` / `board.json`)

The served board publishes **one** coherent FG projection per game. After residuals,
`publish_public_projection` overwrites `ensemble` score fields from analytic
`home_margin` + `total` at a single precision (1 decimal):

- `ensemble.home_points` / `away_points` / `home_margin` / `total` / `home_spread`
- Invariant: `home_spread == -(home_points - away_points)` and
  `home_points + away_points == total`, `home_points - away_points == home_margin`
- Raw Monte Carlo score means (and the pre-round analytic values) are stashed under
  `ensemble.diagnostics` (`monte_carlo_*`, `analytic_*`) — not public board fields

`games[].preview` mirrors that projection and labels the market lean separately:

| Field | Meaning |
| --- | --- |
| `predicted_*` / `model_margin` / `model_total` / `model_spread` | Coherent model projection |
| `lean_vs_market_spread` / `market_home_spread` | Posted market home spread |
| `projected_spread_side` | Cover side the projection points to vs the market line (a direction, not a value call) |
| `lean_vs_market_side` | Same side, published only when the spread's live calibration slope is > 0; `null` when the slope is 0 (2026-11-29: no lean without a calibrated signal) |
| `spread_calibration_slope` / `total_calibration_slope` | Live slope `a` of `stats_joint_coefs` CAL_COVER / CAL_OVER (2026-11-29: both 0, `docs/decisions/ADR_CALIBRATION_SHRINK.md`) |
| `value_signal_status` / `value_signal_unavailable_reason` | `{spread, total, moneyline}` -> `CALIBRATED` or `NO_SIGNAL_BEYOND_MARKET` (slope 0: value probability == market no-vig, edge 0, fire 1, canonical rating `null`). `moneyline` since 2026-11-29 |
| `home_win_prob` / `away_win_prob` / `home_win_prob_method` | Stats-only FG win probability, Normal(public margin, 11.75) (`normal_public_margin`). Since 2026-11-29 it is not the moneyline value probability; the pick card still reads it as the stats probability |
| `value_home_win_prob` / `value_away_win_prob` / `moneyline_calibration_slope` / `moneyline_calibration_method` | 2026-11-29 (`docs/decisions/ADR_MODEL_FIXES_ROUND2.md`): FG moneyline value probability `sigmoid(logit(m) + a * (logit(home_win_prob) - logit(m)))`, `m` = two-way no-vig, `a` = `stats_joint_coefs.CAL_MONEYLINE_MARKET` (live 0: exactly the no-vig price; rollback 1: the raw Normal). Method `fg_ml_market_relative_oof_shrunk_v1_2026_11_29`. `null` without a two-way price |
| `home_ml_edge_prob` / `away_ml_edge_prob` / `moneyline_best_edge_side` | Value probability minus the no-vig price (0 at slope 0; until 2026-11-29 raw Normal minus price). `moneyline_best_edge_side` names only a positive edge, else `board_sides` publishes the side where `home_win_prob` sits against the price (basis `projection_vs_line`). The canonical moneyline rating is `null` with reason `NO_SIGNAL_BEYOND_MARKET` |
| `{home,away}_team_total_{calibration_method,calibration_slope,value_signal_status}` | Same for FG team totals (`SEGMENT_CALIBRATION` fg/team_total slope 0 since 2026-11-29) |
| `home_cover_prob` / `over_prob` | **Value probability** (2026-11-28): `sigmoid(logit(market two-way no-vig) + logit(p_calibrated))`, where `p_calibrated` is the walk-forward Platt map of the points edge (`stats_joint_coefs` CAL_COVER / CAL_OVER, b=0). Unconditional: `× (1 - push)`, push mass from Normal(edge, residual SD). Without a two-way price it is `p_calibrated`. See `board_pricing.market_anchored_prob` |
| `*_edge_prob` / `best_edge_prob` | Value probability minus the same book's no-vig probability, both conditional on no push. Sign always equals projection minus line; exactly 0 when the calibration slope is 0. `best_edge_side` / `best_edge_prob` name only a positive edge (a 0 edge leaves the side to `board_sides`, basis `projection_vs_line`) |
| `stats_calibrated_home_cover_prob` / `stats_calibrated_over_prob` | Calibrated stats-only P(side \| no push), before the market combination |
| `raw_normal_home_cover_prob_diagnostic` / `raw_normal_over_prob_diagnostic` | Uncalibrated Normal(projection - line, sigma), P(side \| no push): diagnostic only, overconfident |
| `calibration_method` / `probability_source` / `probability_combination` | `platt_oof_shrunk_v1_2026_11_29` (until 2026-11-29: `platt_walk_forward_2018_2022`) / same / `market_logit_plus_calibrated_stats_signal` |
| `segments.*.{stats_calibrated_prob, raw_normal_prob_diagnostic}` | Segment equivalents: slope-only `SEGMENT_CALIBRATION` signal (`segment_platt_logit_slope_2023_24`) combined with the market the same way |
| `segments.{1H,1Q}.{stats_home_win_prob, stats_away_win_prob, stats_win_prob_method, stats_win_prob_calibration_slope}` | 2026-11-29 (`docs/decisions/ADR_MODEL_FIXES_ROUND2.md`): stats-only P(home leads at the end of the segment \| not tied), calibrated to outcomes (`SEGMENT_OUTCOME_CALIBRATION`, slope on the analytic logit, method `segment_ml_outcome_platt_oof_2017_22_shrunk_v1`). A display number, never an edge. Internal blocks carry it as `stats_outcome_calibrated_prob` / `outcome_calibration_{slope,method}` (null for other cells) |
| `segments.{1H,1Q}.home_win_prob` | Value probability. With a two-way price: unchanged (market log-odds plus the `SEGMENT_CALIBRATION` moneyline signal). Without one (2026-11-29): the outcome-calibrated `stats_home_win_prob` instead of the flattened spread-reuse signal; `calibration_method` then says `segment_ml_outcome_platt_oof_2017_22_shrunk_v1` and `probability_combination` `stats_only_outcome_calibrated_no_two_way_price`. 1H/1Q edges stay withheld |
| `fire_ratings` / `segments.{1H,1Q}.fire_ratings` | **Canonical fire rating per market** (see "Fire rating contract" below) |
| `fire_rating` (headline), `moneyline_fire_rating`, `{home,away}_team_total_fire_rating` | **Deprecated** (2026-11-22). Legacy gated value: the canonical rating when `official_eligible`, else 1. The headline is the larger of spread and total |
| `research_fire_rating`, `research_moneyline_fire_rating`, `research_{home,away}_team_total_fire_rating` | **Deprecated** (2026-11-22). Legacy ungated value. The headline `research_fire_rating` is the larger of spread and total, so it is not the total's (or the spread's) own rating. 1H/1Q keep 1 when the edge is withheld |
| `prediction.components.joint.qb_adjust.{stack_rule, stack_status}` | 2026-11-29 (`docs/decisions/ADR_MODEL_FIXES_ROUND2.md`): `model_fixes_round2_v1_2026_11_29` / `STACK_DROPPED_NO_OUT_OF_FOLD_EVIDENCE`. The `stats_qb_adjust` stacks are the identity, so `qb_adjust.margin` / `total` equal `stacked_margin` / `v3_total`; the QB inputs (`qb_value_diff`, `qb_value_sum`, `backup_sum`) are still published with weight 0 |
| `qb_resolution_method` | Team -> how its QB was resolved: `nflverse_schedule`, `last_start`, `depth_chart_healthy_qb_after_unavailable_<source>`, `<source>_depth_qb1_unavailable`, `blocked_healthy_qb_conflict`, `unresolved_no_healthy_qb`, `unresolved_no_qb_source` |
| `qb_sources_discarded` | `[{team, source, qb, reason[]}]`: QB picks discarded because that QB is IR/Out/Doubtful/PUP/suspended/inactive; `reason` lists the evidence (`espn_injuries:*`, `espn_roster:*`, `nflverse_injuries:*`) |
| `preview.diagnostics.platt_*` | Platt-shrunk probs — diagnostics only |
| `market_comparison.platt_diagnostics` | Same Platt block (`method` = the live label, `slopes`); `calibrated` is a backward-compatible alias |
| `market_comparison.{spread_lean,total_lean}` / `lean_basis` / `value_signal_status` | Projection direction vs the line (`lean_basis: projection_vs_line`), not a value call; `value_signal_status` as on the preview |

Pick-side logic (projected score vs displayed market line) and upstream model math are unchanged.

#### Fire rating contract (2026-11-22)

One rating per market, computed one way; gating is a status flag, not a second rating.
`preview.fire_ratings` (FG) and `preview.segments.{1H,1Q}.fire_ratings` map each of
`spread`, `total`, `moneyline`, `home_team_total`, `away_team_total` to:

| Field | Meaning |
| --- | --- |
| `rating` | `board_pricing.fire(edge_prob)` for a **positive** edge: >=0.08 -> 5, >=0.06 -> 4, >=0.04 -> 3, >=0.02 -> 2, else 1. `null` when the edge is <= 0 (`NO_POSITIVE_EDGE`) or there is no servable edge |
| `side` | The side the projection picks on the displayed line (`*_best_edge_side`) |
| `edge_prob` | Calibrated model P(side \| no push) minus the two-way no-vig market P on that line and book |
| `status` | `OFFICIAL_ELIGIBLE` (the pick path's gate `fire_eligibility.fire_gate` passes), `LIVE` (owner decision 2026-12-05: withheld only for model validation and served as a live pick at rating >= 2, moneyline >= 3 per the owner's 2026-12-06 decision; extra fields `live_pick`, `stake_type` = `paper`, `stake_units`, `validated_vs_market` = `false`, `validation_status`), `RESEARCH_ONLY` (the gate withholds the market and live fires are switched off with `GBSV_NFL_FIRES_LIVE=false`), `UNRATED` (`rating` is `null`) |
| `official_eligible` | `status == "OFFICIAL_ELIGIBLE"`. Eligibility is not a bet: staking stays `PASS`, and official bets come only from `/api/nfl/picks` |
| `reason` | `null` when eligible. Gate codes: `VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`, `REQUIRES_REVALIDATION`, `MODEL_QUALITY_STUB`. Unrated codes: `NO_VALIDATED_SKILL`, `QB_DATA_QUALITY_BLOCK`, `WEATHER_DATA_QUALITY_BLOCK`, `STALE_QUOTE_GT_24H`, `NO_POSITIVE_EDGE`, `NO_SIGNAL_BEYOND_MARKET` (calibration slope 0: the model adds nothing to the price), `NO_LINE`, `NO_PREDICTION`, `PROJECTION_ON_LINE`, `NO_TWO_SIDED_PRICE` |
| `label` | Display text for the status and reason, e.g. "Research only: model not proven against the line" |

- `preview.fire_ratings_schema` = `fire_ratings_v1`; `preview.fire_rating_method` states the formula.
- **Why:** before this, every market had two numbers (gated "official" fire, 1 for every
  stats-derived market, and ungated "research" fire), and spread and total shared the headline
  bucket, so a total row could show the spread's rating (NYJ@LAC 2026-11-22: spread edge 5.6%
  -> 3, total edge 1.4% -> 1, but both rows showed research 3).
- **Side vs edge (2026-11-22 follow-up):** the side is the projection vs the displayed line
  (pick rule, unchanged). Its probability edge can still be <= 0 when the price is shaded past
  the projection (MIN@SF spread: projection 0.4 pts over -3.5, edge -0.0004). That market is
  `UNRATED` / `NO_POSITIVE_EDGE` with `rating: null` (it used to be 1); `edge_prob` is still
  published. The side is never flipped.
- **Displayed line:** team totals and 1H/1Q are priced at the board cell's line and book (the line
  the dashboard displays) when that book has a two-sided snapshot there; otherwise at the line most
  books quote. Before, they always used the most-quoted line, so the preview line could differ from
  the displayed cell (MIN@SF away team total: betmgm 20.5 vs pinnacle 21.5) and the dashboard
  correctly refused to attach the rating. The pick card reads the same preview quote.
- **1H/1Q:** edges are withheld (no validated skill), so the canonical rating is `null` with
  reason `NO_VALIDATED_SKILL`, not a rating of 1.
- **Unchanged:** fire cuts, eligibility gates, pick decisions, staking, freshness, training.
  The `/api/nfl/picks` rows carry no fire rating.
- **Calibration slope 0 (2026-11-29, `docs/decisions/ADR_CALIBRATION_SHRINK.md`):** FG spread,
  total and team totals serve slope 0, so their `edge_prob` is 0 and the rating is `null` with
  reason `NO_SIGNAL_BEYOND_MARKET`. The pick card prices those cells at the displayed book's
  no-vig too (`p_model_pick == p_market_pick_no_vig`, `edge` 0, side = projection side,
  `value_signal_status: NO_SIGNAL_BEYOND_MARKET`, raw Normal kept as
  `raw_normal_p_model_pick_diagnostic`); they can never be a lean or a stake.
- **FG moneyline slope 0 (2026-11-29, `docs/decisions/ADR_MODEL_FIXES_ROUND2.md`):** the FG
  moneyline value probability is the no-vig price (`value_home_win_prob`), so `edge_prob` is 0
  and the rating is `null` (`NO_SIGNAL_BEYOND_MARKET`). The card's FG moneyline row is priced
  the same way: `p_model_pick == p_market_pick_no_vig`, `edge` 0, side = where the stats
  probability sits against the price, `calibration_slope` 0, `stats_p_model_home` (the board's
  `home_win_prob`), `value_signal_status: NO_SIGNAL_BEYOND_MARKET`,
  `raw_normal_p_model_pick_diagnostic`.

#### Automatic QB starter resolution

Each team's QB comes from a source hierarchy built only from structured free feeds the board
already reads: the nflverse schedule starting QB (or the team's last start), the nflverse depth
chart, nflverse weekly injuries, the ESPN league injury report, and ESPN team rosters (IR, PUP,
suspended and NFI persist across weeks; Out/Doubtful/Inactive apply to the current week only).

- A source whose QB is listed unavailable is discarded (`qb_sources_discarded`).
- If the scheduled QB is unavailable, the first healthy depth-chart QB is used and the game is not
  blocked. If depth QB1 is unavailable but the scheduled QB is healthy, the scheduled QB stands.
- Two healthy QBs that disagree (schedule vs current depth QB1) stay `QB_DATA_QUALITY_BLOCK`, as
  does a team with no healthy QB or no usable QB source, and the league-wide "current-week QB
  injury evidence unavailable" case. No hand-edited data or manual overrides are used.
Dashboard consumers that already read `predicted_*`, `home_cover_prob`, and `calibrated` keep working.

### PBP efficiency challenger status

`pbp_augmented_ridge` is a narrowly registered challenger. It adds the prior-five completed-game
PBP red-zone and third/fourth-down conversion rates to candidate paths only. It is not an active
route unless a current-policy target-level bake-off records a gate-passing strict improvement.
See [GAME_FEATURES.md](GAME_FEATURES.md) for rate definitions and timing rules.

### Cross-season EPA challenger status

`cross_season_ridge` is a narrowly registered challenger. It adds recency-weighted team EPA drawn
from prior completed games that span season boundaries (`*_epa_cross` columns) so early-season rows
carry a real prior instead of collapsing to the league mean. It is leakage-safe (a game counts only
when its `(season, week)` is strictly earlier than the target) and is evaluated as a distinct named
route in the bake-off. In the 2026-10-06 current-policy bake-off it changed exactly one cell
(`home_team_total`, `skill_vs_training_mean` 0.04441 → 0.04483 — a noise-level gain) and beat the
market on no cell, so production remains `independent:curated_ridge` for all 15 cells and staking
remains `PASS`. It is not an active route unless a future bake-off records a robust gate-passing
improvement.

## Serving policy

- `staking_policy` is always `PASS` in this repository state.
- An unlock flag is recorded and rejected; it cannot create `BET` rows.
- `ready=true` requires clean/fresh artifacts and all configured target families promoted.
- Dashboard routes may return `DEGRADED_RESEARCH_ONLY` with `ready=false`, blockers, and the full
15-cell research card. Strict routes remain fail-closed.

### Optional targets and readiness tiers (2026-11-20)

- **Core segments (FG, 1H):** a required target whose rows are still stub quality (not
  validated) blocks readiness with `model quality is still stub for required targets`.
- **Optional segment (1Q):** an unvalidated (stub-quality) 1Q target is excluded from the
  required set (`readiness_strict.OPTIONAL_TARGET_SEGMENTS`). It does not block FG/1H and
  is listed in readiness evidence as `excluded_unvalidated_optional_targets`.
- **Exclusion never promotes a target.** Its rows keep their stub `model_quality`, so the
  pick card decides `DATA_QUALITY_BLOCK` for them. They are research only: never a lean, an
  official bet or a stake. Row and game coverage for the target is still required.
- **Once a 1Q target validates** (it passes the stats revalidation, `stats_revalidation.json`),
  its rows lose the stub label and it is a normal required target again.
- **Readiness ready is not staking ready.** When readiness passes, `/api/nfl/picks` returns
  `serving_status=READY`, but `staking_policy` stays `PASS`, `staking_ready=false`, and
  `official_bets` stay empty until CLV promotion and the sizing/exposure/kill-switch evidence
  exist.
- Currently excluded: `over_1q` (it failed the 2026-11-19 revalidation; see
  `docs/audits/OPTIONAL_UNVALIDATED_TARGETS_2026-11-20.md`).

### Pre-game roof at retractable-roof stadiums (2026-11-21)

- nflverse leaves `roof` blank before kickoff at retractable-roof stadiums. The live board
  serves a blank roof at a stadium in `RETRACTABLE_ROOF_STADIUM_IDS` (PHO00, ATL97, DAL00,
  HOU00, IND00) as **closed** (`canonical.venues.pregame_roof_value`).
- So those games are indoor in the stats model (`dome=1`, `wind=0`, about +0.9 total
  points), their weather status is `NOT_APPLICABLE_INDOOR`, feature health does not count
  them as outdoor, and the weather fill skips them.
- A recorded roof (`open`, `closed`, `dome`, ...) is always used as is. Backtests and
  training keep the realized post-game roof. No coefficients changed.
- Evidence: `docs/audits/ROOF_RULE_RESEARCH_2026-11-21.md`.

## Roster snapshots (point-in-time input capture; not a model input yet)

nflverse `roster_weekly` rows for completed weeks are revised through game day (game-day
`INA`, late reserve-list moves), so features built from them see later information than a
live prediction. Research on 2026-11-19 found that the roster-strength signal disappears
when only prior-week rosters are used, so `roster_snapshot_timer` now captures what the free
sources say at a known time. Training and serving can then use identical as-of data.

- **Blob:** `gbsv-nfl-data/rosters/snapshots/YYYY-MM-DD/HHMMSSZ.json`. The path is the UTC
  capture time and matches `captured_at_utc` inside the file.
- **Immutable:** each snapshot is written with a create-only upload (`overwrite=False`). An
  existing snapshot is never overwritten or modified.
- **Contents (`schema: roster_snapshot_v1`):**
  - `nflverse_weekly_rosters`: each team's latest-week rows from `roster_weekly_{season}.csv`.
    Bye teams keep their previous week, and `sources.nflverse_weekly_rosters.team_weeks`
    records the week used for each team.
  - `espn_team_rosters`: all 32 clubs, with athlete status and injury designations.
  - `espn_injuries`: the full ESPN league report, IR included.
  - `team_count`: always 32.
- **All-or-nothing:** if any source errors, returns no data, or is missing a team, the
  capture is skipped. The skip is logged as `ROSTER_SNAPSHOT skipped (no data written)` and
  no blob is written.
- **Schedule:** the hourly timer at `:35` (UTC) writes a snapshot when either:
  - none exists yet for the current UTC date (daily), or
  - a game kicks off 30–90 minutes later (pre-kickoff). Each kickoff falls in exactly one
    run's window.
- **Loader:** `gbsv_nfl.storage.roster_snapshots.load_snapshot_as_of(download, list_names,
  as_of_utc)` returns the newest snapshot captured at or before `as_of_utc`.
  - It looks back at most 14 days and returns `None` if nothing is found.
  - It raises an error if a file's `captured_at_utc` is later than the time in its name.
- **Not used for predictions.** No model reads these snapshots, and the model code
  fingerprint is unchanged. Roster strength will be retested on snapshot data before any
  wiring.

## Roster strength term (live; FAILED acceptance; owner-enabled 2026-11-19)

- **What it adds:** the board's home margin includes
  `components.qb_injury_residual.roster_strength`, model id
  `roster_strength_snap_value_prior_week_v1`. It equals `-0.426 × (home − away)` snap value
  of unavailable non-QB contributors: injury-report Out/Doubtful, ESPN-roster IR/PUP/NFI/
  suspended, or no longer on the ESPN team roster.
- **Audit fields:** `enabled`, `acceptance: "FAILED"`, the adjustment and per-side values.
- **Backtest numbers:** `docs/audits/ROSTER_STRENGTH_2026-11-19.md`.
- **Revert:** set the app setting `GBSV_ROSTER_STRENGTH_ENABLED=0` (default on). With it off,
  the margin is the v1 residual alone.
- **Gating:** official picks stay gated and staking stays PASS.
