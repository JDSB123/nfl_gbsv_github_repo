# ADR: Model lifecycle — versioned coefficients, scheduled shadow refit, live evidence

Date: 2026-11-29 UTC

## Status

Accepted. Three rules were committed before any scheduled refit or live evaluation ran, and tests
pin each one's code and JSON as equal:

| Rule | Id | Code | JSON |
| --- | --- | --- | --- |
| Promotion gate | `coefficient_promotion_gate_v1_2026_11_29` | `src/gbsv_nfl/models/model_lifecycle.py` | `registry_data/promotion_rule.json` |
| Holdout market evidence | `fg_market_evidence_v1_2026_11_29` | `refit_job.MARKET_EVIDENCE_RULE` | — |
| Fire status | `fire_status_rule_v1_2026_11_29` | `tracking/fire_status.py` | `fire_status_rule.json` |

The work ships in two PRs:
- **Part 1:** the registry, runtime loading, the refit and the promotion gate.
- **Part 2:** live health, fire status and alerts.

## Context

Stack A (`stats_ensemble_v5_joint`) served coefficients that were frozen as Python constants from
one-off fits. In-repo fitters existed, but:
- nothing refit on new data;
- nothing checked live whether fires beat the close;
- changes happened through manual overrides, for example the 2026-11-29 owner override of the
  shrink rule.

## Decision

### 1. Coefficient registry

- **Schema.** Every served constant group is one group of a schema-validated JSON set
  (`coefficient_registry.CoefficientSet`).
- **Version 0.** The in-code constants are version `0`
  (`registry_data/baseline_coefficients.json`), equal to the code exactly, types included.
- **Storage.** Versions are immutable in blob (`models/registry/<v>/coefficients.json`).
  `active.json` is the only mutable pointer. It holds version, sha256, promoted_at_utc,
  previous_version, evidence_path, action, actor and reason.
- **History.** Every change appends a history record.

### 2. Runtime

Board and card builds call `ensure_active_coefficients()`, which has a 300 s TTL.
- **Install.** A valid pointer to a sha-matching, schema-valid set is installed by rebinding the
  served module attributes, their aliases and the constants derived from them.
- **Fallback.**
  - An absent, invalid or sha-mismatched set falls back to the in-code baseline.
  - A transient read error keeps the last good set for up to 6 h, then falls back to the
    baseline.
  - It never raises.
- **Visibility.** `coefficient_version` and `coefficient_source` are published on the board, the
  card and the readiness evidence.
- **Kill switch.** `GBSV_NFL_COEFFICIENT_REGISTRY=off` forces the code constants.

### 3. Scheduled shadow refit

- **Where it runs.** Batch kind `refit`, on the idle train Container Apps Job (2 vCPU, 4 GiB, 3 h).
  `jobs.bicep` runs it there only while Stack B is retired.
- **When.** `model_refit_timer` starts it weekly, Tuesday 12:17 UTC.
- **What it does.**
  - Runs a pregame point-in-time replay (`pit_replay`, shared with `backtest_joint.py`) through
    the last fully completed week.
  - Refits with the in-repo fitters, on training seasons only.
  - Writes the candidate and `evaluation.json` to the registry. `active.json` is left untouched.

### 4. Pre-registered promotion gate

- **Holdout.** The last 2 seasons, in season order, never random.
- **Metrics.** 17 paired metrics. A metric fails iff mean(candidate − active) > 1.96 SE, where
  SE = max(iid, (season, week) cluster) at full precision. Each metric has a minimum row count.
- **Promotable** only if all four hold:
  - every metric passes;
  - the candidate differs from the active set;
  - the projection consistency check passes;
  - the evaluation was made against the version that is still active.
- **Calibration slopes** follow ADR_CALIBRATION_SHRINK.
- **Owner overrides** are carried forward unchanged. The rule's new output is recorded but never
  served.
- **1H/1Q `SEGMENT_CALIBRATION` entries** are carried forward, because there are no historical
  1H/1Q prices.
- **Scored on the served projection.** The replay reproduces the board's residual adjustments and
  public rounding, and both sets are scored on that served projection.
- **Stages that can't be replayed refuse promotion.** ESPN roster strength has no point-in-time
  history. While it is enabled, a changed group among joint, qb_adjust, fg_calibration,
  segment_params and segment_calibration is refused, with the reason in `gate.reasons`.
- **Absence-sign invariant.** A set under which an own player's absence would raise his team's
  projection (the fixed residual coefficients exceed their recomputed bounds) is rejected.

**Consistency check amendment (2026-12-02, after the first scheduled refit).** The
2026-12-01 refit failed the consistency check, although the active set reproduces the replay:
the unrounded margin and total differ by at most 0.007 and 0.050 points. The check on published
values allowed one rounding step (0.1). `public_projection`, though, rounds the margin and total
first, then home, away and the margin again. So a 0.01-point difference at a boundary moves the
published margin by 0.2: at (−9.96, 40.0), the published margin is −10.0 before a 0.01 nudge and
−9.8 after it.

- **New rule.** A published value more than one step away counts as reproduced only when nudging
  the unrounded projection by at most 0.05 points reproduces the replay's published pair exactly.
  Any other mismatch still fails.
- **Unchanged.** The unrounded checks (≤ 0.05 points) and the promotion rule JSON.
- **Re-run of the 2026-12-01 data.** 5 holdout rows were more than one step away, all 5 explained
  by rounding and 0 unexplained, and the check passes. The candidate stays unpromotable for two
  reasons: `seg_1h_home_nll` FAIL (+0.0028, SE 0.0012), and roster strength.

**Roster strength amendment (owner decision 2026-12-02: "a rule with at least key players").**

*Before.* While roster strength (`roster_strength_snap_value_prior_week_v1`, enabled live since
2026-11-19 despite a failed acceptance test) is on, the gate refused every changed FG-projection
group. The replay could not reproduce the live adjustment, so every full-game refit was blocked.

*What is replayed now.* The key-player part of roster strength, through the board's own code
path called with no ESPN roster for either team: `rosters={}`, the same fallback the live board
uses for a team whose ESPN roster is unavailable.
- **Who counts.** A player counts when both hold:
  - he is a non-QB contributor with snaps in the team's last 6 games;
  - he is listed Out or Doubtful on that week's injury report.
- **His value.** Position weight × mean snap share over his last 6 appearances.
- **The adjustment.** `COEF × (home value − away value)`, unchanged.
- **Point-in-time inputs only.** The nflverse injury report and prior-week snap counts. These are
  the inputs the replay already uses for the QB/injury residual.
- **Applied equally.** It goes into the served projection of the active and the candidate set
  alike. The replay records `roster_margin_adj` and `roster_strength_replayed =
  injury_report_key_players_v1`.

*Rule.* The `roster_strength` serving stage is `REPRODUCED_KEY_PLAYERS` when every holdout
replay row carries that variant, and the stage then does not refuse. A replay without it, from
older replay code or with any holdout row missing it, still refuses. Disabled roster strength
stays `DISABLED`.

*Not scored.* The live board additionally counts ESPN reserve designations (IR, PUP, NFI,
suspended) and players no longer on the ESPN roster. That has no point-in-time history: roster
snapshots exist only from 2026-11-19. It is identical for both sets at serving time and is left
out of the comparison. Once snapshots cover at least one full holdout season, the replay can add
it from `rosters/snapshots/`.

*Evidence limitation: injury-report timing.*
- **No timestamps.** `injuries_<season>.csv` has none. Its Out/Doubtful `report_status` is the
  official game designation, which league rules require before kickoff, but the file itself
  doesn't prove when each row was published. `ADR_PLAYER_STAT_FEATURES_SCOPE.md` asks for
  prior-week reports in that case, for model *features*.
- **Why it's accepted here.** The rule uses same-week reports, because that is what the live
  board serves. In the gate it is a common serving term, not a fitted feature: it doesn't depend
  on the coefficients and enters the active and candidate projections identically, so a timing
  error cannot favor either set. The merged QB/injury residual replay already uses the same
  same-week reports.
- **To revisit.** If timestamped reports become available (ESPN injury API), the replay should
  switch to them.
- **Only recorded rows count.** A row carries the variant only when its roster component was
  recorded, a computed zero included. A residual that returned early or failed leaves the row
  unreplayed, and the gate refuses. On 2025, 285 of 285 rows were recorded.

*Timing.* Committed before any holdout was scored with it. The next scheduled refit (Tuesday
2026-12-08 12:17 UTC) is the first under this rule.

### 5. Explicit promotion

- **Commands.** `gbsv-nfl models promote|rollback`, which swap the pointer with an
  ETag-conditional write.
- **Auto-promotion.** `GBSV_NFL_REFIT_AUTO_PROMOTE` exists and defaults to false. It is also set
  to false in Bicep.

### 6. Live model health (part 2)

The daily `model_health_timer` reports:
- fire CLV, from the ledger's first entry, signed to the fire's side;
- hit rate and flat ROI at the no-vig close, by rating bucket;
- live log loss and Brier against the entry no-vig;
- FG projection MAE against the close;
- freshness.

It writes `models/health/latest.json` (plus history) and one `MODEL_HEALTH:` line, at WARNING
level when there is a breach.

**Monitoring amendment (2026-11-30, after the first live run).** The first run (status OK, 464
first entries) logged no attribution totals, so whether fires were being matched to their boards
could only be read from blob. The line now carries `attributed`, `fires`, `settled_fires` and
`unattributed_recent`, and a new breach `FIRE_ATTRIBUTION_GAP` fires when a first entry published
6 h to 7 days ago has no board archive. Without it a broken archive would keep every cell at
FIRE_RESEARCH forever with no signal. This changes monitoring only: the fire-status rule, its
thresholds and the served ratings are unchanged.

**Ledger amendment (2026-12-01, after the second live run).** The second run logged
`first_entries=464 attributed=0 unattributed_recent=0`, and investigation found two defects:

- **Board archives are deleted after 7 days.** The storage lifecycle rule
  `delete-nfl-prediction-runs-7d` deletes every board archive (`predictions/model=*/run=*`) 7 days
  after it is written. Archive-based attribution can't see an entry older than that, and every
  first entry was older.
- **Unpriced first entries never get a price.** A cell first published before any book quoted it
  was frozen without a price for good. A later price only refreshed the provisional close. Only
  priced entries count as evidence, so a game that entered the board before its line opened never
  contributed CLV, ROI or fire evidence. The two seasons hold only 464 priced first entries.

The fix:

- **The fire is recorded with the entry.** The publisher stores the board's fire for the cell on
  the entry (`entry_fire`, the shape of `model_health.fire_block`). Model health reads it first and
  falls back to the archive only for older rows.
- **Unpriced entries are upgraded once.** When the frozen entry is unpriced and a later publication
  strictly before kickoff has a price, that publication becomes the entry. This happens once; a
  graded entry is never touched. The original unpriced record and its time are kept on the row
  (`unpriced_first_record`, `unpriced_first_seen_at_utc`), so no observation is lost. A priced
  entry stays frozen as before. The entry is the first moment a price existed, which is what CLV
  and ROI measure. Nothing after kickoff can enter.
- **Monitoring.** The `MODEL_HEALTH:` line adds `unpriced_first=N`, the cells whose frozen entry
  still has no price. `attribution.from_ledger_entry` counts fires read from the entry.

The fire-status rule, thresholds, served ratings, staking and the lifecycle rule are unchanged.

### 7. Evidence-driven fire status (part 2)

Per segment × market:
- **FIRE_VALIDATED** iff both hold:
  - at least 100 settled fires (rating ≥ 2), with a (season, week) cluster-bootstrap 95% CI
    above 0;
  - the rolling-holdout market evidence for the served set says SUPPORTS. That is FG spread,
    total and moneyline only: value-vs-close log loss better beyond 1.96 SE on at least 200
    holdout games.
- **FIRE_SUSPENDED** iff at least 100 settled fires have a CI entirely below 0. The rating is
  hidden and the reason shown.
- **FIRE_RESEARCH** otherwise. Superseded by `FIRE_LIVE`; see the amendment below.

**Owner amendment: live fires (2026-12-05, `owner_live_fires_2026_12_05`).** The owner asked for
live production instead of research. Live picks on paper was chosen over real stakes and over
changing labels only. The evidence against these ratings is recorded above and in
ADR_CALIBRATION_SHRINK, and was shown to the owner before the decision. On the 2023-25 test
seasons, cover fires rated 2+ returned −8.7% flat at the close and FG moneyline edges with an
edge of at least 0.02 returned −6.8%.

What changes:
- **Fire status.** `FIRE_LIVE` replaces `FIRE_RESEARCH` as the status without decisive evidence.
- **Board.** A rated market withheld only for model validation
  (`VALIDATED_ACCURACY_UNPROVEN_VS_MARKET`, `REQUIRES_REVALIDATION`) has status `LIVE`. At rating 2
  or more it is labelled "Live pick" with `live_pick=true`, `stake_type=paper` and
  `stake_units=1`.
- **Card.** A full-game stats row whose edge rates fire 2+ is decision `BET`: an official pick, 1
  unit, paper.
- **Moneyline needs fire 3+ (owner decision 2026-12-06, `owner_moneyline_fire3_2026_12_06`).**
  Moneyline made up most of the first live slates (14 of 20 picks on 2026-12-05) and is the market
  with the weakest backtest above. The owner chose to keep it live but only at fire 3+ (board
  "Live pick" label and card `BET`); spread, total and team totals stay at 2+. Below 3 a moneyline
  fire stays on the board as `LIVE` (rated, not a pick). The evidence rule's `min_fire_rating` (2)
  is unchanged, so moneyline fires rated 2 still count toward its evidence. The rule JSON records
  this under `live_owner_amendment.min_live_rating`.
- **No validation claim.** `validated_vs_market=false` stays on every live block until the
  evidence rule says `FIRE_VALIDATED`.

What does not change:
- **Data blocks.** Data-quality blocks (QB, weather, stale quote, no line or price,
  `MODEL_QUALITY_STUB`) stay unrated.
- **1H/1Q.** No validated segment skill, so never picks.
- **The evidence rule.** It still runs daily: a market with at least 100 settled fires and a CLV
  CI below 0 becomes `FIRE_SUSPENDED`, which hides its ratings and pulls its picks.
- **Ledger and health.** The ledger and model health still record every fire's closing-line
  value, hit rate and flat ROI at the no-vig close (`models/health/latest.json`, `cells[*].fires`).
  That is the paper record of the live picks.

Kill switch: `GBSV_NFL_FIRES_LIVE=false` on the Function App and the model job restores
`FIRE_RESEARCH`, `RESEARCH_ONLY` and PASS. The rule JSON records the amendment
(`live_owner_amendment`).

Staking is unchanged (PASS) in every state.

### 8. Alerts as code (part 2)

`infra/log_alerts.bicep` gains four rules: health breach, refit failure, stale board or odds, and
ledger grading failures.

The file is applied on every deploy, by the `batch` job of `.github/workflows/deploy.yml`, to the
fixed resource group `nfl_gbsv_v1.26_az_rg`. The owner approved this on 2026-11-29. Setting the
repository variable `NFL_ALERTS_DEPLOY_ENABLED=false` skips the step.

## Why

- **Holdout.** It is season-ordered, and the candidate never trained on it.
  - The active set may have trained on holdout seasons: the baseline segment ridge covers 2015-25,
    and the SDs/rho cover 2015-26.
  - That biases the comparison toward the active set, and it is reported
    (`active_trained_on_holdout_seasons`).
- **Non-inferiority at 1.96 SE.** A refit must not be measurably worse anywhere. Minimum row
  counts stop a tiny holdout from passing trivially.
- **Shadow by default.** With explicit, gated, atomic promotion, every served change is
  auditable and reversible. Automation never undoes an owner decision.
- **Fire status.** Validating needs both live CLV and independent holdout evidence; suspending
  needs live evidence alone. The costs are asymmetric: a false "validated" label is worse than a
  missed one.

## Consequences

- **Served numbers.** No served number changes until a version is promoted. Today the status is
  FIRE_RESEARCH everywhere: there is no health file, so `default_statuses` apply.
- **Train job.** Its container args become `refit` on the next main deploy (the deploy.yml batch
  job).
- **Trade-off.** The promoted candidate's training data lags the newest seasons by the 2-season
  holdout. Training extends at each season rollover.
- **Markets that can't validate.** 1H/1Q and team-total markets cannot reach FIRE_VALIDATED,
  because there are no holdout prices for them.
- **Roster strength blocks FG-projection refits for now.** While ESPN roster strength is on (the
  default), no refit that changes an FG-projection group can be promoted. That holds until roster
  status is replayed point in time, or the roster adjustment is accepted as a term common to both
  sets by an amendment to this ADR.
- **Coefficient swaps aren't atomic across a request.** During a promote or rollback, concurrent
  board and card builds can see a mixed set for one request. Promote outside kickoff windows.

## Rollback

- **Served coefficients.** `gbsv-nfl models rollback --actor <you> [--to 0]`, or set
  `GBSV_NFL_COEFFICIENT_REGISTRY=off` on the Function App to serve the code constants.
- **Refit.** Set `GBSV_NFL_REFIT_ENABLED=false` on the Function App. Re-enabling Stack B also
  restores the train job.
- **Fire status.** Delete `models/health/fire_status.json`; the board reverts to FIRE_RESEARCH.
