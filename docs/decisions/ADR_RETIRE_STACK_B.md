# ADR: Retire Stack B (the hourly training/scoring pipeline) from serving

Status: accepted, 2026-11-28. It is implemented in three PRs:
- A: weather refresh (#6)
- B: card and readiness (this ADR's PR)
- C: timers and jobs

## Context

Two model stacks run in production.

**Stack A, the board** (`stats_ensemble_v5_joint`). Every number on the board and on the pick
card comes from it.

**Stack B, the pipeline** (`run_model_pipeline` plus `bakeoff`/`baseline` walk-forward models;
Function timers `model_pipeline_timer` / `model_train_timer`, ACA jobs `azcaj-model-*` /
`azcaj-train-*`). Its projections were overlaid away in October 2026
(`stats_card_source.overlay_stats_predictions`). Production still depended on it in four ways:
1. **Card cells.** A cell needed a Stack B prediction row as a placeholder, or it was
   DATA_QUALITY_BLOCK. Each game also needed a Stack B feature row.
2. **Card failure.** The card raised, so `/picks/today` returned 503, whenever the Stack B
   artifacts were missing, malformed or more than 168 h old.
3. **Readiness.** `readiness_strict` was built only on Stack B artifacts: their manifest age,
   `ingestion_errors`/`source_gaps`, `model_quality.json`, and the artifact quality labels of a
   model that is never served.
4. **Weather.** Stack B runs were the only path that refreshed Visual Crossing forecasts.

Stack B training also costs up to 170 minutes of ACA time per run. Evaluating its projections is
not the question: nothing serves them. See `docs/evaluation/joint_refit_2026-11-28/REPORT.md`
for Stack A's own reproducible fit.

## Decision

**A (#6). Weather.** The hourly `pregame_weather_timer` fill also refreshes forecasts older than
6 h:
- at most 4 refreshes per run, after every missing forecast;
- with a 1 h response cache.

**B. The card and readiness read only the board.**
- **Overlay.** It no longer needs a Stack B row. A row that exists is provenance only
  (`artifact_*` fields, `artifact_row_available`). `line_convention` comes from the market of the
  board quote.
- **1H/1Q segments** count as stats-sourced only when the game projection is a stats model too.
- **Board rows pass a policy gate on the board's own input rule**
  (`market_inputs_used is False`). The Stack B artifact policy still applies to any other row.
  - The board preview now publishes the stats model's `market_inputs_used` flag unchanged.
    The overlay passes it through unchanged too, so a missing or non-boolean flag is never
    served or counted by readiness.
  - A board built before this change has no flag, so it serves nothing until the deploy's
    board rebuild, which runs minutes later.
- **The card gates on the board's validity** (`board_validity_problem`, shared with
  readiness). A board that is missing, stale, future-dated or not from a stats model serves no
  cells, and the reason is published in `source_artifacts.board_status`.
- **The board is published atomically** (temp file plus rename), so readers never see a
  truncated board.
- **Stack B CLV and closing-line values become provenance only**
  (`artifact_clv` / `artifact_close_line`). CLV for board projections is tracked in the bet
  ledger.
- **Retained Stack B artifacts are optional.** Missing, stale, future-dated, wrong-season,
  manifestless, unreadable or malformed artifacts are ignored. The reason goes in `source_artifacts.pipeline_artifact_status`
  and `model_diagnostics.pipeline.artifact_status`; they never fail the card.
- **Readiness** requires:
  - fresh odds (unchanged);
  - a published board that is fresh (`max_prediction_age_hours`), not future-dated, and whose
    primary output is a stats model;
  - coverage of every required target, using the same stub and optional-1Q rules, applied to the
    model-level quality the card assigns.

  It no longer reads Stack B artifacts.

**C. Stop running Stack B.** It is off unless `GBSV_NFL_STACK_B_ENABLED=true`
(`training_schedule.stack_b_enabled`); that setting is the rollback path and needs no code
revert.
- **The 15-minute scoring tick is board work only.**
  - Kept: odds capture before the pregame refresh, the 6 h pregame board refresh (which covers
    every 90 min kickoff window), and the stale-board refresh.
  - Not run: the daily, kickoff and refresh-slot pipeline runs, train queueing, the post-game
    train, and queued train/predict requests.
- **The `azcaj-model-*` job stays.** With `NFL_BATCH_RUNNER=aca` it runs that tick.
- **No training.** `model_train_timer` returns before dispatching, so the `azcaj-train-*` job
  is never started, and `run_model_training_once` is a no-op.
- **The manual trigger refuses train/predict.** `api/pipeline/trigger` returns 409 for
  `mode=train` and `mode=predict`; `board_only=true` still works.
- **No Azure resources are deleted or modified.** The train job definition, the ACR image and
  the alerts stay. The alerts fire on failures and slow runs only, never on a missing run.

## Consequences

**Payload changes:**
- `run_id` is `pipeline-<date>` while artifacts are loaded, and `board-<board run_id>` after.
- `source_artifacts` gains `board_run_id`, `board_generated_at_utc` and
  `pipeline_artifact_status`. Its path fields become null when no artifacts are loaded.
- Readiness evidence `pipeline` becomes `board`. No consumer reads it structurally; only
  `serving_window` is read.

**Cells change:** a cell the board projects is now served even when Stack B never scored it.
This was the 1H/1Q team totals whenever the artifact lacked them.

**Unchanged:**
- per-cell QB/weather blocks;
- stats-derivation validation labels;
- no leans or stakes for 1H/1Q;
- the CLV ledger, which was already board-published.

**Follow-ups after C:**
- **Pick grading: done.** `reports grade-picks` no longer needs Stack B. By default it reads
  realized scores from `evaluation/realized_outcomes.py`: FG finals from the nflverse schedule
  (the source `pipeline/post_game.py` grades the ledger from) and 1H/1Q from nflverse
  play-by-play end-of-quarter rows (the period-label source Stack B used). Outcomes are keyed
  by canonical game id; pbp joins on the schedule's nflverse event id with teams verified.
  Missing or inconsistent period scores stay missing, with a reason in `outcome_source`;
  card/schedule kickoff disagreements are flagged in `outcome_join`. `--features` keeps the
  legacy `features.json` input.
  `uv run gbsv-nfl reports grade-picks [--season 2026] [--output grades.json]`
- **CLV report: done.** `reports clv` reads the bet ledger by default and applies the ledger's
  own `compute_clv_summary` (`same_book_two_sided_v2`) overall and per segment x market.
  `--pipeline-dir <run>` keeps the legacy Stack B report.
  `uv run gbsv-nfl reports clv [--season 2026] [--population picks]`
- **Live CLV: done.** `reports live-clv` is a read-only report over the ledger: per segment x
  market, per week and overall, with n, mean/median signed CLV (no-vig probability and line
  points), share positive, a seeded bootstrap CI and coverage reasons. It is not wired into
  any gate. See `docs/runbooks/LIVE_CLV.md`.
- **Ledger 1H/1Q grading: done (2026-11-29).** `post_game.enrich_completed_games` now grades
  1H/1Q ledger records from the same source, `realized_outcomes.load_realized_outcomes`
  (nflverse pbp end-of-quarter rows, joined on the schedule's nflverse event id with teams
  verified, canonical game ids, aware UTC kickoffs). No second pbp parser. Behaviour:
  - FG grading is unchanged: schedule finals in the lookback window, graded first, and
    written to the ledger before any pbp work starts.
  - Each run scans every final game of the season for 1H/1Q records that have no result
    and a recorded side. Only when one exists does it download the season's pbp file, once,
    outside the ledger lock. A game whose pbp lags the final whistle is graded on a later
    run, even after it leaves the FG lookback window.
  - A period is graded only when its score is present and consistent with the later
    cumulative scores. Otherwise it stays ungraded, and the run summary
    (`period_grading.ungraded_reasons` / `ungraded_games`) records the realized-outcome
    reason: no pbp, ambiguous pbp, team mismatch, missing quarter end, inconsistent score,
    conflicting schedule rows or fetch failure.
  - The period pass never overwrites a record that already has a result, legacy results
    included. A second run with nothing pending changes nothing and fetches nothing. A pbp
    fetch failure is reported (`period_grading.pbp_fetch`) and never fails FG grading.
  - It runs only in `post_game_enrichment_timer`. The in-pipeline call after training
    passes `grade_periods=False`, because parsing a full season's pbp peaks at about
    0.5 GB RSS (measured on the 2025 file: 19.6 MB gz, 98 MB CSV, about 2.3 s).
- **Feature summary (done, 2026-11-29):** `model_diagnostics.games[].feature_summary` now
  comes from the served board's own joint-model inputs
  (`games[].prediction.components.joint.features`), with `source:
  "board_components_joint_features"`. Its `board_joint` block carries the numeric inputs, the
  joint `model_id`, `board_run_id` and `computed_at_utc` (the board build time). It publishes
  nothing when the board is not served, or when the game's projection is not certified
  market-input free. A retained Stack B feature row appears only as labelled provenance under
  `stack_b_fallback`. It becomes the `source` (`stack_b_retained_feature_row`) only when the
  board has no usable feature block. A missing or malformed block gives `available: false`
  with a `reason`; it never fails the card.

## Board snapshot consistency (2026-11-29)

Readiness and the card used to load the published board separately. A board refresh between
the two loads could make readiness certify board X while the card served board Y. Now each
request, and each snapshot-timer run, reads the board once (`load_board_snapshot`) and passes
that `BoardSnapshot` to everything that uses it:
- `evaluate_readiness(..., board=)`;
- every `build_today_pick_card(..., board=)`, including all three snapshot horizons, which
  share one readiness;
- the card's family-agreement annotation and its feature summary.

Both parameters are optional. Without them each function loads the board itself, as before.

Readiness publishes `evidence.board.identity` and the card publishes
`source_artifacts.board_identity`. Each identity is the board's `run_id`, `generated_at_utc`
and `board_sha256`. Before a hosted response claims READY, the two identities must be equal.
If they differ, or either side is missing, the response fails closed with a
`BOARD_SNAPSHOT_MISMATCH` reason:
- the dashboard gets `DEGRADED_RESEARCH_ONLY`, with the reason in `warnings` and
  `staking_blockers`, and no official bets;
- `/picks/today` gets a 503 with the reason in `blockers`;
- `/fetch/nfl` gets `ready: false`.

Readiness stays global per snapshot run. Its semantics are unchanged.

## Rollback

- **B:** revert the PR. Stack B keeps writing artifacts until C, so the old gates work again.
- **C:** the flag must be set in two places, because the ACA jobs run the timer bodies with
  their own environment and a job start passes no overrides:
  1. the Function App setting `GBSV_NFL_STACK_B_ENABLED=true` (needed with either batch
     runner);
  2. the repository variable `GBSV_NFL_STACK_B_ENABLED=true`, then a deploy (e.g. a dispatch of
     the current `main` SHA). The batch stage passes it to `infra/aca/jobs.bicep`
     (`stackBEnabled`), and every deploy re-applies the job environment, so a hand-edited job
     variable would not survive.

  Card and readiness stay board-only from B either way. Alternatively revert C, or run the
  deploy workflow with a known-good SHA. The scoring timer retrains
  inline when no model cache exists (`model_pipeline.py`), so the first run after a rollback may
  take longer.
