# Runbook: model lifecycle (coefficients, refit, promotion, health)

Design: `docs/decisions/ADR_MODEL_LIFECYCLE.md`.

**Blob container:** `GBSV_NFL_BLOB_CONTAINER` (`gbsv-nfl-data`).

**CLI requirements:**
- `AzureWebJobsStorage__accountName` and `GBSV_NFL_BLOB_CONTAINER` must be set;
- an `az login` with blob access (the commands use `open_publish_container`).

## Which coefficients are live

- **Board and card:**
  - `coefficient_version`;
  - `coefficient_source`: `registry`, `registry_last_good` or `in_code_baseline`;
  - `coefficients.coefficient_fallback_reason`.
- **Readiness:** `readiness.evidence.board.coefficient_version`.
- **Logs:** `COEFFICIENTS_ACTIVE version=... source=...`, logged at WARNING when falling back.
- **Registry:** `uv run gbsv-nfl models registry-status`.

## Run the refit manually

There are three ways to run it:
- **As the job.** Start a train job execution (`azcaj-train-w4mvyt43ca5us`, args `refit` while
  Stack B is retired), or wait for the timer at Tuesday 12:17 UTC.
- **Local dry run, nothing written to blob:**
  `uv run gbsv-nfl models refit --work-dir .cache/refit --out .cache/refit/out --workers 2`.
  It downloads about 400 MB of nflverse and writes `out/coefficients.json` and
  `out/evaluation.json`.
- **Local run that writes the candidate to the registry like the job:** the same command without
  `--out`.

**Logs:** success is `MODEL_REFIT_RESULT {...}`. Failure is `MODEL_REFIT_FAILED` or
`BATCH_JOB_FAILED kind=refit`, which raise the alert `nfl-gbsv-model-refit-failed`.

## Read the evaluation

`models/registry/<version>/evaluation.json`:

| Field | Meaning |
| --- | --- |
| `data_window` | Cutoff, `train_seasons`, `holdout_seasons` |
| `leakage_checks` | `holdout_seasons_in_any_fit` must be `[]` |
| `consistency_check.ok` | The active projection recomputed from replay inputs matches the replay (tolerance 0.05 points). `false` blocks promotion. |
| `metrics.<name>` | `candidate_mean_loss`, `active_mean_loss`, `diff` (mean, se_iid, se_cluster, se, n, n_clusters), `decision` |
| `gate` | `metric_decisions`, `group_decisions`, `promotable`, `reasons` |
| `owner_overrides[]` | The served value carried forward, plus this refit's `rule_output` |
| `active_trained_on_holdout_seasons` | Groups whose active fit saw holdout seasons |
| `market_evidence.active` / `.candidate` | FG spread, total and moneyline value-vs-close verdicts |
| `refit_notes` | Rule outputs: shrink estimates, QB stack choice, ridge selection, shares |

**`serving_stages.roster_strength` in the evaluation:**
- `REPRODUCED_KEY_PLAYERS`: injury-report key players were replayed; no refusal.
- `NOT_REPRODUCIBLE`: refuses changed FG-projection groups.
- `DISABLED`: roster strength is off.

The ESPN reserve/departure part of roster strength is never scored (no history); see the ADR's
roster strength amendment.

## Promote (explicit, gated)

`uv run gbsv-nfl models promote <version> --actor <name> --reason "<why>"`

- **Refusal conditions.** The command is refused unless the evaluation:
  - exists;
  - matches the coefficients' sha;
  - passed the gate;
  - was made against the version that is active now.
- **Atomic.** The swap is atomic. On "changed concurrently", re-read and retry.
- **Pickup.** The Function App picks up the new version within 5 minutes (the TTL). Check the next
  board's `coefficient_version`.
- **Timing.** Promote outside kickoff windows, because the swap isn't atomic across a single
  request.
- **Auto-promotion** happens only if `GBSV_NFL_REFIT_AUTO_PROMOTE=true` is set on the job. The
  default is false.

## Roll back

`uv run gbsv-nfl models rollback --actor <name> --reason "<why>"` returns to the previous version.
Options:
- `--to 0`: back to the code constants;
- `--to <version>`: back to a version that was active before.

In an emergency without blob access, set `GBSV_NFL_COEFFICIENT_REGISTRY=off` on the Function App.

**Also in the evaluation:**
- `serving_stages`: which board stages the replay reproduces. A stage marked NOT_REPRODUCIBLE
  (ESPN roster strength) blocks changed FG-projection groups.
- `consistency_check.max_abs_served_*`: the largest gaps between the replayed and served
  projections.
- `refit_notes.joint_refit_rejected`: a joint refit that broke the absence-sign invariant, so the
  active groups were carried forward.

## Read model health

**`models/health/latest.json`.** It is written daily at 12:05 UTC, with dated copies in
`models/health/history/`. Its fields:
- `status`, `breaches[]`, `fg_projection_mae_vs_close`, `freshness`;
- per cell, under `cells["<SEG>/<market>"]`:
  - `fires.clv_probability`, `fires.clv_cluster_ci95`;
  - `hit_rate`, `flat_roi_at_no_vig_close`, `by_rating`;
  - `calibration`, `fire_status`.

**Other outputs:**
- `models/health/fire_status.json` holds what the next board applies.
- The log line is `MODEL_HEALTH: status=... breaches=... fire_status={...} ... first_entries=N
  attributed=N fires=N settled_fires=N unattributed_recent=N coefficient_version=...`. The
  attribution totals (also in `latest.json` under `attribution`) show whether fire evidence is
  accumulating without reading the blob: `attributed` is the number of ledger first entries matched
  to their publishing board archive, `fires` how many of those carried a rating of 2 or more, and
  `settled_fires` how many have a comparable CLV. `unpriced_first` is the number of cells whose frozen ledger
  entry never had a price; those can't produce evidence.
- **Where a fire comes from.** It is read from the ledger entry (`entry_fire`, recorded at
  publish). Only older rows fall back to the board archive, which the storage lifecycle rule
  `delete-nfl-prediction-runs-7d` deletes after 7 days. `fire_evidence/season=*.json` records the
  `source` of each entry: `ledger_entry` or `board_archive`.
- **Unpriced entries.** An entry first published without a price is upgraded once, to the first
  priced pre-kickoff publication. The original stays on the row as `unpriced_first_record`.

**Breach codes:**
- `NO_BOARD`;
- `STALE_BOARD`: older than 8 h;
- `STALE_ODDS`: older than 26 h with a game inside 7 days;
- `FG_GRADING_LAG`: over 48 h;
- `PERIOD_GRADING_LAG`: over 72 h;
- `LEDGER_UNAVAILABLE`;
- `FIRE_ATTRIBUTION_GAP`: a first entry published 6 h to 7 days ago has no board archive
  (`predictions/model=*/run=<ts>/board.json` with the entry's publish second), so its fire would
  never count. `attribution.unattributed_recent_examples` lists up to 10 keys;
- `FIRE_SUSPENDED:<cell>`;
- `CALIBRATION_WORSE_THAN_MARKET:<cell>`.

**More fields:**
- `fires.legacy_grades_excluded`: grades made before the current grading method, not counted.
- `fires.roi_excluded_line_moved`: fires whose closing line differs from the entry line, left out
  of ROI at the close.
- `fire_status_published: false`: the ledger read failed, so the last `fire_status.json` was kept.

To reset fire statuses to research, delete `models/health/fire_status.json`.

## Alerts

`infra/log_alerts.bicep` defines four alerts:
- `nfl-gbsv-model-health-breach`;
- `nfl-gbsv-model-refit-failed`;
- `nfl-gbsv-stale-board-odds`;
- `nfl-gbsv-ledger-grading-failed`.

The file also holds the action group and the four older rules, all applied on every deploy:
- **Where:** the `batch` job of `.github/workflows/deploy.yml`, step "Apply Log Analytics alert
  rules (Bicep)", after `deploy_batch_jobs.sh`, into the fixed resource group
  `nfl_gbsv_v1.26_az_rg`.
- **Failure:** a failed apply fails the deploy run.
- **Kill switch:** set the repository variable `NFL_ALERTS_DEPLOY_ENABLED=false`.
- **Manual equivalent:** `az deployment group create -g nfl_gbsv_v1.26_az_rg -f infra/log_alerts.bicep`.

## Kill switches

| Where | Setting |
| --- | --- |
| Function App | `GBSV_NFL_REFIT_ENABLED=false` |
| Function App | `GBSV_NFL_COEFFICIENT_REGISTRY=off` |
| Job | `GBSV_NFL_REFIT_AUTO_PROMOTE=false` (the default) |
| Function App and model job | `GBSV_NFL_FIRES_LIVE=false`: back to research labels and PASS. Default is on: live fires, an owner decision of 2026-12-05. |
