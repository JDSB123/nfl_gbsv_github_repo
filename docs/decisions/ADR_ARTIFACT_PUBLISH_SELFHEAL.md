# ADR: Reproducible artifact publish to blob (self-healing manifest delivery)

Date: 2026-10-02 UTC

## Status
ACCEPTED — implemented in this change. Scope is limited to artifact *delivery*;
no readiness threshold, promotion gate, or staking policy is modified.

## Context
The hosted serving surface reads prediction artifacts
(`data/pipeline/<date>/{predictions,model_quality,pipeline_run,features}.json`
and `silver/odds_observations.sqlite3`) from Azure Blob storage via
`storage.blob_sync.hydrate_data_dir`. The readiness gate
(`evaluation/readiness_strict.py`) reads `run_completed_utc` from the newest
hydrated `pipeline_run.json` and fails closed when it is older than
`max_prediction_age_hours` (168h).

Two facts create a delivery gap:

1. `data/*` is `.funcignore`d, so `azd deploy` ships code and `silver/models/`
   but **not** `data/pipeline/` artifacts.
2. The host endpoint `/fetch/nfl` runs `pipeline.board.run_prediction_board`,
   which refreshes odds and the board but **never writes a `pipeline_run.json`
   manifest** — only `cli.weekly-dry-run` does, and only on the local filesystem.

Consequently the hosted `pipeline_run.json` only changes when someone manually
uploads it to blob. On 2026-10-01 this manifested as a stale board
(`run_id` from Sept 22) and a `prediction artifacts are older than 168 hours`
blocker that no host action could clear; it was resolved by a one-off manual
`az storage blob upload`, which is not reproducible or auditable.

## Options considered
Option A — **Bump `run_completed_utc` on every board refresh.** Rejected. The
168h gate exists to bound the age of the *weekly retrain* (model weights +
`model_quality.json`), which `run_prediction_board` does **not** regenerate.
Stamping a fresh timestamp on a board refresh would falsely signal the model was
retrained — dishonest and prohibited (no unsupported freshness claims).

Option B — **Add a reproducible publish step (accepted).** A single, explicit,
tested code path uploads the *genuine* latest-retrain artifacts (produced by
`weekly-dry-run`) to the hydration blob. This is the honest delivery mechanism:
it publishes real artifacts and never invents freshness. The operator/CI runs
`weekly-dry-run` (real retrain) then `pipeline publish`; the host hydrates them.

Option C — **Have CI push artifacts on deploy.** Deferred. CI runs on push, not
on a retrain cadence, and the retrain is ~10 min and not currently in CI. Option
B is a prerequisite primitive for C and can be wired into a scheduled job later.

## Decision
Implement Option B:

- `storage.blob_sync.publishable_blob_names(data_dir, only_latest_pipeline=True)`
  returns exactly the allowlisted artifacts (newest `pipeline/<date>/` JSON set,
  `silver/odds_observations.sqlite3`, `predictions/latest.json`). The allowlist
  mirrors the host's `_DATA_UPLOAD_BLOB_PATTERN`; no model weights, no raw
  provider payloads, no secrets.
- `storage.blob_sync.publish_artifacts(data_dir, container=None, *, only_latest_pipeline=True)`
  uploads those blobs and returns the count. Pure, injectable container for tests.
- `open_publish_container()` opens a container with `DefaultAzureCredential`
  (works with an operator `az login` or CI federated identity *and* managed
  identity), unlike the host-only `open_container()` which mandates an MI client
  id. Requires `GBSV_NFL_BLOB_ACCOUNT` (or `AzureWebJobsStorage__accountName`)
  and `GBSV_NFL_BLOB_CONTAINER`.
- CLI `gbsv-nfl pipeline publish [--all-pipeline-dirs]` delivers the latest
  retrain artifacts; it no-ops with a clear message when blob env is unset.

## Non-goals
- No change to `ReadinessThresholds`, promotion gates, or staking (hard-PASS).
- Does not promote any stub target or make any model claim.
- Does not auto-run on board refresh; publishing is explicit and operator/CI-driven.

## Evidence / commands
- `uv run gbsv-nfl pipeline weekly-dry-run --season 2026` — real retrain.
- `uv run gbsv-nfl pipeline publish` — upload genuine latest artifacts to blob.
- Unit tests: `tests/unit/test_blob_sync.py` (allowlist + publish round-trip).
