# DATA FLOW

Updated: 2026-08-30 UTC

## End-to-end flow

1. Ingestion
- Schedule input is ingested from nflverse and normalized to UTC game start times.
- Odds and weather provider payloads are retrieved for canonical games.
- Historical featured odds (`h2h` / `spreads` / `totals`) are ingested only when The Odds API historical route returns HTTP 200.

2. Raw persistence
- Provider responses are written as immutable content-addressed artifacts.
- Ingestion metadata preserves source, timestamp, and provenance.

3. Normalization
- Provider-specific structures are normalized into canonical observation records.
- Missing segment-market quotes are represented explicitly as unavailable states.

4. Silver storage
- Canonicalized observations are upserted into `data/silver/odds_observations.sqlite3`.
- Duplicate observation IDs are detected deterministically.

5. Coverage and freshness
- Daily coverage/freshness reports evaluate quote completeness and staleness.
- The 15-cell invariant is enforced for outputs and reporting views.
- Coverage is bookmaker-scoped; cell boards may union books. Those facts are not interchangeable.

6. Feature and prediction pipeline
- `weekly-dry-run` and `live-dry-run` build point-in-time-safe feature artifacts.
- FG models use `walk_forward_logistic_fg_baseline` when ≥40 quote-complete rows exist; otherwise `walk_forward_logistic_stub`.
- CLV is null unless two genuine pre-kickoff quotes exist. No silent imputation.
- Operator HTML/CSV emit all 15 cells. Default decision is PASS.

## Deployment flow

1. CI stage validates quality gates and compiles infrastructure templates.
2. CD stage provisions/updates infrastructure with `azd` and deploys function code.
3. Post-deploy verification stage runs authenticated checks and verifies:
- function indexing,
- authenticated `health` response,
- authenticated `scope` response with exactly 15 cells.
- Flex Consumption hostname fallback when ARM/CLI `defaultHostName` is empty.
4. Failure path raises a manual `Rollback Gate` stage before rollback actions.

## Operational boundaries

- Local-only artifacts under `data/pipeline` are not source-controlled.
- Azure mutation is limited to the dedicated NFL resource group `nfl_gbsv_v1.26_az_rg`.
- No provider secret values are persisted in repository files or logs.
- Code host is Azure DevOps `nfl_gbsv_AZDO` only.
