# DATA FLOW

Updated: 2026-08-21 UTC

## End-to-end flow

1. Ingestion
- Schedule input is ingested from nflverse and normalized to UTC game start times.
- Odds and weather provider payloads are retrieved for canonical games.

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

6. Feature and prediction pipeline
- `weekly-dry-run` builds point-in-time-safe feature artifacts.
- Current model output is a local baseline stub (`walk_forward_logistic_stub`) pending historical entitlement evidence.

## Deployment flow

1. CI stage validates quality gates and compiles infrastructure templates.
2. CD stage provisions/updates infrastructure with `azd` and deploys function code.
3. Post-deploy verification stage runs authenticated checks and verifies:
- function indexing,
- authenticated `health` response,
- authenticated `scope` response with exactly 15 cells.
4. Failure path raises a manual `Rollback Gate` stage before rollback actions.

## Operational boundaries

- Local-only artifacts under `data/pipeline` are not source-controlled.
- Azure mutation is limited to the dedicated dev environment.
- No provider secret values are persisted in repository files or logs.
