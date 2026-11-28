# nflverse Schedule Ingestion Audit

Execution timestamp: 2026-08-15T00:29:23.143107Z

## Executable result

Command: `uv run gbsv-nfl ingest schedule --season 2026`

- Provider: nflverse
- Immutable source commit: `3f376514919d24fa00430b0160f44d9cf1134435`
- Exact CSV SHA-256: `3d7705dcc824361e2e65803d3abedc2f1b554b71eb777963d985dd13a4b29b2a`
- Normalized 2026 records: 272
- Neutral-site records: 8
- Venue/roof observations: 272
- Commercial-provider request credits consumed: 0
- Azure resources mutated: 0

The ignored local raw store contains the exact CSV bytes and GitHub commit metadata.
Tracked machine-readable evidence is in
[`nflverse_schedule_ingestion_verification.json`](nflverse_schedule_ingestion_verification.json).

## Quality result

- Ruff: passed.
- Strict mypy: passed in 34 source/test files.
- Pytest: 49 passed.
- Coverage: 93.79%, above the 80% gate.

The test suite covers immutable commit resolution, exact-byte replay, checksums, strict
schema drift, Eastern daylight/standard time conversion, neutral international games,
historical team abbreviations, reschedule-stable identity, roof states, missing time,
unknown teams, invalid location/roof, partial score state, and odds quarantine.

## Explicit unresolved items

- Venue coordinates and venue-local timezone are not in the schedule artifact.
- Explicit postponed/cancelled source status is unavailable.
- Schedule odds are not sportsbook quotes and are excluded.
- Complete historical direct bookmaker observations for all 15 cells remain unavailable.
