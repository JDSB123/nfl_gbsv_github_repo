# Odds History Expansion Audit (Phase 3)

**Date**: 2026-08-20
**Target**: Observation history idempotency and freshness reporting

## Overview
Phase 3 establishes idempotency for odds ingestion to prevent duplicates and introduces a freshness report to track snapshot coverage accurately.

## Actions Performed
1. **Idempotency Verification**: 
   - Re-ran the live `odds-snapshot` ingest command. 
   - An initial run produced `inserted_count: 106` and `duplicate_count: 0` because new odds/timestamps had appeared since the prior run.
   - Re-running the command immediately produced `inserted_count: 0` and `duplicate_count: 106`, demonstrating full idempotency without overwriting deterministic `observation_id` primary keys.
   - A dedicated unit test was added to guarantee this behavior structurally.

2. **Freshness Report**:
   - Added a `uv run gbsv-nfl reports freshness` command.
   - For `2026-08-20`, it output exactly 1 game covered, 106 observations (or more with new snapshots), and a valid `quoted_cell_count_distribution`. 
   - When run against an empty date (`2026-08-21`), it successfully reported 0 counts across the board.

3. **Second Live Pull**:
   - **Happened**: Yes.
   - **Reason**: To verify that the ingestion correctly handled live API data and to confirm that duplicate counts register correctly on immediate re-runs.

4. **15-Cell Invariant**:
   - The coverage report verified that all groups successfully retained exactly 15 cells. Missing segments (e.g. some 1Q lines) explicitly report a `quote_count` of 0 instead of inventing data.

## Quality Gates
- All tests passing without any `PYTHONPATH` hacks (resolved via `pyproject.toml` updates).
- Line lengths and code styles fully compliant with `ruff`.
- Strict `mypy` passing.
- 0 secrets exposed.
