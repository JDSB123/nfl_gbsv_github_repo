# nflverse Schedule Ingestion Contract

Verified: 2026-08-15 UTC

## Source

- Repository: <https://github.com/nflverse/nfldata>
- Maintained artifact: `data/games.csv`
- Official loader: <https://nflreadr.nflverse.com/reference/load_schedules.html>
- Official dictionary: <https://nflreadr.nflverse.com/articles/dictionary_schedules.html>

The moving branch URL is used only to identify the source. Ingestion queries the GitHub
commit API for the latest commit affecting the artifact and then downloads the CSV from
an immutable raw URL containing that 40-character commit SHA.

## Raw and provenance contract

Each fetch persists before normalization:

1. The exact GitHub commit metadata response as content-addressed JSON.
2. The exact CSV response bytes as content-addressed CSV.
3. UTC retrieval time, commit SHA, moving source URL, immutable URL, SHA-256, exact
   columns, and both raw-object references.

Compressed objects use deterministic gzip metadata and are never overwritten. Replay
verifies the SHA-256 before returning bytes.

## Schema and normalization

- The current contract is the exact ordered 46-column header verified on 2026-08-15.
- Missing, added, reordered, or duplicate columns stop ingestion as schema drift.
- `gameday` plus `gametime` is interpreted using `America/New_York`, because the official
  dictionary states that kickoff time is Eastern regardless of venue, then converted to
  an aware UTC value.
- The original date, time, and source timezone name remain on every normalized record.
- NFL aliases are resolved exactly; unknown teams are quarantined rather than guessed.
- Canonical game identity uses season, season type, week, and canonical teams, so a
  changed kickoff does not create a new identity.
- `location=Neutral` is explicit. The designated source home team remains the canonical
  home team.
- Stadium ID/name and roof state create a source-mapped venue/roof observation for each
  game. Coordinates and venue-local timezone are not supplied and are not fabricated.
- Complete score pairs infer `final`; absent score pairs infer `scheduled`. Partial score
  pairs fail. The source does not expose explicit postponed/cancelled status, which is
  recorded as a quality limitation.

## Odds exclusion

The eight schedule-level moneyline, spread, total, and price fields are intentionally not
mapped into `OddsObservation`. They are not bookmaker-attributed, do not represent
point-in-time movement, and cannot satisfy the exact 15-cell direct-quote contract.

## Reproducible validation

- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run gbsv-nfl ingest schedule --season 2026`

## Kickoff reconciliation (2026-11-21)

nflverse can lag a league time change. For games that are not final and kick off between 6
hours ago and 10 days from now, `NflverseSchedules.fetch` compares each kickoff with the ESPN
scoreboard for the same season type and week (`providers/espn_schedule.py`).
- When ESPN lists exactly one game with the same home and away teams at a different time,
  ESPN's kickoff becomes `scheduled_start_utc`. The record is flagged
  `kickoff_reconciled_espn` and `KICKOFF_RECONCILED` is logged.
- No match, an ambiguous match, or an ESPN error keeps the nflverse kickoff.
- The Odds API matcher also accepts the only same-teams game within 4 days when the kickoff
  differs by more than 30 minutes, and logs `KICKOFF_MISMATCH`.

See `docs/audits/KICKOFF_RECONCILIATION_2026-11-21.md`.
