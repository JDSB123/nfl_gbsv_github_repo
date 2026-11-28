# Source Gap Analysis

Evidence review timestamp: 2026-08-15 UTC

This analysis distinguishes documented capability, authenticated entitlement, and actual
NFL response coverage. A source is not production-approved merely because documentation
lists a dataset or endpoint.

## Current source decisions

| Gap | Candidate | Verified fit | Current decision |
| --- | --- | --- | --- |
| Schedule, results, venue/roof observations | nflverse `nfldata` schedules | The official dictionary defines game, date, Eastern kickoff time, teams, neutral location, roof, stadium ID/name, scores, and schedule-level odds columns. The loader identifies this as data maintained by Lee Sharpe. | Implemented for schedule canonicalization. Exact bytes and commit metadata are immutable locally. Not a low-latency feed. |
| Historical play-by-play and football statistics | nflverse ecosystem | The official nflverse overview identifies nflfastR play-by-play back to 1999. | Preferred research foundation, subject to separate artifact contracts and redistribution review. |
| Licensed low-latency stats, injuries, rosters, depth charts, PBP | Sportradar NFL API | Official documentation requires authentication and advertises broad NFL feeds. | Candidate only. Price, rights, history, latency, and actual entitlement remain unproven. |
| Public bet/money percentages | Action Network | Public pages expose some percentages, frequently behind a paid product. No supported public API was established. | No integration. Account credentials are not API authorization; scraping and undocumented endpoints remain prohibited. |
| Venue-hourly weather and historical forecasts | Virtual Crossing Timeline | Official API supports hourly fields, UTC epoch values, observations, forecasts, and licensed historical forecasts. | Adapter implemented. Entitlement and point-in-time historical forecast access remain unproven until an authorized probe. |

## nflverse schedule boundaries

- `gametime` is documented as 24-hour Eastern time regardless of the venue timezone.
- `location` is `Home` or `Neutral`; the designated home team remains in `home_team` for
  international games and Super Bowls.
- `roof` is a game-level observation and can capture open/closed retractable-roof state.
- Stadium coordinates and venue-local timezone are not in the verified schedule schema.
  They remain an explicit unresolved venue-enrichment gap.
- The artifact includes moneyline, spread, total, and associated price columns. Those are
  benchmark metadata, not bookmaker-attributed observations, do not cover all 15 cells,
  and are excluded from direct-quote ingestion and models.
- The artifact has no explicit postponed/cancelled status. Current normalization marks
  score-complete rows final and score-empty rows scheduled, with quality flags documenting
  that inference. Retrieval snapshots preserve later schedule changes.
- A current non-quota fetch verified the exact 46-column schema and normalized 272 records
  for the 2026 season, including eight neutral-site records.

## Remaining hard gaps

1. Complete historical bookmaker-level line movement across all 15 required cells.
2. Written rights and authenticated evidence for public ticket/money splits.
3. Point-in-time historical injuries and depth charts with publication timestamps.
4. Verified venue coordinates, canonical aliases, and venue-local timezone history.
5. Historical forecast issuance snapshots; realized weather cannot substitute for them.

## Minimum paid-source proof criteria

Before selecting any paid source, obtain written terms and run an authorized evaluation:

1. At least one active NFL week and one historical completed week.
2. Every returned sportsbook and all 15 required cells separately.
3. Provider timestamps, corrections, historical as-of semantics, retention, and rights.
4. Trial and paid limits from account evidence rather than assumptions.
5. Stable event/team IDs and mapping/export rights.
6. Explicit production polling and historical backfill costs.

## Sources reviewed

- [nflverse overview](https://nflverse.nflverse.com/)
- [nflreadr schedule loader](https://nflreadr.nflverse.com/reference/load_schedules.html)
- [nflreadr schedule dictionary](https://nflreadr.nflverse.com/articles/dictionary_schedules.html)
- [nfldata schedule repository](https://github.com/nflverse/nfldata)
- [Sportradar NFL API overview](https://developer.sportradar.com/football/reference/nfl-overview)
- [Action Network NFL public betting](https://www.actionnetwork.com/nfl/public-betting)

Official pages and the public nflverse artifact were verified on 2026-08-15 UTC.
