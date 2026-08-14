# Source Gap Analysis

Evidence review timestamp: 2026-08-14 UTC

This analysis distinguishes documented capability from authenticated entitlement and actual NFL response coverage. No source is approved for production solely because its documentation lists an endpoint.

## Current gaps and ranked candidates

| Rank | Gap | Candidate | Documented fit | Current decision |
| ---: | --- | --- | --- | --- |
| 1 | NFL schedule, results, play-by-play, team/player stats | nflverse / nflfastR release data | PBP back to 1999; complete regular/postseason seasons; documented nightly in-season updates; schedule and weekly roster releases | Best bootstrap/research candidate. Validate every release schema/checksum and review upstream NFL data rights before redistribution. Not a low-latency live feed. |
| 2 | 1Q/1H sportsbook redundancy and betting splits | SportsDataIO NFL API | Official docs list period odds, period line movement, team props, betting metadata, active books, and money/bet percentage split endpoints | Highest-priority commercial proof-of-concept. Actual 15-cell/team-total coverage, historical depth, price, and entitlement are `UNKNOWN` until account/key and responses exist. Use only documented API, never site scraping. |
| 3 | Licensed low-latency stats, injuries, rosters, depth charts, PBP | Sportradar NFL API v7 | Official docs list all NFL games at full coverage, real-time PBP/stats, weekly injuries/depth charts, rosters and change logs; authentication required | Strong enterprise stats candidate. Pricing, licensing rights, historical entitlement and betting-market fit require commercial confirmation. |
| 4 | Public bet/money percentages | Action Network | Current NFL page visibly offers ticket/money percentages, much of it under Action PRO | Do not integrate now. No supported public API was identified in reviewed official pages. Browser scraping/undocumented endpoints are prohibited pending explicit written authorization and API terms. |
| 5 | Venue-hourly weather and historical forecasts | Virtual Crossing Timeline | Official API supports hourly fields, UTC epoch, observations, forecasts and licensed historical forecasts | Adapter implemented. Actual entitlement remains `UNKNOWN` until key is configured; observed history cannot substitute for historical forecasts. |

## SportsDataIO details that require proof

Official current documentation identifies:

- `AlternateMarketGameOddsByWeek/{season}/{week}` for latest non-full-game odds such as first half or first quarter.
- `AlternateMarketGameOddsLineMovement/{scoreid}` for period line movement.
- `PreGameOddsByWeek/.../{sportsbookgroup}` and corresponding line-movement endpoints for full plus partial games.
- Betting metadata for MarketType, BetType, PeriodType, OutcomeType and supported resulting combinations.
- Team props through Betting Markets endpoints and MarketType `3`.
- Betting split endpoints by market and game, with documented 15-minute call intervals.
- Eastern-time dates in the data dictionary, requiring explicit timezone normalization.

These descriptions do not establish away/home team-total availability for every required period, sportsbook availability, or subscription rights. A proof-of-concept must capture metadata first, enumerate returned IDs, preserve raw responses, and emit `UNAVAILABLE` for every absent cell.

## Minimum purchase/proof criteria

Before selecting a paid source, obtain written terms and run a small authorized evaluation covering:

1. At least one active NFL week and one historical completed week.
2. Every returned sportsbook and all 15 required cells separately.
3. Provider timestamps, correction behavior, historical as-of semantics, retention and redistribution rights.
4. Trial and paid rate limits from account evidence, not guesses.
5. Stable event/team IDs and mapping/export rights.
6. Explicit costs for production polling and historical backfill.

## Sources reviewed

- [nflverse](https://nflverse.nflverse.com/)
- [nflfastR](https://github.com/nflverse/nflfastR)
- [nflverse-data releases](https://github.com/nflverse/nflverse-data/releases)
- [Sportradar NFL API overview](https://developer.sportradar.com/football/reference/nfl-overview)
- [SportsDataIO NFL API documentation](https://sportsdata.io/developers/api-documentation/nfl)
- [SportsDataIO NFL data dictionary](https://sportsdata.io/developers/data-dictionary/nfl)
- [SportsDataIO terms](https://sportsdata.io/terms-of-service)
- [Action Network NFL public betting](https://www.actionnetwork.com/nfl/public-betting)

Official pages were fetched on 2026-08-14. The SportsDataIO terms prohibit unauthorized automated scraping; only authorized APIs are candidates.
