# The Odds API Capability Matrix

Evidence review timestamp: 2026-08-30 UTC
Live probe status: `AUTHENTICATED` (`/sports` and NFL `/events` HTTP 200; 272 event records; quota-header names present)
Historical probe status: `ENTITLED` (`/historical/sports/americanfootball_nfl/events` HTTP 200; 29 events at 2025-12-07T17:00:00Z)
NFL sport key from current official documentation: `americanfootball_nfl`

## Evidence policy

The official documentation confirms accepted API routes and market-key vocabulary. It does **not** prove that a given key is currently returned for NFL, a specific event, a specific bookmaker, or this subscription. Those facts remain `UNKNOWN` until captured from authenticated event-markets and event-odds responses. No market key below was guessed.

## Current official endpoints

| Purpose | Documented route | Evidence status |
| --- | --- | --- |
| Sports | `GET /v4/sports` | Official docs; quota cost 0; HTTP 200 |
| NFL events | `GET /v4/sports/americanfootball_nfl/events` | Official docs; quota cost 0; HTTP 200; 272 records |
| Featured odds | `GET /v4/sports/americanfootball_nfl/odds` | Official docs; featured markets only |
| Event market discovery | `GET /v4/sports/americanfootball_nfl/events/{eventId}/markets` | Official docs; cost 1; recently seen keys, not comprehensive |
| Event odds | `GET /v4/sports/americanfootball_nfl/events/{eventId}/odds` | Official docs; 2026-08-30 capture for NE @ SEA, 144 observations, 12 requested keys |
| Scores | `GET /v4/sports/americanfootball_nfl/scores` | Official route; subscription response not probed |
| Historical featured odds | `GET /v4/historical/sports/americanfootball_nfl/odds` | Paid; **ENTITLED**; five FG featured snapshots ingested 2025-09-07 through 2026-01-04 (`h2h`,`spreads`,`totals` only) |
| Historical events | `GET /v4/historical/sports/americanfootball_nfl/events` | Paid; **ENTITLED**; HTTP 200; 29 events at 2025-12-07T17:00:00Z |
| Historical event odds | `GET /v4/historical/sports/americanfootball_nfl/events/{eventId}/odds` | Paid; **ENTITLED**; 1Q/1H/team_totals returned 2025-12-07 |
| Historical sport odds additional | `GET /v4/historical/sports/americanfootball_nfl/odds` with period keys | Paid; **ENTITLED**; 10 Sunday+Thursday stamps ingested `us` then `us,eu` |

## Immutable 15-cell mapping

`team_totals*` is one provider market containing team-described outcomes. The platform separates those directly quoted outcomes into away and home team-total cells. It never derives either quote from spread or game total.

Live evidence below is from the 2026-08-30 event-odds capture for `nfl-15d72e8f-ce2e-5ed8-8f0f-8a15f4d6adc2` (NE @ SEA). Historical featured evidence is FG `h2h`/`spreads`/`totals` only.

| Segment | Platform market | Official documented candidate key | Current NFL/book response evidence |
| --- | --- | --- | --- |
| 1Q | Spread | `spreads_q1` | OBSERVED live (FanDuel on NE @ SEA 2026-08-30). Historical featured: UNAVAILABLE |
| 1Q | Total | `totals_q1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1Q | Moneyline | `h2h_q1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1Q | Away Team Total | away-team outcome in `team_totals_q1` | OBSERVED live (DraftKings). Historical featured: UNAVAILABLE |
| 1Q | Home Team Total | home-team outcome in `team_totals_q1` | OBSERVED live (DraftKings). Historical featured: UNAVAILABLE |
| 1H | Spread | `spreads_h1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1H | Total | `totals_h1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1H | Moneyline | `h2h_h1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1H | Away Team Total | away-team outcome in `team_totals_h1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| 1H | Home Team Total | home-team outcome in `team_totals_h1` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| FG | Spread | `spreads` | OBSERVED live (FanDuel) and in historical featured snapshots |
| FG | Total | `totals` | OBSERVED live (LowVig on this board) and in historical featured snapshots |
| FG | Moneyline | `h2h` | OBSERVED live (FanDuel) and in historical featured snapshots |
| FG | Away Team Total | away-team outcome in `team_totals` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |
| FG | Home Team Total | home-team outcome in `team_totals` | OBSERVED live (FanDuel). Historical featured: UNAVAILABLE |

Book-level coverage on 2026-08-30: `full_15_count=0`, `max_quoted_cells=13`. Game-level union for NE @ SEA reached 15/15 across FanDuel/DraftKings/LowVig. Those are different facts.

## Documented quota and timing behavior

- Featured current odds: cost = returned/requested markets × regions as documented; examples show 1 credit per region per market.
- Event odds: cost = unique markets returned × regions; empty data does not count according to the documentation.
- Historical odds: cost = 10 × markets × regions; paid plans only. This subscription accepted historical featured requests.
- Scores: cost 1 without `daysFrom`, 2 with `daysFrom`; live scores are documented as updating approximately every 30 seconds.
- Additional markets are documented as updating at one-minute intervals, but response `last_update` remains the authoritative observation timestamp.
- Quota response headers: `x-requests-remaining`, `x-requests-used`, `x-requests-last`.
- A numeric request-per-second limit was not present in the captured official material. HTTP 429 is documented; no numeric rate is asserted here.
- Historical featured snapshots are documented from 2020-06-06 at 10-minute intervals and at 5-minute intervals from September 2022. The returned snapshot is the closest snapshot at or before the requested timestamp.
- Additional historical event markets are documented from 2023-05-03T05:30:00Z at 5-minute intervals.
- Current odds include upcoming/live events and omit completed events. Event disappearance must become explicit unavailability, not stale current odds.

## Sources

- [Odds API v4 documentation](https://the-odds-api.com/liveapi/guides/v4/)
- [Official betting-market catalog](https://the-odds-api.com/sports-odds-data/betting-markets.html)
- [Official terms](https://the-odds-api.com/terms-and-conditions.html)

The pages were fetched on 2026-08-14. Authenticated historical and live event-odds evidence was captured 2026-08-30. Terms and redistribution rights require explicit review before exposing raw/provider data outside authorized use.

## Required authenticated probe

Authenticated progress and remaining work:

1. Complete: call `/sports?all=true` (zero documented quota cost) and receive HTTP 200.
2. Complete: call NFL `/events` (zero documented quota cost), receive HTTP 200, and preserve 272 event records.
3. Complete: current-event `/odds` with documented scope keys for NE @ SEA on 2026-08-30.
4. Complete: historical `/events` entitlement probe HTTP 200.
5. Complete: historical featured `/odds` for five Sunday snapshots (`h2h`,`spreads`,`totals`).
6. Remaining: period **scores** (PBP) before any 1Q/1H model. Quotes are in silver.
7. Remaining: book-complete 15-cell series (currently max 13 at book level).
8. Record only quota-header names/presence in normal console output; persist permitted metadata without exposing the API key.
