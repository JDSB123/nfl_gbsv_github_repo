# The Odds API Capability Matrix

Evidence review timestamp: 2026-08-14 UTC
Live probe status: `PARTIAL_AUTHENTICATED` (`/sports` and NFL `/events` returned HTTP 200; 272 event records were preserved; quota-header names were present)
NFL sport key from current official documentation: `americanfootball_nfl`

## Evidence policy

The official documentation confirms accepted API routes and market-key vocabulary. It does **not** prove that a given key is currently returned for NFL, a specific event, a specific bookmaker, or this subscription. Those facts remain `UNKNOWN` until captured from authenticated event-markets and event-odds responses. No market key below was guessed.

## Current official endpoints

| Purpose | Documented route | Evidence status |
| --- | --- | --- |
| Sports | `GET /v4/sports` | Official docs; quota cost 0 |
| NFL events | `GET /v4/sports/americanfootball_nfl/events` | Official docs; quota cost 0 |
| Featured odds | `GET /v4/sports/americanfootball_nfl/odds` | Official docs; featured markets only |
| Event market discovery | `GET /v4/sports/americanfootball_nfl/events/{eventId}/markets` | Official docs; cost 1; recently seen keys, not comprehensive |
| Event odds | `GET /v4/sports/americanfootball_nfl/events/{eventId}/odds` | Official docs; additional/period markets, one event at a time |
| Scores | `GET /v4/sports/americanfootball_nfl/scores` | Official route; subscription response not probed |
| Historical featured odds | `GET /v4/historical/sports/americanfootball_nfl/odds` | Paid plans only; this subscription not probed |
| Historical events | `GET /v4/historical/sports/americanfootball_nfl/events` | Paid plans only; this subscription not probed |
| Historical event odds | `GET /v4/historical/sports/americanfootball_nfl/events/{eventId}/odds` | Paid plans only; additional markets documented after 2023-05-03 |

## Immutable 15-cell mapping

`team_totals*` is one provider market containing team-described outcomes. The platform separates those directly quoted outcomes into away and home team-total cells. It never derives either quote from spread or game total.

| Segment | Platform market | Official documented candidate key | Current NFL/book response evidence |
| --- | --- | --- | --- |
| 1Q | Spread | `spreads_q1` | `UNKNOWN` — live probe blocked |
| 1Q | Total | `totals_q1` | `UNKNOWN` — live probe blocked |
| 1Q | Moneyline | `h2h_q1` | `UNKNOWN` — live probe blocked |
| 1Q | Away Team Total | away-team outcome in `team_totals_q1` | `UNKNOWN` — live probe blocked |
| 1Q | Home Team Total | home-team outcome in `team_totals_q1` | `UNKNOWN` — live probe blocked |
| 1H | Spread | `spreads_h1` | `UNKNOWN` — live probe blocked |
| 1H | Total | `totals_h1` | `UNKNOWN` — live probe blocked |
| 1H | Moneyline | `h2h_h1` | `UNKNOWN` — live probe blocked |
| 1H | Away Team Total | away-team outcome in `team_totals_h1` | `UNKNOWN` — live probe blocked |
| 1H | Home Team Total | home-team outcome in `team_totals_h1` | `UNKNOWN` — live probe blocked |
| FG | Spread | `spreads` | `UNKNOWN` — live probe blocked |
| FG | Total | `totals` | `UNKNOWN` — live probe blocked |
| FG | Moneyline | `h2h` | `UNKNOWN` — live probe blocked |
| FG | Away Team Total | away-team outcome in `team_totals` | `UNKNOWN` — live probe blocked |
| FG | Home Team Total | home-team outcome in `team_totals` | `UNKNOWN` — live probe blocked |

No bookmaker is listed as supporting any cell because event-market and event-odds responses have not yet been captured. The authenticated zero-credit probe established access and current NFL event visibility, but it did not establish sportsbook or 15-cell coverage. The next probe must record availability by event, bookmaker, provider timestamp, ingestion timestamp, response hash, and reason for absence.

## Documented quota and timing behavior

- Featured current odds: cost = returned/requested markets × regions as documented; examples show 1 credit per region per market.
- Event odds: cost = unique markets returned × regions; empty data does not count according to the documentation.
- Historical odds: cost = 10 × markets × regions; paid plans only.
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

The pages were fetched on 2026-08-14. Terms and redistribution rights require explicit review before exposing raw/provider data outside authorized use.

## Required authenticated probe

Authenticated progress and remaining work:

1. Complete: call `/sports?all=true` (zero documented quota cost) and receive HTTP 200.
2. Complete: call NFL `/events` (zero documented quota cost), receive HTTP 200, and preserve 272 event records.
3. For a current event, call `/markets?regions=us` and preserve the immutable raw response.
4. Intersect recently seen response keys with the documented scope keys; do not request invented keys.
5. Fetch only returned scope keys from event odds.
6. Emit a 15-row matrix per bookmaker; absent outcomes become `UNAVAILABLE` with response hash, timestamp, and reason.
7. Record only quota-header names/presence in normal console output; persist permitted metadata without exposing the API key.
