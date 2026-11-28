# NFL DIRECT-MARKET EVIDENCE COLLECTION RUNBOOK

Updated: 2026-10-06 UTC

## Purpose

This runbook preserves the distinction between a direct, observed sportsbook quote
and a derived or assumed line. It defines the safe operational process for growing
the NFL-only evidence needed to evaluate 1Q, 1H, and team-total targets.

It does **not** authorize a provider call, enable a timer, relax a model gate, or
promote a model. The staking policy remains `PASS`.

## Current verified evidence

The read-only audit in [docs/audits/DIRECT_MARKET_COVERAGE_2026-10-05.json](../audits/DIRECT_MARKET_COVERAGE_2026-10-05.json) was generated from the latest
stored Odds API observations with these commands:

```text
uv run gbsv-nfl reports coverage --date 2026-10-05
uv run gbsv-nfl reports freshness --date 2026-10-05
```

The stored snapshot contains 2,130 direct observations across 16 games and 11
books, with the most recent observation at `2026-10-05T20:55:27+00:00`. All 15
segment-market families occur at least once, but coverage is uneven:

| Segment | Market family | Games with direct quotes | Books with direct quotes | Quoted book-game cells |
| --- | --- | ---: | ---: | ---: |
| 1Q | spread, total, moneyline | 5 | 8 | 21 each |
| 1Q | away/home team total | 3 | 2 | 4 each |
| 1H | spread, total, moneyline | 5 | 8 | 25 each |
| 1H | away/home team total | 5 | 3 | 9 each |
| FG | spread, total | 16 | 11 | 164 each |
| FG | moneyline | 16 | 11 | 157 |
| FG | away/home team total | 5 | 4 | 12 each |

This is evidence of availability, not market depth. It does not support a
market-relative promotion for the sparse segment or team-total targets.

## Capture boundary

- `GET|POST /fetch/nfl` is the only paid capture surface. It requires operator
  authorization and Function authentication.
- `/api/nfl`, `/api/nfl/fetch`, `/api/nfl/picks`, and `/api/nfl/diagnostics` are
  read-only dashboard surfaces and must never be used to capture odds.
- No timer trigger is registered. `GBSV_NFL_ENABLE_BOARD_TIMER` is reserved and
  has no effect.
- The hosted capture default is one event per authorized `/fetch/nfl` call.
- The local `ingest odds-snapshot` command defaults to all unambiguously matched
  upcoming events; its event detail budget defaults to five.

The capture implementation stores raw provider payloads before normalization and
only persists market keys the provider actually returned. Missing cells remain
unavailable; no value is filled from another segment, another market, or a
derived team total.

## Operator-authorized capture procedure

Only perform this section after an operator explicitly authorizes paid Odds API
usage and confirms the intended quota budget. Do not place a function key in a
repository file, documentation, test fixture, chat message, or log.

1. Confirm the current stored state with the read-only coverage and freshness
   reports above.
2. Select a bounded NFL event budget. A normal regular-season slate contains at
   most 16 games, but the command must use the actual desired budget.
3. Run the existing authenticated operator workflow or, for a local authorized
   capture, use the existing CLI:

   ```text
   uv run gbsv-nfl ingest odds-snapshot --season 2026 --max-events 16 --detail-event-limit 16
   ```

   This command can spend provider quota. It first requests sport-wide market
   coverage and only makes event-detail requests when the provider rejects the
   full documented market set. It returns observed, inserted, duplicate, and
   dropped quote counts; retain that machine-readable response with the
   operational record.
4. Re-run the read-only coverage and freshness reports for the provider UTC
   date returned by the capture. Record the date, raw-object references, direct
   15-cell coverage, and any missing or dropped quotes.
5. Do not promote a model based on a single capture. Preserve at least two
   pre-kickoff snapshots per evaluated game before using data in line-movement
   or strict same-book CLV analysis.

## Monitoring and stopping conditions

Stop and investigate rather than retrying blindly when any of the following is
observed:

- no canonical upcoming event can be matched;
- the provider returns no documented market key set;
- a capture returns no direct observations;
- the requested direct market family is absent;
- a quote cannot be mapped to a canonical team total; or
- raw payload persistence or the data upload step fails.

Persist the failure reason and preserve prior observations. Do not use a
full-game line as a stand-in for 1Q or 1H, and do not reconstruct a team total
from a spread and total.

## Scheduling decision

Automated capture is intentionally not configured. Adding an Azure timer,
external scheduler, secret distribution, or quota alert changes paid cloud
behavior and requires separate explicit authorization, a quota/cost review,
monitoring design, tests, and an ADR. This runbook is not that authorization.

## Reproducible evidence commands

```text
uv run gbsv-nfl reports coverage --date <provider-utc-date>
uv run gbsv-nfl reports freshness --date <provider-utc-date>
uv run gbsv-nfl reports clv --help
```

Use the output together with the immutable raw references and prediction run IDs
when a sufficiently large forward sample is later evaluated. A new bake-off is
required before any target routing can change.