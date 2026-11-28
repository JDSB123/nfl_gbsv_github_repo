# NFL Reliability, Model, and Canonicalization Audit — 2026-09-21

## Verdict

**Research serving: DEGRADED, explicit. Production staking: NO-GO / PASS.**

The system now builds all 15 required prediction targets and returns all 15 cells, but strict
readiness correctly remains false because four targets did not earn promotion:

- `home_win`: no skill over no-vig market (`-0.0932`);
- `home_win_1h`: no skill over no-vig market (`-0.0411`);
- `home_win_1q`: no skill over no-vig market (`-0.0196`);
- `over_1q`: paired MSE gain lower 95% bound `-0.2666`.

No code or configuration flag converts these failures into production bets. Dashboard fetches can
return the explicit research card as `DEGRADED_RESEARCH_ONLY`, with `ready=false` and blockers.

## Critical correctness fixes

1. **FG spread sign:** nflverse expected home margin is negated into sportsbook home-handicap
   convention before grading/pricing.
2. **Underdog selection:** pick side is selected by the larger model-vs-market edge, not by
   `p > 0.5`.
3. **No fake market priors:** every scored cell requires a fresh, non-live, pre-kickoff, two-sided
   no-vig quote at a comparable line.
4. **No period-score fallback:** 1Q/1H labels require explicit PBP `quarter_end`; FG finals never
   substitute.
5. **No mutable nflverse fallback:** failure to resolve an immutable commit now raises; it does not
   download an unpinned branch.
6. **No fake CLV:** cross-book average movement is no longer called CLV. Strict CLV requires two
   complete same-book snapshots at the same line.
7. **No staking override:** the legacy unlock request is recorded and rejected.

## Final artifact evidence

Command:

`uv run gbsv-nfl pipeline weekly-dry-run --season 2026 --weather-venue-limit 16`

Result:

- seasons: `2022, 2023, 2024, 2025, 2026`;
- feature rows: `1,411`;
- prediction targets: `15`;
- per-target prediction rows: `1,379–1,395`;
- ingestion errors: `0`;
- source gaps: `0`;
- unresolved venues: `0`;
- normalized weather rows inserted on the validated `--weather-venue-limit 16` run: `48`;
- final label-only rerun used `--weather-venue-limit 0`, inserted `0`, and recorded all `241`
   provider-budget skips explicitly; silver weather store total: `2,808` rows;
- feature rows with timestamped weather: `195`;
- feature rows with canonical prior key-player-ID availability: `1,331`;
- feature rows with prior referee tendency: `1,151`.

### Promoted continuous targets

| Target | Skill vs training mean | Paired MSE gain lower 95% |
| --- | ---: | ---: |
| FG spread | 0.0887 | 25.5152 |
| FG total | 0.0418 | 9.0237 |
| 1H spread | 0.0460 | 6.4808 |
| 1H total | 0.0238 | 1.1635 |
| 1Q spread | 0.0216 | 0.9916 |
| 1Q total | 0.0041 | **-0.2666 (blocked)** |
| FG away team total | 0.0619 | 7.9383 |
| FG home team total | 0.0685 | 9.4824 |
| 1H away team total | 0.0306 | 1.4430 |
| 1H home team total | 0.0427 | 2.3581 |
| 1Q away team total | 0.0130 | 0.1128 |
| 1Q home team total | 0.0135 | 0.1647 |

All team-total models predict the team's score directly and price only against direct sportsbook
team-total quotes. They are not derived from spread/total algebra.

## Point-in-time and canonicalization controls

- Canonical games are deterministic from season/type/week/teams; provider IDs remain mappings.
- Team aliases resolve exactly; unknown aliases raise.
- Venue IDs are deterministic from nflverse stadium IDs. All active 2025–2026 venues, including
  Melbourne, Rio, Paris, Madrid, and Munich, have sourced coordinates and IANA timezones.
- QB/coach/ref text is normalized before continuity comparisons.
- Injury players retain canonical UUIDs derived from explicit GSIS IDs; names are not used to
  invent IDs.
- Odds and weather are cut off at the row's explicit as-of timestamp.
- Weather rows retain forecast hour, ingestion timestamp, and raw source reference.
- Travel timezone shifts use `zoneinfo` at kickoff, including DST.
- H2H history spans prior seasons and only prior kickoffs.

## Serving and dashboard contract

- Fetch schema: `nfl-fetch-v2`.
- Pick schema: `nfl-pick-card-v2`.
- Exactly 15 rows per candidate game.
- Strict readiness validates quote freshness, prediction age, clean run manifest, source gaps,
  artifact structure, target counts, game counts, and promotion for all configured targets.
- Strict clients fail closed. Dashboard-safe routes return HTTP 200 degraded research payloads
  with `ready=false`, blockers, all cells, and `staking_policy=PASS`.

Latest runtime check:

- quote-window observations: `24,250`;
- strict readiness: `false`;
- blockers: the four unpromoted targets above;
- current 24h card: `15` cells, `7` research leans, `4` model-quality blocks, `0` official bets.

## Executable proof

- `uv run ruff check .` — passed.
- `uv run mypy --no-incremental` — passed.
- `uv run python -m pytest -q` — `288 passed`, coverage `84.06%` (required `80%`).
- `uv run python scripts/secret_scan.py` — `secret_scan_findings=0`.

## Remaining model work (not hidden)

1. Replace or recalibrate moneyline models; none currently beats the no-vig market.
2. Improve 1Q total until paired out-of-time improvement is significant.
3. Accumulate genuine same-book two-snapshot CLV and require beat-close evidence before any
   staking policy can be proposed.
4. Public betting percentages remain unavailable because no timestamped, licensed feed is
   integrated. Sharp/square book comparison is diagnostic only.
5. Same-week injury statuses remain unavailable to modeling because the current feed has no
   publication timestamp; prior-week values are used explicitly.

These are promotion blockers, not reasons to fabricate values or lower gates.
