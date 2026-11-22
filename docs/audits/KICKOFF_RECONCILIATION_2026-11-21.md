# Kickoff reconciliation for stale nflverse kickoffs (2026-11-21)

## Defect
On Sat 2026-11-21, nflverse `games.csv` still listed JAX@NYG at 18:00Z (12:00 PM CST) and
PIT@PHI at 21:25Z (3:25 PM CST). The league had swapped them; ESPN and the Odds API carried
PIT@PHI at 18:00Z and JAX@NYG at 21:25Z.

Effects:
- The odds matcher allows 30 minutes, so every capture logged `Unmatched event skipped` for
  both games. All 30 of their cells were blocked for a missing two-sided quote.
- Both games' weather was keyed to the wrong hour.
- Pick-card expiry and pre-kickoff roster snapshot timing followed the wrong slot.

## Fix
1. **Schedule kickoffs (`providers/espn_schedule.py`, wired into `NflverseSchedules.fetch`).**
   - Applies to games that are not final and kick off between 6 hours ago and 10 days from
     now.
   - For those games, the ESPN scoreboard for the same season type and week is read (15-minute
     in-process cache).
   - When ESPN lists exactly one game with the same home and away teams and a different
     kickoff, ESPN's kickoff replaces `scheduled_start_utc`. The record is flagged
     `kickoff_reconciled_espn` and `KICKOFF_RECONCILED` is logged.
   - Every consumer reads its kickoff from this record: weather hour/fill, pick-card
     expiry/candidate window, kickoff windows, pre-kickoff roster snapshot, board, and odds
     matching.
   - Fails open: if ESPN is unavailable or ambiguous, the nflverse kickoff is kept (logged).
2. **Odds matcher (`ingestion/odds_snapshot._match_event_to_schedule`).**
   - The 10- and 30-minute steps are unchanged.
   - New last step: if exactly one game with the same home and away teams is within 4 days
     (the same week), match it and log `KICKOFF_MISMATCH` with both kickoffs.
   - Two or more candidates still don't match.
   - This keeps quotes flowing even if ESPN is down.

No overrides, no data edits, and no model, staking or gate changes.

## Tests
- `tests/unit/test_espn_kickoff_reconcile.py`:
  - ESPN parsing and team names;
  - week mapping;
  - the swap case (reconciled and logged);
  - an ambiguous ESPN case kept;
  - final and distant games untouched;
  - fetch parameters, and failing open on a 503.
- `tests/unit/test_odds_snapshot.py`:
  - the JAX@NYG/PIT@PHI swap matches;
  - a unique 31-minute offset matches with `KICKOFF_MISMATCH`;
  - two same-week candidates and a game outside the week still don't match.

## Not changed: retractable-roof imputation
Blank `roof` before kickoff at retractable venues (ARI, ATL, DAL, HOU, IND) makes the model
treat the game as outdoors. Training and backtests use nflverse's realized post-game `roof`;
they have no pregame venue-history rule to reuse. Imputing one would be a new, unvalidated
rule. The 2026 open-roof rate at these venues is 8 of 25 completed games, against 41 of
339 in 2018-2025. Any imputation needs its own validation and owner approval.
- Affected 2026 games: all 25 completed retractable-venue home games were served pregame with
  a blank roof.
- 18 such games remain, starting with TEN@DAL on 2026-11-22.
