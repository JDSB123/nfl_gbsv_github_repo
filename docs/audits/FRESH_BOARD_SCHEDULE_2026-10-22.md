# Fresh board without the nightly run (2026-10-22)

The board and pick card were only refreshed by the nightly train (which deferred and
died on Oct 22) and pregame/kickoff windows. New schedule inside `model_pipeline_timer`
(every 15 min, under the existing `model-pipeline` blob lease; a held lease skips the tick):

| Job | When | What | Duration |
|---|---|---|---|
| **Refresh slot** (new) | `:00` tick of 08,10,12,14,16,18,20,22 CT on game-relevant days (a game today or yesterday, CT); 08:00 CT only on other days | Predict pipeline with window key `refresh:<season>:<YYYY-MM-DD-HH CT>` (idempotent per slot): nflverse injuries, Visual Crossing weather (8-day horizon, soonest first, capped at `weather_venue_limit_per_run`=10 venues/run, stops on 429), features, predictions from the cached model, board rebuild, artifacts published -> next `:10`/`:40` snapshot updates the card | ~4 min |
| **Post-game retrain** (new) | Any tick after every game of a CT game day has a final score and the last kickoff is >= 4 h old, unless the current model was trained after that slate | Queues one `train` request (marker `pipeline-requests/v1/postgame/<season>/<day>.json` prevents duplicates); it runs on the next quiet tick, 40-min budget per invocation, resumes from the checkpoint | 40-80 min over 1-2 ticks |
| Pregame lean board (unchanged) | Games within 6 h | Lean board rebuild | ~90 s |
| Kickoff predict (unchanged) | 90 min before kickoffs | Predict pipeline | ~4 min |
| Nightly daily (unchanged, backup) | 03:00 UTC Mon/Thu/Sat/Sun | Train | 40-80 min |
| Picks snapshot (unchanged) | :10 / :40 | Card | ~3 min |

Collision rules
- Refresh only at the `:00` tick: the `:40` snapshot (~3 min) is finished, and the ~4 min
  refresh ends before `:10`.
- Skipped on a tick where the daily or a kickoff predict window ran (they already rebuilt
  everything); manual/train queue requests run only on ticks with no window (unchanged), so
  a refresh tick defers them by 15 min.
- Function timeout 2 h: refresh ~4 min; trains are budgeted at 40 min per invocation.
- Visual Crossing: at most 8 refreshes x 10 venues = 80 fetches/day on game days
  (previously unlimited per kickoff run), 429 stops the run's weather loop.

Tests: `tests/unit/test_refresh_schedule.py`.
