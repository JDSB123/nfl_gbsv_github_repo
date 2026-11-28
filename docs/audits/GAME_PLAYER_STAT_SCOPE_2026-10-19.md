# Player statistics belong to the game/segment model

Date: 2026-10-19. Base reviewed: `590d5a84b7a0156b662ab536a00ce9209a30dc8c`.
Status: implemented and locally validated; this note is not deployment evidence.
Machine-readable companion: `GAME_PLAYER_STAT_SCOPE_2026-10-19.json`.

## Scope and correction

The user clarified that player statistics should inform game and segment
predictions. The production prediction scope remains the 15 cells required by
`START_HERE.md`: 1Q, 1H and FG, each with spread, total, moneyline, away team total
and home team total. No individual player-prop target was added.

Before this correction, `run_prediction_board` unconditionally invoked three
standalone player-prop publishers, including during zero-capture board refreshes.
They could predict, grade, update CLV and write research ledgers even though
`public_board_view` omitted `player_props` from its response. Merely hiding the
output or disabling odds capture would not have stopped that work.

| Path | Corrected default behavior | Retained capability |
| --- | --- | --- |
| `pipeline/board.py::run_prediction_board` | No prop imports, forecast/publish/grade calls or `player_props` output | Game board, feature health and game prediction ledger publication |
| `ingestion/scheduled_odds.py::run_scheduled_ingestion` | Prop odds disabled; no prop sink initialization while disabled | Explicit research capture behind the existing settings |
| Odds API extra tackle books | Disabled, and only initialized for an enabled prop capture | Existing optional named-book capture |
| BetsAPI prematch props | Disabled independently of Odds API settings | Existing raw and shadow capture functions |
| `props/*.py` and existing data | No deletion or rewriting | Explicit manual research, actual-stat parsers, quotes, ledgers and bundled history |

All callers of the common board function inherit the correction: model pipeline
(`pipeline/model_pipeline.py:600`), lean kickoff refresh (`pipeline/timers.py:609`),
HTTP board-only refresh (`function_app.py:1447`), the older fetch route
(`function_app.py:478`) and CLI board command (`cli.py:825`). No new opt-in output
flag or alternative player prediction path was introduced.

## Game-model player inputs retained

`pipeline/board.py:420` still assembles the existing stats prediction inputs.
It fetches team/unit and passer play-by-play efficiency, QBR, NGS passing,
depth charts, injury reports and snap shares, then calls the existing stats
model. Market comparison remains attached after prediction. No coefficient,
model family, fitted artifact or game-model feature definition changed here.

| Data already used by the game path | Source adapter |
| --- | --- |
| Team/unit EPA, success, pass/rush efficiency and explosive rates; passer EPA/dropbacks and GSIS ID | `providers/nflverse_pbp_efficiency.py` |
| Weekly QB QBR/plays, passing attempts/time to throw, offensive depth and QB order | `providers/nflverse_qb_context.py` |
| Player snap share and position for injury-weighted availability and continuity | `providers/nflverse_snap_counts.py` |
| Injury status, player IDs, position and names | `providers/nflverse_injuries.py`, with existing ESPN fallback |

## Additional actual-player data available for future game features

These parsers remain available, but their outputs are **not currently receiver,
rusher or individual-defender features in the live game-score model**:

- `props/rec_yds_over.py:360` caches the full nflverse weekly player CSV.
  `load_player_history` at 376 groups by raw nflverse `player_id` and retains
  season, week, game ID, team, name, targets and receiving yards. It does not
  normalize passing/rushing yards or carries into the game model.
- `props/solo_tackles_under.py:234` parses actual ESPN solo/total tackles with
  team, name, season/week and optional raw `espn_id`. The final-game box cache
  at 269 and bundled prior-season tackle outcomes remain intact.
- `props/tackles_assists_under.py:143` can enrich ESPN identities from nflverse
  using name and agreeing team; namespace and ambiguity checks need to remain
  explicit in any general adapter. `load_snap_weeks` at 217 produces appearance
  sets from offense/defense/special-teams snaps; `week_totals` at 245 reads actual
  total tackles. These are distinct from the game's existing snap-share adapter.

The prop-only CSV/box caches no longer refresh as a side effect of building a
game board. Existing game providers continue to fetch their own inputs. Reusing
additional actual-player data would require a separate provider/feature boundary,
strictly prior observations and identity resolution, then fitted and validated
game-model features. No prop probability or prop price has been substituted for
a player statistic.

## Configuration and deployment boundary

The existing environment controls now default to false:

- `ODDS_CAPTURE_ENABLE_PLAYER_PROPS`
- `ODDS_CAPTURE_TACKLE_EXTRA_BOOKS`
- `BETSAPI_PROPS_CAPTURE_ENABLED`

No checked-in IaC or deployment script explicitly enables these three controls.
`infra/resources.bicep:259` preserves existing application settings, and line 277
enables the general scheduled odds ingestion service. Therefore a pre-existing
runtime override of a prop flag to true would survive a deployment; source
defaults alone do not prove its absence. Runtime Azure settings were neither
inspected nor modified for this correction. Board prop forecasting is removed
regardless of these environment values.

## Validation

43 tests passed across `test_prediction_board.py`, `test_feature_health.py`,
`test_review_scheduled_props.py` and `test_scheduled_odds.py`. Ruff and strict
mypy passed all six changed Python files.

The new board regression exercises the real board and stats scorer using a
clearly isolated prior-game fixture. It verifies 15 distinct cells, a stats
prediction with `market_inputs_used=false`, PBP/QB/snap/injury provider calls,
zero calls to the three prop publishers, PASS staking and byte-for-byte retained
research history. Provider transport is blocked in that test.

Four new scheduled-capture cases use mocked HTTP responses advertising both
game and player-prop markets at T-24h, T-6h, close and forced close. Default
configuration still captures the game quotes and never requests prop markets,
initializes prop sinks, calls BetsAPI props or fetches extra tackle books. The
existing explicit research opt-in capture tests continue to pass. No external
provider requests, paid captures or Azure setting changes were made.
