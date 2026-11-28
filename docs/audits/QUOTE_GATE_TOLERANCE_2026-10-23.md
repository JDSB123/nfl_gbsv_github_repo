# Quote gate tolerance, post-capture board rebuild, per-market sides (2026-10-23)

## Symptom
After PR 1000 deployed (54843f4b), `GET /api/nfl/fetch` at 05:17 UTC was still
`DEGRADED_RESEARCH_ONLY` with 195/195 cells `DATA_QUALITY_BLOCK`
("board quote differs from the latest complete bookmaker snapshot; rebuild board").

## Root cause
`_quote_for_prediction` required the board's displayed quote to equal the displayed
book's *absolute latest* snapshot. The hourly odds capture (`scheduled_odds_ingestion`,
`:00`) runs independently of board rebuilds (refresh slots every even Central hour
08-22, pregame windows, or a >6h stale board). Every capture after a board build
invalidated every cell until the next rebuild (overnight: hours; daytime: up to ~1h).

## Fix
1. **Gate** (`evaluation/picks.py`): the board offer is matched against the displayed
   book's newest two-sided snapshot **at or before the board build time**
   (`board_quote.board_built_utc`, falling back to the board quote time for older boards).
   A newer snapshot blocks the cell only on a material move:
   - line moved by `MATERIAL_LINE_MOVE_POINTS = 0.5` or more (lines move in half points,
     so any real line change blocks);
   - primary-side no-vig probability moved by more than `MATERIAL_NO_VIG_PROB_MOVE = 0.02`
     (2.0 percentage points, about 10 cents of American price near even money).
   Missing quotes and quotes older than the 8h freshness window still block.
2. **Post-capture rebuild** (`function_app._board_refresh_after_capture`): after each plain
   hourly capture lands, a board-only rebuild runs under the existing model-pipeline lease
   with `wait=False`. A held lease (train/predict in progress) skips the rebuild and never
   disrupts it. No new Azure resources or timers.
3. **Per-market sides** (`pipeline/board_sides.py`): previews (FG and 1H/1Q) publish
   `spread_best_edge_side` and `total_best_edge_side` with `*_basis`. `best_edge_side`
   remains the single spread-first headline for backward compatibility.
4. **Readiness warning**: targets served from the validated stats derivation
   (`STATS_DERIVED_TARGETS`) are no longer listed as stub; `over_1q` stays (not validated).

## Tests
`tests/unit/test_quote_gate_tolerance.py`, `tests/unit/test_post_capture_board_refresh.py`,
`tests/unit/test_readiness_derived_targets.py`, `tests/unit/test_board_sides.py`.
Reproduce: `uv run ruff check . && uv run mypy && uv run pytest -q`.
