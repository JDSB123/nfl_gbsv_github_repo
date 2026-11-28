# NO_SILENT_FAILURES_2026-09-21

> **Superseded by** [RELIABILITY_MODEL_CANONICALIZATION_2026-09-21.md](RELIABILITY_MODEL_CANONICALIZATION_2026-09-21.md), which contains the final 15-target artifacts, strict promotion verdict, and current proof. Historical counts below are retained for audit chronology.

Directive: **"NO SILENT FAILURES OR ASSUMPTIONS OR FALLBACKS."**

Every stage now either produces a value with provenance or states exactly why it could not.
Nothing below is claimed without an executable check listed in *Proof*.

## Critical correctness finding (not just hygiene)

**FG spread labels were sign-inverted before this pass.**

`build_dataset` passed nflverse `spread_line` (expected *home margin*, positive = home
favoured) directly into `_binary_cover(home, away, home_handicap)`, which expects the
*sportsbook home handicap* (negative = home favoured). A home team favoured by 8.5 that won by
7 was therefore labelled as covering. The FG `home_cover` model, its CLV, and any prior FG
spread evaluation built on those labels are invalid and have been regenerated.

Fix: `home_spread_handicap = -spread_line`, used for the label, for `line_used`/`close_line`,
and for CLV. Rows carry `spread_line_convention="nflverse_home_margin"`; predictions and
pick rows carry `line_convention="home_handicap"` (spreads) or `"total"` (totals).
Regression: `tests/unit/test_build_dataset.py` (8.5 favourite, wins by 7 → `home_cover == 0`),
`tests/unit/test_models.py::test_walk_forward_spread_uses_home_handicap_convention`.

## Removed silent behaviours

| Area | Before | Now |
| --- | --- | --- |
| `pipeline weekly-dry-run` | `suppress(Exception)` around odds and weather ingestion; unresolved venues skipped silently; `p["clv"] = None` injected; `.get(..., default)` on quality | Exit 2 on provider error unless `--continue-on-ingestion-error` (then echoed to stderr **and** recorded); every skip recorded; missing `clv` raises; direct indexing; `pipeline_run.json` manifest with `ingestion_errors`, `ingestion_skips`, `source_gaps`, `fold_skips_by_target`, `dataset_row_count`; empty dataset refuses to write artifacts |
| `build_dataset` | Provider failures for stats/injuries/pbp/schedule swallowed → features silently `None` | `df.attrs["source_gaps"]` records `{season, source, error_type, error}`; echoed by CLI |
| `walk_forward_train_predict` | Broad `except Exception: continue`; missing target column silently produced zero rows | `FoldSkip(fold_id, reason)` for empty dataset, dropped rows, no test rows, `< MIN_TRAIN_ROWS`, single class, estimator error; missing target raises `KeyError` |
| Spread consensus (`_segment_close_line`, `_get_consensus_line`) | Home and away spread quotes averaged together (−3 and +3 → 0); live quotes included | Home-side only via `classify_quote_side`; live excluded; totals restricted to over/under sides |
| Weather in features | Observation vs schedule value chosen silently | `weather_source ∈ {"observation","schedule",None}` on every row |
| Pick card market baseline | 50/50 "even prior" when only a line existed; single-side implied probability (vig included) | `consensus_for_cell`: latest quote per (book, side), both sides required at the model's line (away spread must equal −line), median no-vig across books, live/post-kickoff/stale/future quotes excluded; otherwise `MarketQuoteUnavailable(reason, observed_lines, candidate_book_count)` |
| Pick card window | Lookahead silently widened; candidates pulled from beyond the window; `effective_lookahead_hours` / `lookahead_fallback_applied` | Never widened. `candidate_window.note` states the next scheduled kickoff when empty; `quote_window` states the exact observation bounds |
| Pick card artifacts | Missing files / malformed rows produced empty or partial cards | `PickArtifactError` on missing file, non-list, non-object row, missing `game_id`, unknown target, duplicate rows |
| Pick card blocking | Generic block | Specific `blocked_reason` per cell and a `blocked_reasons` histogram in the payload |
| Readiness | "Latest observation date" guessed; artifact load errors swallowed into "0 rows"; `quote_date_selection` | Explicit serving window `[now − max_age, now]` via `ObservationStore.between_utc`; `PredictionArtifactLoad.errors` surface as `prediction artifact error: ...` blockers; rows missing identity or `model_quality` counted and blocked |
| `parse_required_targets_csv` | Empty or unknown targets fell back to defaults | `None` → default; provided-but-empty or unknown → `ValueError` |
| Team-total quotes | Side text matched loosely | Team token must match the market's team, else the quote is ignored (never attributed to the wrong team) |

## New modules

- `src/gbsv_nfl/pricing/sides.py` — canonical side classification (`classify_team_side`,
  `classify_direction`, `classify_quote_side`).
- `src/gbsv_nfl/evaluation/market_quotes.py` — `consensus_for_cell`, `TwoSidedConsensus`,
  `MarketQuoteUnavailable`.
- `ObservationStore.between_utc(start_utc, end_utc)` — tz-aware, inclusive, cross-midnight safe.

## Proof

```text
uv run python -m pytest            -> 237 passed, coverage 85.21% (gate 80%)
uv run ruff check .                -> All checks passed!
uv run mypy                        -> Success: no issues found in 99 source files
uv run python scripts/secret_scan.py -> secret_scan_findings=0
uv run gbsv-nfl pipeline weekly-dry-run --season 2026
  -> Pipeline dry-run complete for season 2026 (ingestion_errors=0, source_gaps=0)
  -> data/pipeline/2026-09-21/pipeline_run.json: rows=557, ingestion_skips=241
     (all "venue ... has no coordinates"), fold skips recorded per target
uv run gbsv-nfl reports readiness --no-fail-on-blockers
  -> ready=True, serving_window observation_count=12622, artifact_errors=[]
uv run gbsv-nfl reports picks-today --season 2026 --lookahead-hours 24
  -> candidate_window: 1 scheduled game (NYG @ LAR, 2026-09-22T00:15Z)
  -> pick_count=3 (all LEAN, staking PASS), blocked_count=10
  -> blocked_reasons: 6 team-total model not enabled;
                      1 each missing prediction row for home_cover_1h / home_cover_1q / over_1h / over_1q
  -> scored cells carry market_probability_method=consensus_no_vig, market_book_count 6–11,
     market_quote_asof_utc, line_convention
```

### What the regenerated run exposes (not hidden)

- `home_cover_1h`, `over_1h`, `home_cover_1q`, `over_1q`: **0 predictions**, 40 folds each skipped
  with `insufficient labelled training rows`. Segment spread/total labels need period scores from
  play-by-play for enough historical seasons; until then those cells block explicitly.
- 241 weather skips: the venue registry lacks coordinates for most venues, so Virtual Crossing
  is only queried for the few resolved venues. `weather_source` is `None` for 347/557 rows and
  `"schedule"` for 210.
- FG moneyline NYG @ LAR: model `p_home=0.509` vs market no-vig `0.728` (edge 0.22). This is a
  large model–market disagreement surfaced honestly; it is a research LEAN, not a bet.

## Not done / next

- Period scores for 1H/1Q spread and total labels (largest remaining coverage gap).
- Venue coordinate registry completion so weather is observed rather than schedule-derived.
- Team-total models (cells remain explicitly unstaked).
- Commit/push not performed (no authorization in this session).
