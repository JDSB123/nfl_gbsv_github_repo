# NFL production-readiness run — 2026-10-08

## Verdict

The system is **production-ready as an honest, calibrated research/ratings
service** (`DEGRADED_RESEARCH_ONLY`). It is **not** production-ready for staking,
and the formal readiness gate correctly returns `ready: false`. No gate was
weakened, no edge was fabricated, and no cloud publish/deploy was performed this
run. Staking remains hard `PASS`.

This was a fresh, reproducible local run (retrain + bake-off + all gates) to
confirm the current honest state against the latest 2026 data.

## What "ready" means here

| Meaning | State |
| --- | --- |
| Reliable, calibrated 15-cell output + ratings, fail-closed serving, all gates green, best variant per cell | **Achieved** |
| Models beat the no-vig market / pass CLV so staking is unlocked | **Not achieved — not honestly achievable with public data today** |

## Evidence (this run)

- Quality gates: ruff clean, mypy clean (124 source files), secret scan
  `findings=0`, pytest **376 passed, 84.89% coverage** (80% required).
- Fresh retrain `pipeline weekly-dry-run --season 2026`:
  **20,653 prediction rows, ingestion_errors=0, source_gaps=0**,
  `model_input_policy_version=pre_event_inputs_v1`.
- Bake-off across all 15 cells (curated/core-context/pbp-augmented/full/lasso/gbm
  × independent/joint): **0 recommended changes**. `independent:curated_ridge`
  remains optimal for every cell.
- CLV report: 1,064 games scored, **beat-close 15.3%**, mean signed CLV
  **+0.0009** → picked sides do not beat the close.
- Formal readiness: **`ready: false`**; blocker = 10 required targets still stub
  (home_win, over, home_win_1h, over_1h, home_win_1q, home_cover_1q, over_1q,
  away_team_total_1q, home_team_total_1q, away_team_total_1h).

## Calibration vs edge

Calibrated regression candidates pass the training-mean/paired-MSE gate with empty
blockers and ~0.69 one-sigma coverage (e.g. `home_cover` skill +0.071,
`home_team_total` +0.044, `away_team_total` +0.028). Per the VAL-1 remediation
they are held as `DATA_QUALITY_BLOCK` rather than emitted as actionable leans,
because training-mean skill is not market evidence. This is correct, not a defect.

## Why "use ALL stats" does not make it ready

Feature maximization was tested (2026-10-02) and reverted: wiring the full
split-EPA / turnover / segment feature set into the models made **every** cell
worse (overfit on ~1,155 scored rows). The small curated feature lists are
bake-off-selected on purpose. More features is not the unlock.

## The only honest route toward a future staking decision

1. Pre-registered, market-relative validation for regression cells (ADR-worthy).
2. Forward opening-vs-closing CLV accumulation (data now captured for 2026+;
   zero cells pass today). See `docs/decisions/ADR_CLV_BENCHMARK_METHODOLOGY.md`.
3. Source-level publication timestamps before restoring schedule-derived
   QB/coach/referee identity features.

None of these can be rushed without fabricating an edge or gate-gaming, both
prohibited by `AGENTS.md`.

## Publish (staged, NOT executed)

Artifacts for 2026-10-08 are local only. Publishing to the hydration blob and
deploying live is a shared-infrastructure mutation that requires explicit
authorization. When authorized, the one-command step is:

```
uv run gbsv-nfl pipeline publish
```

This uploads only the allowlisted blobs (latest predictions, silver odds store,
and the latest pipeline `features/model_quality/predictions/pipeline_run` JSON).

## Reproducibility

```
uv run ruff check . && uv run mypy && uv run python scripts/secret_scan.py
uv run python -m pytest
uv run gbsv-nfl pipeline weekly-dry-run --season 2026 --continue-on-ingestion-error
uv run gbsv-nfl models bakeoff --max-workers 8
uv run gbsv-nfl reports clv
uv run gbsv-nfl reports readiness
```
