# Phase 5 Pre-flight & Baseline Training Audit

**Date**: 2026-08-20

## Pre-flight Notes
- **Duplicate Count (100 vs 106)**: When odds snapshots were ingested back-to-back, the duplicate count correctly captured 100 observations. However, 6 observations had distinct timestamps (or minor price updates) issued by the provider in the seconds between the two queries. Idempotency functions as expected: it suppresses duplicates by exact key/provider timestamp matches, while correctly appending new intra-minute line movements.
- **Team Name Matching in ML Consensus**: Verified via tests that `_get_consensus_ml` properly resolves `record.game.home_team_id` to its full team name (e.g. `Seattle Seahawks`) instead of failing the string match against `obs.side`.

## Target Definitions
- `home_win`: True if `home_score > away_score`.
- `home_cover`: True if `home_score + consensus_spread > away_score` (Ties/Pushes excluded or resolved to 0 depending on binary logic).
- `over`: True if `home_score + away_score > consensus_total`.

## Models & Calibration
- Training strictly filters out uncompleted games (`home_score` or `away_score` is null).
- Walk-forward splits strictly respect chronological `(season, week)`. 
- Out-of-fold calibration uses Isotonic Regression to emit true probability estimates (`p_calibrated`).
- `1Q` and `1H` modeling are skipped due to currently sparse quote history, explicitly reported out of scope.

## CLV Baseline
Closing numbers for CLV are sourced directly from the pre-kickoff schedule line properties: `home_moneyline`, `away_moneyline`, `spread_line`, and `total_line`. 
Currently, we do not have 2025 opening-vs-close Odds API history. Therefore `clv_mean` is strictly `null` (not 0.0).
For all cases where only the schedule close exists, `clv: null` is emitted and `clv_unavailable_reason: "no pre-close quotes; schedule close only"` is set.
