# ADR: Player-Level Stats for Score Prediction - Scope and Timeline

**Date**: 2026-10-26  
**Status**: Accepted  
**Context**: PR 1065 restoration and player-stat feature investigation

## Background

PR 1065 (merged 2026-10-26 21:18 UTC, commit e6691b7d) restored `player_props` to the production board and public API. The prop layers (rec_yds_over, solo_tackles_under, tackles_assists_under) compute player-level statistics:

- EWMA(alpha=0.1) receiving yards per player from nflverse weekly stats
- EWMA solo tackles and tackles+assists from ESPN box scores  
- Position-level aggregations and availability weights

Owner clarification (2026-10-26 22:36 UTC): these are NOT wanted as prop picks on the board. The goal is to integrate the useful **player-level statistics** (not prop predictions) into the NFL score prediction model as new features.

## Decision

### Immediate (2026-10-26 deployment)

**Remove the prop-picks product surface** (revert PR 1065 player_props output):
- Set `odds_capture_enable_player_props = False` (no paid prop odds needed for stats-only features)
- Remove `player_props` section from `board.py` output payload
- Remove `player_props` from `public_board_view` in the public API

**Retain** the underlying player-stat computation modules under `src/gbsv_nfl/props/`:
- `rec_yds_over.py` - player receiving EWMA and nflverse weekly stats loader
- `solo_tackles_under.py` - ESPN box-score tackle stats and player EWMA
- `tackles_assists_under.py` - combined tackle stats with KNN state
- Data files: `espn_solo_tackles_2021_2025.csv.gz`, ratio quantiles, KNN pools

These modules remain available as reference implementations for future feature engineering.

### Deferred (follow-up work, explicit backtest required)

**Investigate and integrate** player-level stats as score-prediction features:

Candidate features (hypothesis: signal for team scoring beyond current team-level EPA/efficiency):
1. **Availability-weighted receiving production**: team aggregate of player-level EWMA receiving yards, weighted by snap share and injury status (captures receiving-corps depth/quality better than aggregate team stats when key receivers are injured between games)
2. **QB-to-receiver concentration**: Herfindahl index of target distribution (concentrated vs spread passing game)
3. **Defensive tackle volume**: team-level EWMA tackles as run-defense proxy
4. **Injury-adjusted skill-position depth**: beyond current aggregate injury_impact, model individual skill-player (WR/TE/RB/QB) availability

**Requirements before production integration**:
- Point-in-time correct: only data available pre-kickoff, including injury/active status as known before the game
- Walk-forward backtest: tune on seasons ≤2022 (walk-forward from 2015 where data allows), test 2023-2025, holdout 2026
- Quality gates: must improve score MAE, winner %, Brier, and calibration on 2023-25 test seasons without regressing vs baseline
- Segment-specific evaluation: report results for FG, 1H, 1Q where relevant
- Feature-health checks: missing player data must degrade gracefully (model must not break when nflverse/ESPN sources are stale or unavailable)
- **Ship only if features improve test-season metrics**

### Rationale

**Why remove prop picks immediately**:
- Prop picks are a separate product surface requiring different odds capture, pricing methodology, grading infrastructure, and risk policy
- Current prop modules were built for research/manual prop selection, not as production team-score features
- Owner explicitly does not want prop picks on the board; the value is in the **player stats** for score modeling

**Why defer feature integration**:
- Current production model (`stats_ensemble_v5_joint`) uses fitted coefficients from walk-forward 2016-2022 tuning with 2023-25 holdout validation
- Adding new features requires re-fitting coefficients through the same rigorous walk-forward process (not a quick change)
- Rushing untested feature weights into production risks regression in score accuracy, winner classification, and calibration
- Player-stat feature engineering and validation is a multi-day research task (data exploration, leakage testing, walk-forward CV, segment-specific evaluation, production wiring)

**Why retain player-stat modules**:
- Props code contains working player-level EWMA implementations, nflverse/ESPN loaders, and position-level aggregations
- Provides reference implementation and data sources for future feature work
- No cost to retain (not invoked when `odds_capture_enable_player_props=False`)

## Current Model Feature Set (for reference)

`stats_ensemble_v5_joint` baseline components (no player-level detail):
- Elo ratings (team-level)
- Ridge Massey (least-squares margin estimator)
- Poisson attack/defense (team-level scoring rates)

Efficiency layers (team-level EPA/success from nflverse PBP):
- `stats_ensemble_v3`: team offensive/defensive EPA per play, success rate (opponent-adjusted)
- `stats_ensemble_v4`: added aggregate injury_impact and snap_continuity (position-weighted, not player-specific)
- `stats_joint`: joint score distribution with QB indicators, unit-level matchups, weather, division games

Existing player-level inputs:
- Starting QB identity (binary flags: `qb_h`, `qb_a`)
- QB EPA/dropback (aggregated to QB level, not receiver-specific)
- Aggregate injury impact (position x status weights x trailing snap share; NOT player-specific receiving/tackle stats)

**Gap**: No receiver-level production, no defensive-player tackle stats, no target concentration — these are the candidate additions.

## Implementation Notes

### Player-stat data sources available

| Stat | Source | Availability | Granularity | Lookback |
|------|--------|--------------|-------------|----------|
| Receiving yards, targets, receptions | nflverse `stats_player_week_{season}.csv` | 2015+ | player-game-week | Full history |
| Solo tackles (official) | ESPN box score API | 2021+ | player-game | 5 seasons |
| Tackles + assists | ESPN box score API | 2021+ | player-game | 5 seasons |
| Snap counts | nflverse `snap_counts_{season}.csv` | 2012+ | player-game-week, offense/defense % | Full history |
| Injury reports | nflverse `injuries_{season}.csv` | 2009+ | player-week, Out/Doubtful/Questionable | Full history |

### Point-in-time requirements

- Use only games with `(season, week) < (target_season, target_week)` and `game_id != target_game_id` (no same-game stats)
- Injury status: same-week reports ARE valid if the report timestamp < kickoff (nflverse injuries are prior-week snapshots without timestamps, so conservatively use only prior-week reports unless ESPN injury API with timestamps is added)
- Weather: forecasts issued before kickoff only
- Snap counts: use trailing N-week window (e.g. 6 weeks as in current availability features)
- Never use post-game box scores, closing lines, or future depth charts

### Leakage testing

Every new feature must have an automated leakage test proving that the feature value for game G at time T can be recomputed from data with timestamps < T.

Existing leakage test patterns:
- `tests/leakage/` directory (if created)
- Model feature pipeline includes `availability_input` provenance for audit

## Alternatives Considered

### Alternative 1: Rush player stats into production with zero/tiny weight

**Rejected**. Even zero-weight features:
- Add complexity and technical debt
- Risk missing leakage bugs (untested code paths)
- Create confusion in model artifacts ("why is this feature always zero?")

### Alternative 2: Use player stats only in pick commentary/diagnostics, not model inputs

**Rejected**. Owner specifically wants them "integrated into the NFL score prediction model as features."

### Alternative 3: Simple heuristic weights instead of fitted coefficients

**Rejected**. Production model uses walk-forward fitted coefficients for all components. Heuristic weights would be inconsistent with existing methodology and risk overfitting to recent observations.

## Success Criteria (for future feature integration)

A player-stat feature is production-ready when:

1. ✅ Point-in-time correct (leakage tests pass)
2. ✅ Walk-forward backtest complete (tune ≤2022, test 2023-25, holdout 2026)
3. ✅ Improves 2023-25 test metrics:
   - Score MAE (primary)
   - Winner classification accuracy
   - Brier score
   - Calibration plots
4. ✅ 2026 holdout does not regress vs baseline
5. ✅ Segment-specific evaluation (FG required; 1H/1Q if feature is segment-relevant)
6. ✅ Feature-health checks implemented (graceful degradation when source unavailable)
7. ✅ Model coefficients updated with new feature weight
8. ✅ Board/pick-card display unchanged (predicted scores must remain consistent for users)
9. ✅ Code review and approval

## References

- PR 1065: https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/1065
- PR 914 (original prop removal): https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO/pullrequest/914
- Owner clarification: agent chat 2026-10-26 22:36 UTC
- Current model tuning: `docs/audits/stats_ensemble_v2_tuning.md`
- Availability features (v4): commit history, `STACK_MARGIN_AVAIL` in `stats_ensemble.py`
