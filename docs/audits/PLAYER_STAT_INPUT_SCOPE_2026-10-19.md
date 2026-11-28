# Player statistics as game-model inputs

Date: 2026-10-19

## Scope decision

The requested scope is **actual player statistics as inputs to NFL game and segment
forecasts**. Forecast targets remain the existing 15 cells: 1Q, 1H and FG, each with
spread, total, moneyline, away team total and home team total. Separate player-prop
projections or recommendations do not satisfy this requirement.

Actual statistics describe completed play: targets, carries, yards, snaps, EPA,
and tackles. Sportsbook player-prop lines and prices describe market expectations.
Using the latter as model inputs would make that model market-informed; they must
not be labeled actual statistics or included under a statistics-only claim.

This audit records the current implementation and remaining work. It adds no
production features, coefficients, fitted head, refit, or promotion claim.

## What currently changes the live score means

The board assembles PBP, QB context, snaps and injury inputs in
`src/gbsv_nfl/pipeline/board.py::_stats_ensemble_predictions` and passes them to
`src/gbsv_nfl/models/stats_ensemble.py::predict`. The enriched path is
`stats_ensemble_v5_joint`; missing prerequisites can select less enriched
statistics-only paths. The following describes the joint path when its sources
are available.

| Input | Transformation and actual effect | Source |
| --- | --- | --- |
| QB EPA and dropbacks | Starting-QB trailing EPA/dropback, shrinkage, separately decayed QB value, starter-change and backup effects alter margin/total and QB-adjusted Elo. Passer GSIS IDs are preserved. | `providers/nflverse_pbp_efficiency.py::QbGameEfficiency`; `models/stats_joint.py::qb_epa_by_name`, `qb_change_flags`; `models/stats_qb_adjust.py` |
| QBR and time to throw | Prior QBR is weighted by QB plays; NGS time to throw is weighted by attempts. Their home-away differences enter the margin head. | `providers/nflverse_qb_context.py::parse_qbr_csv`, `parse_ngs_csv`; `models/stats_joint.py::qbr_trailing`, `ngs_ttt` |
| Offensive and defensive unit performance | Opponent-adjusted, recency-weighted team EPA, success rate, pass/rush EPA, explosive rate, sack rate and special-teams EPA feed selected matchup terms. These include the collective results of receivers, rushers, blockers and defenders. | `providers/nflverse_pbp_efficiency.py::aggregate_pbp_all`; `models/stats_joint.py::unit_matchups`; `models/stats_ensemble.py::_efficiency_matchups` |
| Non-QB injuries and snap usage | Injury impact sums injury-status weight × position weight × trailing snap share. WR/RB/TE/FB, OL, DL/LB/DB are represented. QB has zero position weight here because its separate path handles QB changes. The team difference enters the margin heads. | `providers/nflverse_snap_counts.py::POSITION_WEIGHTS`, `STATUS_WEIGHTS`, `team_availability`; `models/stats_ensemble.py::STACK_MARGIN_AVAIL` |
| Lineup continuity | The share of trailing snap-share mass retained in the latest completed game contributes to margin and total features. | `providers/nflverse_snap_counts.py::team_availability`; `models/stats_joint_coefs.py::ENET_COEFS`, `TOTAL_V3` |
| Offensive starter changes | Depth charts retain starter GSIS IDs. The number of new offensive starters versus an earlier eligible depth snapshot contributes to the margin head. | `providers/nflverse_qb_context.py::parse_depth_all`; `models/stats_joint.py::depth_changes` |

All paths in the table are under `src/gbsv_nfl/`. The final feature dictionary,
joint heads and QB adjustment are connected in
`models/stats_ensemble.py::predict` (the `feats` construction and subsequent calls
to `joint_margin`, `v3_total` and `stats_qb_adjust.adjust`).

Current 1Q/1H board means derive from coherent FG team points using fixed segment
shares. They inherit those FG input effects; they do not have independently fitted
player-statistics heads. See
`src/gbsv_nfl/pipeline/board_preview_segments.py::coherent_points` and
`SEGMENT_PARAMS`.

## Available information that does not currently change those means

- **Individual receiving/rushing/defensive production:** receiver targets,
  receptions and yards; rusher carries and yards; and defender tackles are not
  direct inputs to the live joint heads. Team efficiency and availability are
  partial representations, not evidence that these individual metrics are used.
- **Individual OL performance:** current inputs contain snap usage, availability
  and starter continuity, plus team sack/rushing results. They do not supply
  individual blocking grades or pressure responsibility.
- **Parsed unit metrics with no selected weight:** the PBP aggregate includes
  turnover, third-down and red-zone TD rates, but `stats_joint.UNIT_FEATURES`
  excludes them. Other constructed unit terms have no serialized nonzero weight.
- **Candidate-only columns:** the separate dataset/training path retains CPOE,
  individual-position WR/RB/TE Out counts, split pass/rush EPA, turnovers, prior
  1Q/1H scoring and red-zone/third-/fourth-down rates. Most are outside the current
  `curated_ridge` subset; some are inputs to explicitly different challengers.
  Those candidate models contain market anchors and do not validate the live
  statistics-only score model. See `features/builder.py`,
  `features/schedule_strength.py`, and `models/baseline.py` constants
  `RICH_OPTIONAL_FEATURE_COLS`, `REGRESSION_FEATURE_COLS` and the moneyline feature
  selection in `walk_forward_train_predict`.

### No disconnected fitted feature

A read-only AST comparison of the constructed `feats` keys plus
`unit_matchups` outputs against `stats_joint_coefs.ENET_COEFS` and `TOTAL_V3`
found **all 27 nonzero ElasticNet terms and all 12 non-intercept total terms
connected; zero required keys were missing**.

The frozen heads read only their named terms. Collecting additional player data,
publishing a player-prop forecast, or adding an unused dictionary field does not
make that data affect game scores. Substituting targets/carries/tackles for an
existing feature would change its definition and would require new fitting and
validation. No hidden player-statistics coefficients were found or claimed.

## Reusable actual-data adapters and their limits

| Existing adapter | Actual data available | Reuse requirement |
| --- | --- | --- |
| `props/rec_yds_over.py::_load_week_stats` and `load_player_history` | The cache contains the full nflverse `stats_player_week_<season>.csv`. The current reducer keeps raw player ID, season/week/game ID, targets, receiving yards, team and name. | Extract a shared actual-stat provider independent of prop projection. Validate the raw schema before adding fields. The reducer currently maps absent target/yard values to zero; a general feature schema must preserve missingness. |
| `props/solo_tackles_under.py::parse_box_score`, `refresh_season_box_scores` | Completed ESPN defensive boxes retain solo/total tackles, team/name and raw ESPN athlete ID when supplied. A bundled historical actual-stat seed also exists. | Keep completed-game identity, timing and provenance. These are actual boxes, not evidence that tackle features are fitted into the game model. |
| `props/tackles_assists_under.py::load_snap_weeks`, `week_totals`, `player_identities` | Played-game participation, actual total tackles, and a name/team-based bridge between raw ESPN and nflverse IDs. | Participation is not snap rate. A shared provider needs an explicit identity and ambiguity contract; the existing bridge is not a general canonical registry. |
| `providers/nflverse_snap_counts.py::parse_snap_counts_csv` | The downloaded snap-count CSV; live reduced rows keep normalized name, position and the larger offensive/defensive snap percentage. | Preserve explicit provider IDs, separate counts/shares and missingness for any new player-level joins. Do not infer that the reduced row contains discarded fields. |

Paths in this table are under `src/gbsv_nfl/`. Raw ESPN and nflverse IDs are
provider IDs, not interchangeable canonical IDs. Reusing these actual-data
adapters does not require executing player-prop forecasting or publishing.

## Requirements for subsequent input development

Player-level joins must use explicit provider identities and a verified mapping;
same-name collisions, transfers and unresolved identities must remain observable.
Keep the game/team and provider ID, metric denominator, source reference,
retrieval timestamp and any available source publication timestamp. Missing
statistics must not become an invented zero.

Rolling features must use completed games strictly before the prediction cutoff.
Roster/depth/injury snapshots and identity observations must also be eligible at
that cutoff; future records must not rewrite a historical player's team or role.
Without a publication timestamp, a final injury report cannot be assumed to have
been available before kickoff. Historical replay must reproduce these eligibility
rules and distinguish a missing source from a known zero or an unchanged lineup.

**Individual receiving, rushing and tackle-feature fitting and replay remain
model-development work.** The required work is to normalize eligible actuals,
derive documented usage/efficiency/availability features for the existing game
targets, fit their contribution using real historical data, and measure accuracy
and calibration on chronological held-out data. Merely retaining the feeds is
not completion of that work.

The existing identity-corrected coefficients still require revalidation. This
scope correction does not remove `stats_identity_revalidation_stub`, enable
recommendations, or relabel historical performance as current validation. See
`src/gbsv_nfl/models/stats_joint_coefs.py`,
`src/gbsv_nfl/models/stats_ensemble.py` (`coefficient_validation`) and
`src/gbsv_nfl/evaluation/stats_card_source.py::STATS_UNVALIDATED_QUALITY`.
