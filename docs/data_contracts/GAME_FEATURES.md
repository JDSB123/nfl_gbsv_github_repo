# Game Features Data Contract

**Domain**: Feature Engineering
**Entity**: Game-Level Features

## Purpose
Provides a point-in-time, leakage-safe feature matrix for modeling full-game NFL outcomes (moneyline, spread, total). Features are constructed exclusively using data that would have been known prior to kickoff.

## Fields
- `game_id` (string): Canonical game ID.
- `season` (int): NFL season.
- `week` (int): NFL week.
- `home_team_id` (string): Canonical team ID for the home team.
- `away_team_id` (string): Canonical team ID for the away team.

### Schedule Features
- `rest_home` (int): Days of rest for the home team.
- `rest_away` (int): Days of rest for the away team.
- `rest_diff` (int): `rest_home - rest_away`.
- `short_week` (bool): True if either team has < 6 days of rest.
- `div_game` (bool): True if the game is a divisional matchup.
- `roof` (string, optional): Canonical roof type.
- `surface` (string, optional): Canonical surface type.

### Market Consensus Features
- `consensus_home_ml` (float, optional): Vig-removed home moneyline probability. Uses sharp books when present (Pinnacle), else reduced-juice (lowvig), else known square books. Unknown provider keys are excluded when any known book exists.
- `consensus_away_ml` (float, optional): Matching away probability from the same selected book set.
- `consensus_spread` (float, optional): Consensus home spread from the same book preference.
- `consensus_total` (float, optional): Consensus total from the same book preference.

### Team Performance (Rolling EPA)
EPA comes from nflverse team-week `passing_epa + rushing_epa`. `def_epa` is opponent offensive EPA allowed in that game (not a guessed defensive model). Rolling windows use strictly earlier `(season, week)` and may include the prior season. Null if the window is short. Never imputed as 0.

- `home_off_epa_roll_3` (float, optional): Home offense EPA over the prior 3 games.
- `home_off_epa_roll_5` (float, optional): Home offense EPA/play over the prior 5 games.
- `home_off_epa_roll_8` (float, optional): Home offense EPA/play over the prior 8 games.
- `home_def_epa_roll_3` (float, optional): Home defense EPA/play over the prior 3 games.
- `home_def_epa_roll_5` (float, optional): Home defense EPA/play over the prior 5 games.
- `home_def_epa_roll_8` (float, optional): Home defense EPA/play over the prior 8 games.
- `away_off_epa_roll_3` (float, optional): Away offense EPA/play over the prior 3 games.
- `away_off_epa_roll_5` (float, optional): Away offense EPA/play over the prior 5 games.
- `away_off_epa_roll_8` (float, optional): Away offense EPA/play over the prior 8 games.
- `away_def_epa_roll_3` (float, optional): Away defense EPA/play over the prior 3 games.
- `away_def_epa_roll_5` (float, optional): Away defense EPA/play over the prior 5 games.
- `away_def_epa_roll_8` (float, optional): Away defense EPA/play over the prior 8 games.
- `home_cpoe_roll_5` / `away_cpoe_roll_5` (float, optional): Prior-5-game passing CPOE. Missing CPOE games skipped, never filled with 0.
- `epa_net_diff_5` (float, optional): `(home_off_5 - home_def_5) - (away_off_5 - away_def_5)`. Null if either side is null.
- `cpoe_diff_5` (float, optional): home minus away CPOE roll 5.
- `margin_diff_5` (float, optional): home minus away prior-5 scoring margin.
- `outdoor` (0/1, optional): 1 if nflverse/game roof is outdoors/open, 0 if dome/closed/retractable.
- `is_neutral_site` (0/1): from nflverse location.
- Sparse (computed, not in the default fitted context): `away_travel_miles`, `home_travel_miles`, `away_tz_shift_hours`, prior-week skill/QB Out counts, nflverse `temp`/`wind`. Nulls are kept.

### Weather Features
- `temp` (float, optional): Observed temperature, strictly pre-kickoff.
- `wind` (float, optional): Observed wind speed, strictly pre-kickoff.

### Schedule strength (not EPA)
These columns are attached on the modeling dataset from completed nflverse scores. They are **not** EPA/play and are never written into the EPA fields.

- `home_margin_roll_5` (float, optional): Home team's mean scoring margin over the prior 5 completed games, strictly earlier `(season, week)` only. `None` if fewer than 5 prior games. Never imputed as 0.
- `away_margin_roll_5` (float, optional): Away team's mean scoring margin over the prior 5 completed games, same rule.

## Period labels (1Q / 1H)
- `home_score` / `away_score` on a 1H dataset are end-of-Q2 nflverse PBP scores, not schedule final scores.
- `fg_home_score` / `fg_away_score` preserve the schedule finals for audit only.
- 1H/1Q cover and total grades use period quotes (`consensus_spread` / `consensus_total` for that segment). Schedule FG lines are not used.
- Tied 1H/1Q moneylines, pushes, and landing-on-the-total stay unlabeled (`None`), never forced to 0/1.
- Current-game PBP never enters pre-kickoff features. Period box scores are labels.

## Invariants (Anti-Leakage)
1. **No Future Data**: A feature row for a game in week N MUST NOT use any PBP, stats, odds, or weather data from week N or later.
2. **Rolling Stats Exclusion**: Rolling EPA for week 1 of a season MUST NOT include that week's game.
3. **Odds Timing**: Market features MUST use only quotes observed before kickoff (`provider_timestamp_utc < scheduled_start_utc`).
4. **Missing Data**: Null weather, odds, EPA, or rolling-margin cells MUST remain null and NEVER be filled with 0.
5. **EPA vs margin**: Score-margin rolls are a separate feature family. They must not be labeled as EPA.
6. **Period vs full game**: Full-game scores MUST NOT fill missing 1Q/1H labels. 1H quotes MUST NOT mix with FG quotes in consensus.
