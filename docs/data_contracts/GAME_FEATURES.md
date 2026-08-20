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
- `consensus_home_ml` (float, optional): Vig-removed consensus home moneyline probability.
- `consensus_away_ml` (float, optional): Vig-removed consensus away moneyline probability.
- `consensus_spread` (float, optional): Consensus home spread.
- `consensus_total` (float, optional): Consensus total points.

### Team Performance (Rolling EPA)
- `home_off_epa_roll_3` (float, optional): Home offense EPA/play over the prior 3 games.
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

### Weather Features
- `temp` (float, optional): Observed temperature, strictly pre-kickoff.
- `wind` (float, optional): Observed wind speed, strictly pre-kickoff.

## Invariants (Anti-Leakage)
1. **No Future Data**: A feature row for a game in week N MUST NOT use any PBP, stats, odds, or weather data from week N or later.
2. **Rolling Stats Exclusion**: Rolling EPA for week 1 of a season MUST NOT include that week's game.
3. **Odds Timing**: Market features MUST use only quotes observed before kickoff (`provider_timestamp_utc < scheduled_start_utc`).
4. **Missing Data**: Null weather or odds cells MUST remain null and NEVER be filled with 0.
