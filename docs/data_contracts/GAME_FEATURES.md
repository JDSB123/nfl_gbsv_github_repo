# Game Features Data Contract

**Domain**: Feature Engineering
**Entity**: Game-Level Features

## Purpose
Provides a point-in-time, leakage-safe feature matrix for modeling NFL 1Q, 1H, and
FG outcomes. Features are constructed exclusively using data that would have been
known by the feature row's explicit as-of timestamp and before kickoff.

## Fields
- `game_id` (string): Canonical game ID.
- `season` (int): NFL season.
- `week` (int): NFL week.
- `home_team_id` (string): Canonical team ID for the home team.
- `away_team_id` (string): Canonical team ID for the away team.
- `feature_as_of_utc` (UTC timestamp): The latest information time allowed for the row.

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
- `market_spread_home_handicap` (float, optional): Unified market anchor in sportsbook
	home-handicap convention. Timestamped captured consensus is preferred. A historical
	nflverse close is used only for a row with final scores and is tagged
	`market_spread_source=schedule_close`; it is never a current quote for a scheduled row.
- `market_total` (float, optional): Unified total anchor with `market_total_source`.
- `market_home_prob_novig` (float, optional): Two-sided no-vig home probability with
	`market_ml_source`. Missing two-sided prices remain null.
- `market_home_prob_novig_1h` / `market_home_prob_novig_1q` (float, optional): Direct,
	two-sided no-vig home probabilities for the matching 1H or 1Q moneyline market.
	They have matching `market_ml_source_1h` / `market_ml_source_1q` fields. They never
	fall back to the FG moneyline anchor; absence remains null.
- Direct line fields (`market_spread_home_handicap`, `market_total`,
	`spread_line_1h`, `total_line_1h`, `spread_line_1q`, `total_line_1q`, and direct
	team-total fields) carry companion provenance fields where an observed quote exists:
	`<line>_bookmakers`, `<line>_observation_ids`, `<line>_provider_timestamp_utc`, and
	`<line>_ingested_at_utc`. The matching source field is `consensus_odds` only when
	these direct observations selected the line. A historical FG schedule fallback is
	explicitly `schedule_close` and has no invented bookmaker, observation ID, or quote
	timestamp.

### Team Performance (Rolling EPA)
EPA comes from nflverse team-week `passing_epa + rushing_epa`. `def_epa` is opponent offensive EPA allowed in that game (not a guessed defensive model). Rolling windows use strictly earlier weeks in the same season. Null if the window is short. Never imputed as 0.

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
- Travel: `away_travel_miles`, `home_travel_miles`, and `away_tz_shift_hours`. Timezone shifts
	use IANA timezone rules at kickoff (including DST and international venues), never fixed
	offsets.
- Injuries: strictly prior-week Out counts by QB/WR/RB/TE plus
	`home_key_player_out_ids_prior` / `away_key_player_out_ids_prior`, containing canonical UUIDs
	only when nflverse supplies an explicit GSIS player ID. Same-week reports are excluded because
	the feed has no publication timestamp.
- QB/coach/referee-derived continuity and tendency values may be present in the feature artifact
	for diagnostic provenance, but are not pre-event model inputs. The current nflverse schedule
	snapshot does not establish when those current-game identities became public.

### Venue, roof, and weather
- `roof` is the per-game roof state from nflverse.
- `roof_retractable` is structural and uses the canonical venue registry even when the per-game
	state is `open` or `closed`.
- `venue_is_unresolved`, coordinates, and IANA timezone make venue gaps explicit. The active
	2025–2026 venue contract currently requires zero unresolved venues.
- `temp` / `wind` come only from a normalized Virtual Crossing forecast ingested at or before the
	feature row's as-of timestamp.
- `weather_asof_utc`, `weather_forecast_for_utc`, and `weather_source_ref` preserve availability
	and raw provenance. Untimestamped nflverse schedule weather is not substituted.

### Schedule strength (not EPA)
These columns are attached on the modeling dataset from completed nflverse scores. They are **not** EPA/play and are never written into the EPA fields.

- `home_margin_roll_5` (float, optional): Home team's mean scoring margin over the prior 5 completed games, strictly earlier `(season, week)` only. `None` if fewer than 5 prior games. Never imputed as 0.
- `away_margin_roll_5` (float, optional): Away team's mean scoring margin over the prior 5 completed games, same rule.

### Play-by-play efficiency (candidate feature family)
The following PBP-derived rates are calculated only from **completed games in the same season
with a strictly earlier week**. They are present for research and bake-off evaluation; they are
not inputs to the currently active curated production routes.

- `home_red_zone_td_rate_roll_5` / `away_red_zone_td_rate_roll_5` (float, optional): Pooled
	red-zone touchdowns divided by pooled red-zone opportunities over the team's most recent five
	eligible completed games.
- `home_red_zone_td_rate_allowed_roll_5` / `away_red_zone_td_rate_allowed_roll_5` (float,
	optional): The opponent offense's corresponding pooled rate, representing the team's allowed
	red-zone touchdown rate.
- `home_third_down_conv_rate_roll_5` / `away_third_down_conv_rate_roll_5` and
	`home_fourth_down_conv_rate_roll_5` / `away_fourth_down_conv_rate_roll_5` (float, optional):
	Pooled offensive conversions divided by pooled attempts.
- `home_third_down_conv_rate_allowed_roll_5` /
	`away_third_down_conv_rate_allowed_roll_5` and
	`home_fourth_down_conv_rate_allowed_roll_5` /
	`away_fourth_down_conv_rate_allowed_roll_5` (float, optional): Corresponding opponent
	offensive rates allowed by the team.

#### PBP primitive definitions
- A **red-zone opportunity** is counted once for a unique offensive drive when a scrimmage down
	is 1–4 and `yardline_100` is in the inclusive range 0–20.
- A **red-zone touchdown** is credited to the possession team only when that drive is already a
	qualifying red-zone drive.
- Third- and fourth-down attempts and conversions use the provider's explicit
	converted/failed flags. Penalty and administrative plays are not guessed into attempts.
- A rate is pooled as $\sum \mathrm{successes} / \sum \mathrm{opportunities}$, not as an
	unweighted mean of game-level rates.
- Any unavailable primitive, insufficient history, or zero pooled denominator remains `null`.
	It is never made into a zero efficiency rate.

The public diagnostic summary labels these fields
`pbp_efficiency_prior_five_completed_games` so a dashboard cannot mistake them for target-game
observations.

## Period labels (1Q / 1H)
- The wide production frame uses `home_score` / `away_score` for final scores.
	`home_score_1h` / `away_score_1h` and `home_score_1q` / `away_score_1q` hold
	period labels separately.
- 1H/1Q cover and total grades use period quotes (`consensus_spread` / `consensus_total` for that segment). Schedule FG lines are not used.
- 1H/1Q moneyline market baselines and post-model blends use only the matching direct
	segment no-vig anchor. FG moneyline prices are never substituted.
- Tied 1H/1Q moneylines, pushes, and landing-on-the-total stay unlabeled (`None`), never forced to 0/1.
- Current-game PBP never enters pre-kickoff features. Period box scores are labels.
- A period score requires an explicit PBP `quarter_end` marker. Last-play and full-game-score
	fallbacks are prohibited.

## Invariants (Anti-Leakage)
1. **No Future Data**: A feature row for a game in week N MUST NOT use any PBP, stats, odds, or weather data from week N or later.
2. **Rolling Stats Exclusion**: Rolling EPA for week 1 of a season MUST NOT include that week's game.
3. **Odds Timing**: Market features MUST use only non-live quotes for which both
	`provider_timestamp_utc` and `ingested_at_utc` are at or before
	`feature_as_of_utc`, and both are strictly before `scheduled_start_utc`.
4. **Missing Data**: Null weather, odds, EPA, or rolling-margin cells MUST remain null and NEVER be filled with 0.
5. **EPA vs margin**: Score-margin rolls are a separate feature family. They must not be labeled as EPA.
6. **Period vs full game**: Full-game scores MUST NOT fill missing 1Q/1H labels. 1H quotes MUST NOT mix with FG quotes in consensus.
7. **Line provenance**: A direct line used for historical pricing MUST retain the exact
	selected observation IDs, bookmakers, provider timestamp, and local ingestion timestamp.
	A schedule close MUST remain visibly distinct from a direct quote.
8. **PBP timing**: Target-game PBP is a label only. PBP efficiency inputs for week $N$ select
   same-season completed games with `week < N`; same-week completed games are excluded.
