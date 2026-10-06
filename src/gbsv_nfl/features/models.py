from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameFeatureRow:
    game_id: str
    season: int
    week: int
    home_team_id: str
    away_team_id: str

    rest_home: int
    rest_away: int
    rest_diff: int
    short_week: bool
    div_game: bool
    roof: str | None
    surface: str | None
    outdoor: int | None
    roof_retractable: int | None
    roof_closed: int | None
    venue_is_unresolved: int | None
    latitude: float | None
    longitude: float | None
    timezone: str | None
    referee: str | None
    home_qb_id: str | None
    away_qb_id: str | None
    home_qb_name: str | None
    away_qb_name: str | None
    home_coach: str | None
    away_coach: str | None

    consensus_home_ml: float | None
    consensus_away_ml: float | None
    consensus_spread: float | None
    consensus_total: float | None

    home_off_epa_roll_3: float | None
    home_off_epa_roll_5: float | None
    home_off_epa_roll_8: float | None
    home_def_epa_roll_3: float | None
    home_def_epa_roll_5: float | None
    home_def_epa_roll_8: float | None

    away_off_epa_roll_3: float | None
    away_off_epa_roll_5: float | None
    away_off_epa_roll_8: float | None
    away_def_epa_roll_3: float | None
    away_def_epa_roll_5: float | None
    away_def_epa_roll_8: float | None
    home_cpoe_roll_5: float | None
    away_cpoe_roll_5: float | None

    home_skill_out_prior: int | None
    away_skill_out_prior: int | None
    home_qb_out_prior: int | None
    away_qb_out_prior: int | None
    home_wr_out_prior: int | None
    away_wr_out_prior: int | None
    home_rb_out_prior: int | None
    away_rb_out_prior: int | None
    home_te_out_prior: int | None
    away_te_out_prior: int | None
    home_key_player_out_ids_prior: tuple[str, ...] | None
    away_key_player_out_ids_prior: tuple[str, ...] | None

    temp: float | None
    wind: float | None
    weather_source: str | None
    weather_asof_utc: str | None
    weather_forecast_for_utc: str | None
    weather_source_ref: str | None

    # Split-EPA and ball-security rolling features (leakage-safe, prior games only).
    home_off_pass_epa_roll_5: float | None = None
    away_off_pass_epa_roll_5: float | None = None
    home_off_rush_epa_roll_5: float | None = None
    away_off_rush_epa_roll_5: float | None = None
    home_def_pass_epa_roll_5: float | None = None
    away_def_pass_epa_roll_5: float | None = None
    home_def_rush_epa_roll_5: float | None = None
    away_def_rush_epa_roll_5: float | None = None
    home_giveaways_roll_5: float | None = None
    away_giveaways_roll_5: float | None = None
    home_takeaways_roll_5: float | None = None
    away_takeaways_roll_5: float | None = None

    # Cross-season recency-weighted EPA (leakage-safe, prior games spanning seasons).
    # Gives early-season rows a real prior instead of collapsing to league mean.
    home_off_epa_cross: float | None = None
    away_off_epa_cross: float | None = None
    home_def_epa_cross: float | None = None
    away_def_epa_cross: float | None = None


@dataclass(frozen=True, slots=True)
class TeamGameStats:
    game_id: str
    season: int
    week: int
    team_id: str
    off_epa: float
    def_epa: float
    passing_cpoe: float | None = None
    off_passing_epa: float | None = None
    off_rushing_epa: float | None = None
    def_passing_epa: float | None = None
    def_rushing_epa: float | None = None
    giveaways: float | None = None
    takeaways: float | None = None
