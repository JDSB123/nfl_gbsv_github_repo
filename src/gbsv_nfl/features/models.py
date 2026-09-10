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

    temp: float | None
    wind: float | None


@dataclass(frozen=True, slots=True)
class TeamGameStats:
    game_id: str
    season: int
    week: int
    team_id: str
    off_epa: float
    def_epa: float
    passing_cpoe: float | None = None
