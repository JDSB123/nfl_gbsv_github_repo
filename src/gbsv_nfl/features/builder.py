import statistics
from collections.abc import Sequence

from gbsv_nfl.canonical.teams import NflTeam, resolve_team
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, WeatherObservation
from gbsv_nfl.features.models import GameFeatureRow, TeamGameStats
from gbsv_nfl.pricing.odds import proportional_no_vig
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def compute_rolling_epa(
    team_id: str,
    target_season: int,
    target_week: int,
    stats: Sequence[TeamGameStats],
    window: int,
    epa_type: str,
) -> float | None:
    """Compute rolling EPA strictly from prior games (same season, prior weeks)."""
    prior_games = [
        s
        for s in stats
        if s.team_id == team_id and s.season == target_season and s.week < target_week
    ]
    prior_games.sort(key=lambda s: s.week, reverse=True)
    recent = prior_games[:window]
    if len(recent) < window:
        return None

    values = [s.off_epa if epa_type == "off" else s.def_epa for s in recent]
    return sum(values) / len(values)


def _team_from_side(side: str) -> NflTeam | None:
    candidates = [part for part in side.split(":") if part]
    for candidate in (side, *candidates):
        try:
            return resolve_team(candidate)
        except ValueError:
            continue
    return None


def _get_consensus_ml(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
) -> tuple[float | None, float | None]:
    home_prices: dict[str, float] = {}
    away_prices: dict[str, float] = {}
    for obs in observations:
        if obs.segment != Segment.FULL_GAME or obs.market != Market.MONEYLINE:
            continue
        team = _team_from_side(obs.side)
        if team is None:
            continue
        if team.team_id == home_team_id:
            home_prices[obs.bookmaker] = obs.decimal_price
        elif team.team_id == away_team_id:
            away_prices[obs.bookmaker] = obs.decimal_price

    valid_books = set(home_prices.keys()) & set(away_prices.keys())
    if not valid_books:
        return None, None

    home_probs = []
    away_probs = []
    for book in valid_books:
        h_prob, a_prob = proportional_no_vig((home_prices[book], away_prices[book]))
        home_probs.append(h_prob)
        away_probs.append(a_prob)

    return statistics.median(home_probs), statistics.median(away_probs)


def _get_consensus_line(
    observations: Sequence[OddsObservation],
    market: Market,
) -> float | None:
    lines = []
    for obs in observations:
        if obs.segment == Segment.FULL_GAME and obs.market == market and obs.line is not None:
            lines.append(obs.line)

    if not lines:
        return None
    return statistics.median(lines)


def build_game_feature_row(
    record: NflverseScheduleRecord,
    observations: Sequence[OddsObservation],
    weather_observations: Sequence[WeatherObservation],
    team_stats: Sequence[TeamGameStats],
) -> GameFeatureRow:
    kickoff = record.game.scheduled_start_utc
    if record.game.week is None:
        raise ValueError("week must be populated to build features")

    valid_odds = [
        observation
        for observation in observations
        if observation.game_id == record.game.game_id
        and observation.provider_timestamp_utc < kickoff
    ]

    consensus_home_ml, consensus_away_ml = _get_consensus_ml(
        valid_odds,
        record.game.home_team_id,
        record.game.away_team_id,
    )

    consensus_spread = _get_consensus_line(valid_odds, Market.SPREAD)
    consensus_total = _get_consensus_line(valid_odds, Market.TOTAL)

    valid_weather = [
        weather
        for weather in weather_observations
        if weather.venue_id == record.venue_observation.venue_id
        and weather.observed_at_utc < kickoff
    ]
    valid_weather.sort(key=lambda item: item.observed_at_utc, reverse=True)
    temp = valid_weather[0].temp if valid_weather else None
    wind = valid_weather[0].wind if valid_weather else None

    return GameFeatureRow(
        game_id=record.game.game_id,
        season=record.game.season,
        week=record.game.week,
        home_team_id=record.game.home_team_id,
        away_team_id=record.game.away_team_id,
        rest_home=record.home_rest,
        rest_away=record.away_rest,
        rest_diff=record.home_rest - record.away_rest,
        short_week=record.home_rest < 6 or record.away_rest < 6,
        div_game=record.div_game,
        roof=str(record.venue_observation.roof) if record.venue_observation.roof else None,
        surface=record.surface,
        consensus_home_ml=consensus_home_ml,
        consensus_away_ml=consensus_away_ml,
        consensus_spread=consensus_spread,
        consensus_total=consensus_total,
        home_off_epa_roll_3=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 3, "off"
        ),
        home_off_epa_roll_5=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 5, "off"
        ),
        home_off_epa_roll_8=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 8, "off"
        ),
        home_def_epa_roll_3=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 3, "def"
        ),
        home_def_epa_roll_5=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 5, "def"
        ),
        home_def_epa_roll_8=compute_rolling_epa(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 8, "def"
        ),
        away_off_epa_roll_3=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 3, "off"
        ),
        away_off_epa_roll_5=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 5, "off"
        ),
        away_off_epa_roll_8=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 8, "off"
        ),
        away_def_epa_roll_3=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 3, "def"
        ),
        away_def_epa_roll_5=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 5, "def"
        ),
        away_def_epa_roll_8=compute_rolling_epa(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 8, "def"
        ),
        temp=temp,
        wind=wind,
    )
