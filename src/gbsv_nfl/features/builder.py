import statistics
from collections.abc import Sequence
from datetime import datetime

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, WeatherObservation
from gbsv_nfl.features.models import GameFeatureRow, TeamGameStats
from gbsv_nfl.pricing.odds import proportional_no_vig
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_injuries import InjuryReportRow, prior_week_out_counts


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


def compute_rolling_cpoe(
    team_id: str,
    target_season: int,
    target_week: int,
    stats: Sequence[TeamGameStats],
    window: int,
) -> float | None:
    prior_games = [
        s
        for s in stats
        if s.team_id == team_id
        and s.season == target_season
        and s.week < target_week
        and s.passing_cpoe is not None
    ]
    prior_games.sort(key=lambda s: s.week, reverse=True)
    recent = prior_games[:window]
    if len(recent) < window:
        return None
    cpoe_values = [s.passing_cpoe for s in recent]
    if any(value is None for value in cpoe_values):
        return None
    return sum(float(value) for value in cpoe_values if value is not None) / len(cpoe_values)


def quote_open_close(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    *,
    segment: Segment,
) -> dict[str, float | str | None]:
    home_team = resolve_team(home_team_id)
    away_team = resolve_team(away_team_id)

    def normalize_alias(value: str) -> str:
        return "".join(character.lower() for character in value if character.isalnum())

    home_aliases = {
        normalize_alias(alias)
        for alias in (
            home_team.team_id,
            home_team.abbreviation,
            home_team.full_name,
            *home_team.aliases,
        )
    }
    away_aliases = {
        normalize_alias(alias)
        for alias in (
            away_team.team_id,
            away_team.abbreviation,
            away_team.full_name,
            *away_team.aliases,
        )
    }

    by_book: dict[str, list[OddsObservation]] = {}
    for observation in observations:
        if observation.segment != segment or observation.market != Market.MONEYLINE:
            continue
        by_book.setdefault(observation.bookmaker, []).append(observation)

    selected_book = ""
    selected_close_ts = None
    selected_open_home = None
    selected_close_home = None

    for bookmaker, rows in by_book.items():
        parsed: list[tuple[datetime, float, float]] = []
        by_ts: dict[datetime, dict[str, float]] = {}
        for row in rows:
            team_token = row.side.split(":", maxsplit=1)[0].strip()
            alias = normalize_alias(team_token)
            slot = by_ts.setdefault(row.provider_timestamp_utc, {})
            if alias in home_aliases:
                slot["home"] = float(row.decimal_price)
            elif alias in away_aliases:
                slot["away"] = float(row.decimal_price)
        for ts, sides in by_ts.items():
            if "home" in sides and "away" in sides:
                parsed.append((ts, sides["home"], sides["away"]))
        if not parsed:
            continue
        parsed.sort(key=lambda item: item[0])
        close_ts, close_home, _close_away = parsed[-1]
        _open_ts, open_home, _open_away = parsed[0]
        if selected_close_ts is None or close_ts > selected_close_ts:
            selected_close_ts = close_ts
            selected_book = bookmaker
            selected_open_home = open_home
            selected_close_home = close_home

    return {
        "quote_open_home_ml": selected_open_home,
        "quote_close_home_ml": selected_close_home,
        "quote_close_book": selected_book or None,
    }


def _get_consensus_ml(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
) -> tuple[float | None, float | None]:
    home_team = resolve_team(home_team_id)
    away_team = resolve_team(away_team_id)

    def normalize_alias(value: str) -> str:
        return "".join(character.lower() for character in value if character.isalnum())

    def side_team_token(value: str) -> str:
        return value.split(":", maxsplit=1)[0].strip()

    home_aliases = {
        normalize_alias(alias)
        for alias in (
            home_team.team_id,
            home_team.abbreviation,
            home_team.full_name,
            *home_team.aliases,
        )
    }
    away_aliases = {
        normalize_alias(alias)
        for alias in (
            away_team.team_id,
            away_team.abbreviation,
            away_team.full_name,
            *away_team.aliases,
        )
    }

    home_prices = {}
    away_prices = {}
    for obs in observations:
        if obs.segment == Segment.FULL_GAME and obs.market == Market.MONEYLINE:
            side_alias = normalize_alias(side_team_token(obs.side))
            if side_alias in home_aliases:
                home_prices[obs.bookmaker] = obs.decimal_price
            elif side_alias in away_aliases:
                away_prices[obs.bookmaker] = obs.decimal_price

    valid_books = set(home_prices.keys()) & set(away_prices.keys())
    if not valid_books:
        return None, None

    home_probs = []
    away_probs = []
    for b in valid_books:
        h_prob, a_prob = proportional_no_vig((home_prices[b], away_prices[b]))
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
    injury_rows: Sequence[InjuryReportRow] = (),
) -> GameFeatureRow:
    kickoff = record.game.scheduled_start_utc
    if record.game.week is None:
        raise ValueError("week must be populated to build features")

    # Strictly prior observations
    valid_odds = [
        o
        for o in observations
        if o.game_id == record.game.game_id and o.provider_timestamp_utc < kickoff
    ]

    consensus_home_ml, consensus_away_ml = _get_consensus_ml(
        valid_odds,
        record.game.home_team_id,
        record.game.away_team_id,
    )

    consensus_spread = _get_consensus_line(valid_odds, Market.SPREAD)
    consensus_total = _get_consensus_line(valid_odds, Market.TOTAL)

    valid_weather = [
        w
        for w in weather_observations
        if w.venue_id == record.venue_observation.venue_id and w.observed_at_utc < kickoff
    ]
    # Get the latest weather observation before kickoff
    valid_weather.sort(key=lambda w: w.observed_at_utc, reverse=True)
    temp = valid_weather[0].temp if valid_weather else None
    wind = valid_weather[0].wind if valid_weather else None
    home_skill_out, home_qb_out = prior_week_out_counts(
        tuple(injury_rows),
        team_id=record.game.home_team_id,
        season=record.game.season,
        week=record.game.week,
    )
    away_skill_out, away_qb_out = prior_week_out_counts(
        tuple(injury_rows),
        team_id=record.game.away_team_id,
        season=record.game.season,
        week=record.game.week,
    )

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
        home_cpoe_roll_5=compute_rolling_cpoe(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
        ),
        away_cpoe_roll_5=compute_rolling_cpoe(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
        ),
        home_skill_out_prior=home_skill_out,
        away_skill_out_prior=away_skill_out,
        home_qb_out_prior=home_qb_out,
        away_qb_out_prior=away_qb_out,
        temp=temp,
        wind=wind,
    )
