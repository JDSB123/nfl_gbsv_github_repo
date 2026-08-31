import statistics
from collections.abc import Sequence
from datetime import datetime

from gbsv_nfl.canonical.bookmakers import preferred_book_keys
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
        if s.team_id == team_id
        and (s.season < target_season or (s.season == target_season and s.week < target_week))
    ]
    prior_games.sort(key=lambda s: (s.season, s.week), reverse=True)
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
    """Prior-game CPOE only. Missing values are skipped, never imputed."""
    prior_games = [
        s
        for s in stats
        if s.team_id == team_id
        and (s.season < target_season or (s.season == target_season and s.week < target_week))
        and s.passing_cpoe is not None
    ]
    prior_games.sort(key=lambda s: (s.season, s.week), reverse=True)
    recent = prior_games[:window]
    if len(recent) < window:
        return None
    return sum(float(item.passing_cpoe) for item in recent if item.passing_cpoe is not None) / len(
        recent
    )


def _team_from_side(side: str) -> NflTeam | None:
    candidates = [part for part in side.split(":") if part]
    for candidate in (side, *candidates):
        try:
            return resolve_team(candidate)
        except ValueError:
            continue
    return None


def _latest_ml_prices(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    segment: Segment = Segment.FULL_GAME,
) -> tuple[dict[str, float], dict[str, float]]:
    home_latest: dict[str, tuple[datetime, float]] = {}
    away_latest: dict[str, tuple[datetime, float]] = {}
    for obs in observations:
        if obs.segment != segment or obs.market != Market.MONEYLINE:
            continue
        team = _team_from_side(obs.side)
        if team is None:
            continue
        stamp = (obs.provider_timestamp_utc, obs.decimal_price)
        if team.team_id == home_team_id:
            current = home_latest.get(obs.bookmaker)
            if current is None or obs.provider_timestamp_utc >= current[0]:
                home_latest[obs.bookmaker] = stamp
        elif team.team_id == away_team_id:
            current = away_latest.get(obs.bookmaker)
            if current is None or obs.provider_timestamp_utc >= current[0]:
                away_latest[obs.bookmaker] = stamp
    return (
        {book: price for book, (_, price) in home_latest.items()},
        {book: price for book, (_, price) in away_latest.items()},
    )


def _get_consensus_ml(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    segment: Segment = Segment.FULL_GAME,
) -> tuple[float | None, float | None]:
    home_prices, away_prices = _latest_ml_prices(
        observations, home_team_id, away_team_id, segment=segment
    )
    valid_books = set(home_prices.keys()) & set(away_prices.keys())
    if not valid_books:
        return None, None
    selected = preferred_book_keys(valid_books)
    home_probs = []
    away_probs = []
    for book in selected:
        h_prob, a_prob = proportional_no_vig((home_prices[book], away_prices[book]))
        home_probs.append(h_prob)
        away_probs.append(a_prob)
    return statistics.median(home_probs), statistics.median(away_probs)


def _get_consensus_line(
    observations: Sequence[OddsObservation],
    market: Market,
    segment: Segment = Segment.FULL_GAME,
) -> float | None:
    latest: dict[str, tuple[datetime, float]] = {}
    for obs in observations:
        if obs.segment != segment or obs.market != market or obs.line is None:
            continue
        current = latest.get(obs.bookmaker)
        if current is None or obs.provider_timestamp_utc >= current[0]:
            latest[obs.bookmaker] = (obs.provider_timestamp_utc, obs.line)
    if not latest:
        return None
    selected = preferred_book_keys(set(latest))
    return statistics.median([latest[book][1] for book in selected])


def quote_open_close(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    segment: Segment = Segment.FULL_GAME,
) -> dict[str, object]:
    """Earliest vs latest quotes on the preferred book. Two timestamps required for CLV."""
    empty: dict[str, object] = {
        "quote_close_book": None,
        "quote_open_ts": None,
        "quote_close_ts": None,
        "quote_open_home_ml": None,
        "quote_close_home_ml": None,
        "quote_open_spread": None,
        "quote_close_spread": None,
        "quote_open_total": None,
        "quote_close_total": None,
    }
    books = {obs.bookmaker for obs in observations}
    if not books:
        return empty
    book = preferred_book_keys(books)[0]
    book_obs = [obs for obs in observations if obs.bookmaker == book]
    stamps = sorted({obs.provider_timestamp_utc for obs in book_obs})
    empty["quote_close_book"] = book
    empty["quote_open_ts"] = stamps[0].isoformat()
    empty["quote_close_ts"] = stamps[-1].isoformat()

    def at(stamp: object, market: Market) -> list[OddsObservation]:
        return [
            obs
            for obs in book_obs
            if obs.provider_timestamp_utc == stamp
            and obs.segment == segment
            and obs.market == market
        ]

    def ml_home(stamp: object) -> float | None:
        home_price = None
        away_price = None
        for obs in at(stamp, Market.MONEYLINE):
            team = _team_from_side(obs.side)
            if team is None:
                continue
            if team.team_id == home_team_id:
                home_price = obs.decimal_price
            elif team.team_id == away_team_id:
                away_price = obs.decimal_price
        if home_price is None or away_price is None:
            return None
        home_p, _away_p = proportional_no_vig((home_price, away_price))
        return home_p

    def line_at(stamp: object, market: Market) -> float | None:
        lines = [obs.line for obs in at(stamp, market) if obs.line is not None]
        if not lines:
            return None
        return statistics.median(lines)

    empty["quote_open_home_ml"] = ml_home(stamps[0])
    empty["quote_close_home_ml"] = ml_home(stamps[-1])
    empty["quote_open_spread"] = line_at(stamps[0], Market.SPREAD)
    empty["quote_close_spread"] = line_at(stamps[-1], Market.SPREAD)
    empty["quote_open_total"] = line_at(stamps[0], Market.TOTAL)
    empty["quote_close_total"] = line_at(stamps[-1], Market.TOTAL)
    return empty


def build_game_feature_row(
    record: NflverseScheduleRecord,
    observations: Sequence[OddsObservation],
    weather_observations: Sequence[WeatherObservation],
    team_stats: Sequence[TeamGameStats],
    segment: Segment = Segment.FULL_GAME,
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
        segment=segment,
    )

    consensus_spread = _get_consensus_line(valid_odds, Market.SPREAD, segment=segment)
    consensus_total = _get_consensus_line(valid_odds, Market.TOTAL, segment=segment)

    valid_weather = [
        weather
        for weather in weather_observations
        if weather.venue_id == record.venue_observation.venue_id
        and weather.observed_at_utc < kickoff
    ]
    valid_weather.sort(key=lambda item: item.observed_at_utc, reverse=True)
    temp = valid_weather[0].temp if valid_weather else record.temp
    wind = valid_weather[0].wind if valid_weather else record.wind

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
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 5
        ),
        away_cpoe_roll_5=compute_rolling_cpoe(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 5
        ),
        temp=temp,
        wind=wind,
    )
