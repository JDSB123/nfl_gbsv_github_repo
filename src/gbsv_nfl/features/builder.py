import statistics
from collections.abc import Sequence
from datetime import UTC, datetime

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.canonical.venues import RoofType, resolve_venue
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, WeatherObservation, is_pre_event_available
from gbsv_nfl.features.models import GameFeatureRow, TeamGameStats
from gbsv_nfl.pricing.odds import proportional_no_vig
from gbsv_nfl.pricing.sides import classify_quote_side
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_injuries import (
    InjuryReportRow,
    prior_week_key_player_out_ids,
    prior_week_out_counts,
    prior_week_position_out_count,
)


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


def compute_rolling_epa_carryover(
    team_id: str,
    target_season: int,
    target_week: int,
    stats: Sequence[TeamGameStats],
    window: int,
    epa_type: str,
    *,
    min_games: int = 4,
    half_life_games: float = 8.0,
) -> float | None:
    """Recency-weighted team EPA from prior games spanning season boundaries.

    Unlike :func:`compute_rolling_epa` (same-season, prior weeks only), this walks the
    team's most recent ``window`` completed games regardless of season so early-season
    weeks carry last season's end-of-year form instead of collapsing to ``None``.

    Leakage-safe: a game counts only when its chronological key is strictly earlier than
    the target game's ``(season, week)``. Older games are exponentially down-weighted by
    ``half_life_games`` so a new season's fresh form dominates while a prior-season prior
    still contributes. Returns ``None`` until at least ``min_games`` prior games exist.
    """
    target_key = int(target_season) * 64 + int(target_week)
    prior_games = [
        s
        for s in stats
        if s.team_id == team_id and (int(s.season) * 64 + int(s.week)) < target_key
    ]
    if len(prior_games) < min_games:
        return None
    prior_games.sort(key=lambda s: int(s.season) * 64 + int(s.week), reverse=True)
    recent = prior_games[:window]
    decay = 0.5 ** (1.0 / half_life_games)
    weighted_sum = 0.0
    weight_total = 0.0
    for age, game in enumerate(recent):
        weight = decay**age
        value = game.off_epa if epa_type == "off" else game.def_epa
        weighted_sum += weight * value
        weight_total += weight
    if weight_total == 0.0:
        return None
    return weighted_sum / weight_total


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


def compute_rolling_stat(
    team_id: str,
    target_season: int,
    target_week: int,
    stats: Sequence[TeamGameStats],
    window: int,
    attr: str,
) -> float | None:
    """Rolling mean of an optional ``TeamGameStats`` attribute over prior games.

    Leakage-safe: same season, strictly earlier weeks only. Returns None when
    fewer than ``window`` prior games exist or any windowed value is missing.
    """
    prior_games = [
        s
        for s in stats
        if s.team_id == team_id and s.season == target_season and s.week < target_week
    ]
    prior_games.sort(key=lambda s: s.week, reverse=True)
    recent = prior_games[:window]
    if len(recent) < window:
        return None
    values = [getattr(s, attr) for s in recent]
    if any(value is None for value in values):
        return None
    return sum(float(value) for value in values) / len(values)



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


def consensus_moneyline_probabilities(
    observations: Sequence[OddsObservation],
    home_team_id: str,
    away_team_id: str,
    *,
    segment: Segment = Segment.FULL_GAME,
) -> tuple[float | None, float | None]:
    """Return two-sided no-vig consensus probabilities for one segment's moneyline.

    Callers remain responsible for filtering observations to their point-in-time
    availability window before calling this helper.
    """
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
        if obs.segment is segment and obs.market is Market.MONEYLINE:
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
    *,
    home_team_id: str,
    away_team_id: str,
) -> float | None:
    """Median full-game line.

    Spreads use HOME-side quotes only, so the value is the home handicap (sportsbook
    sign, negative when home is favoured) and home/away lines are never averaged
    together. Totals use over/under quotes, which share a line.
    """
    lines = []
    for obs in observations:
        if obs.segment != Segment.FULL_GAME or obs.market != market or obs.line is None:
            continue
        side = classify_quote_side(obs, home_team_id=home_team_id, away_team_id=away_team_id)
        if market is Market.SPREAD and side != "home":
            continue
        if market is Market.TOTAL and side not in {"over", "under"}:
            continue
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
    *,
    as_of_utc: datetime | None = None,
) -> GameFeatureRow:
    kickoff = record.game.scheduled_start_utc
    as_of = as_of_utc or kickoff
    if as_of.utcoffset() is None:
        raise ValueError("feature as_of_utc must be timezone-aware")
    as_of = min(as_of.astimezone(UTC), kickoff)
    if record.game.week is None:
        raise ValueError("week must be populated to build features")

    # Quotes must have existed in both the provider feed and this local store at the
    # feature as-of, rather than merely carrying an old provider timestamp.
    valid_odds = [
        o
        for o in observations
        if o.game_id == record.game.game_id
        and is_pre_event_available(o, as_of_utc=as_of, kickoff_utc=kickoff)
    ]

    consensus_home_ml, consensus_away_ml = consensus_moneyline_probabilities(
        valid_odds,
        record.game.home_team_id,
        record.game.away_team_id,
    )

    consensus_spread = _get_consensus_line(
        valid_odds,
        Market.SPREAD,
        home_team_id=record.game.home_team_id,
        away_team_id=record.game.away_team_id,
    )
    consensus_total = _get_consensus_line(
        valid_odds,
        Market.TOTAL,
        home_team_id=record.game.home_team_id,
        away_team_id=record.game.away_team_id,
    )

    valid_weather = [
        w
        for w in weather_observations
        if w.venue_id == record.venue_observation.venue_id
        and w.ingested_at_utc <= as_of
    ]
    # Choose the forecast hour closest to kickoff from the latest provider ingestion that
    # was already available at `as_of`. Schedule weather is intentionally not used because
    # nflverse does not provide an availability timestamp for those fields.
    valid_weather.sort(
        key=lambda w: (
            w.ingested_at_utc,
            -abs((w.observed_at_utc - kickoff).total_seconds()),
        ),
        reverse=True,
    )
    if valid_weather:
        temp = valid_weather[0].temp
        wind = valid_weather[0].wind
        weather_source: str | None = "virtual_crossing_forecast"
        weather_asof_utc: str | None = valid_weather[0].ingested_at_utc.isoformat()
        weather_forecast_for_utc: str | None = valid_weather[0].observed_at_utc.isoformat()
        weather_source_ref: str | None = valid_weather[0].source_ref
    else:
        temp = None
        wind = None
        weather_source = None
        weather_asof_utc = None
        weather_forecast_for_utc = None
        weather_source_ref = None

    venue = resolve_venue(record.venue_observation.source_venue_id)
    roof = record.venue_observation.roof
    roof_value = roof.value if roof is not None else None
    outdoor = int(roof in {RoofType.OUTDOORS, RoofType.OPEN}) if roof is not None else None
    roof_retractable = (
        int(venue.roof is RoofType.RETRACTABLE or roof is RoofType.RETRACTABLE)
        if venue.roof is not None or roof is not None
        else None
    )
    roof_closed = int(roof in {RoofType.CLOSED, RoofType.DOME}) if roof is not None else None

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
    home_wr_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.home_team_id,
        season=record.game.season,
        week=record.game.week,
        position="WR",
    )
    away_wr_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.away_team_id,
        season=record.game.season,
        week=record.game.week,
        position="WR",
    )
    home_rb_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.home_team_id,
        season=record.game.season,
        week=record.game.week,
        position="RB",
    )
    away_rb_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.away_team_id,
        season=record.game.season,
        week=record.game.week,
        position="RB",
    )
    home_te_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.home_team_id,
        season=record.game.season,
        week=record.game.week,
        position="TE",
    )
    away_te_out = prior_week_position_out_count(
        tuple(injury_rows),
        team_id=record.game.away_team_id,
        season=record.game.season,
        week=record.game.week,
        position="TE",
    )
    home_key_player_out_ids = prior_week_key_player_out_ids(
        tuple(injury_rows),
        team_id=record.game.home_team_id,
        season=record.game.season,
        week=record.game.week,
    )
    away_key_player_out_ids = prior_week_key_player_out_ids(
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
        roof=roof_value,
        surface=record.surface,
        outdoor=outdoor,
        roof_retractable=roof_retractable,
        roof_closed=roof_closed,
        venue_is_unresolved=int(venue.is_unresolved),
        latitude=venue.latitude,
        longitude=venue.longitude,
        timezone=venue.timezone,
        referee=record.referee,
        home_qb_id=record.home_qb_id,
        away_qb_id=record.away_qb_id,
        home_qb_name=record.home_qb_name,
        away_qb_name=record.away_qb_name,
        home_coach=record.home_coach,
        away_coach=record.away_coach,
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
        home_wr_out_prior=home_wr_out,
        away_wr_out_prior=away_wr_out,
        home_rb_out_prior=home_rb_out,
        away_rb_out_prior=away_rb_out,
        home_te_out_prior=home_te_out,
        away_te_out_prior=away_te_out,
        home_key_player_out_ids_prior=home_key_player_out_ids,
        away_key_player_out_ids_prior=away_key_player_out_ids,
        temp=temp,
        wind=wind,
        weather_source=weather_source,
        weather_asof_utc=weather_asof_utc,
        weather_forecast_for_utc=weather_forecast_for_utc,
        weather_source_ref=weather_source_ref,
        home_off_pass_epa_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "off_passing_epa",
        ),
        away_off_pass_epa_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "off_passing_epa",
        ),
        home_off_rush_epa_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "off_rushing_epa",
        ),
        away_off_rush_epa_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "off_rushing_epa",
        ),
        home_def_pass_epa_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "def_passing_epa",
        ),
        away_def_pass_epa_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "def_passing_epa",
        ),
        home_def_rush_epa_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "def_rushing_epa",
        ),
        away_def_rush_epa_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "def_rushing_epa",
        ),
        home_giveaways_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "giveaways",
        ),
        away_giveaways_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "giveaways",
        ),
        home_takeaways_roll_5=compute_rolling_stat(
            record.game.home_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "takeaways",
        ),
        away_takeaways_roll_5=compute_rolling_stat(
            record.game.away_team_id,
            record.game.season,
            record.game.week,
            team_stats,
            5,
            "takeaways",
        ),
        home_off_epa_cross=compute_rolling_epa_carryover(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 10, "off"
        ),
        away_off_epa_cross=compute_rolling_epa_carryover(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 10, "off"
        ),
        home_def_epa_cross=compute_rolling_epa_carryover(
            record.game.home_team_id, record.game.season, record.game.week, team_stats, 10, "def"
        ),
        away_def_epa_cross=compute_rolling_epa_carryover(
            record.game.away_team_id, record.game.season, record.game.week, team_stats, 10, "def"
        ),
    )