"""Cells never present an expired pre-event quote as current; naive as-of is rejected."""

from datetime import UTC, datetime

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import (
    AvailabilityStatus,
    CanonicalGame,
    DecisionStatus,
    GameStatus,
    MarketState,
    OddsObservation,
)
from gbsv_nfl.evaluation.cells import DEFAULT_MAX_QUOTE_AGE_HOURS, build_game_cells
from gbsv_nfl.evaluation.predictions import build_prediction_cells

QUOTE_AT = datetime(2026, 8, 30, 15, tzinfo=UTC)


def _game() -> CanonicalGame:
    return CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 20, 20, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
    )


def _quote() -> OddsObservation:
    return OddsObservation(
        observation_id="obs-1",
        game_id="game-1",
        provider="test-provider",
        provider_event_id="event-1",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="Seattle Seahawks",
        line=None,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.5235602094,
        provider_timestamp_utc=QUOTE_AT,
        ingested_at_utc=QUOTE_AT,
        is_live=False,
        raw_payload_ref="raw-1",
    )


_UNSET = object()


def _fg_ml(as_of: datetime, max_quote_age_hours: float | object | None = _UNSET) -> MarketState:
    if max_quote_age_hours is _UNSET:
        cells = build_game_cells(_game(), (_quote(),), as_of_utc=as_of)
    else:
        assert max_quote_age_hours is None or isinstance(max_quote_age_hours, int | float)
        cells = build_game_cells(
            _game(), (_quote(),), as_of_utc=as_of, max_quote_age_hours=max_quote_age_hours
        )
    return next(
        c for c in cells if c.segment is Segment.FULL_GAME and c.market is Market.MONEYLINE
    )


def test_default_limit_matches_pick_card() -> None:
    from gbsv_nfl.evaluation import picks

    assert DEFAULT_MAX_QUOTE_AGE_HOURS == picks.DEFAULT_MAX_QUOTE_AGE_HOURS == 8


def test_quote_within_limit_is_available() -> None:
    cell = _fg_ml(datetime(2026, 8, 30, 23, tzinfo=UTC))  # exactly 8 h old
    assert cell.availability is AvailabilityStatus.AVAILABLE
    assert cell.decision is DecisionStatus.PASS


def test_expired_quote_is_unavailable_with_reason_and_provenance() -> None:
    cell = _fg_ml(datetime(2026, 9, 6, 15, tzinfo=UTC))  # a week old
    assert cell.availability is AvailabilityStatus.UNAVAILABLE
    assert cell.decision is DecisionStatus.UNAVAILABLE
    assert cell.reason is not None and cell.reason.startswith("stale quote:")
    assert "168.0h old (limit 8h)" in cell.reason
    assert cell.provenance == ("raw-1", "obs-1")
    assert (cell.provider, cell.bookmaker) == ("test-provider", "pinnacle")


def test_limit_is_configurable_and_can_be_disabled_for_replay() -> None:
    as_of = datetime(2026, 9, 6, 15, tzinfo=UTC)
    assert _fg_ml(as_of, max_quote_age_hours=200).availability is AvailabilityStatus.AVAILABLE
    assert _fg_ml(as_of, max_quote_age_hours=None).availability is AvailabilityStatus.AVAILABLE
    with pytest.raises(ValueError, match="must be positive"):
        _fg_ml(as_of, max_quote_age_hours=0)


def test_naive_as_of_is_rejected_not_read_as_host_local_time() -> None:
    with pytest.raises(ValueError, match="as_of_utc must be timezone-aware"):
        build_game_cells(_game(), (_quote(),), as_of_utc=datetime(2026, 8, 30, 20))
    with pytest.raises(ValueError, match="as_of_utc must be timezone-aware"):
        build_prediction_cells(_game(), (_quote(),), as_of_utc=datetime(2026, 8, 30, 20))
