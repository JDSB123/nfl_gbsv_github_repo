"""Typed, UTC-aware canonical records and complete game-level output states."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from gbsv_nfl.domain.markets import EXPECTED_CELLS, EXPECTED_CELLS_PER_GAME, Market, Segment

UtcDatetime = Annotated[AwareDatetime, Field(description="Timezone-aware UTC timestamp")]


def _require_utc(value: datetime) -> datetime:
    offset = value.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError("timestamp must be UTC-aware")
    return value


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WeatherObservation(FrozenModel):
    venue_id: str
    observed_at_utc: datetime
    ingested_at_utc: UtcDatetime
    temp: float | None
    wind: float | None
    precip: float | None
    conditions: str | None
    source_ref: str

    _weather_ingested_is_utc = field_validator("ingested_at_utc")(_require_utc)


class GameStatus(StrEnum):
    SCHEDULED = "scheduled"
    LIVE = "live"
    FINAL = "final"
    POSTPONED = "postponed"
    CANCELLED = "cancelled"


class AvailabilityStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    UNKNOWN = "UNKNOWN"


class DecisionStatus(StrEnum):
    BET = "BET"
    LEAN = "LEAN"
    PASS = "PASS"
    UNAVAILABLE = "UNAVAILABLE"
    DATA_QUALITY_BLOCK = "DATA_QUALITY_BLOCK"


class CanonicalGame(FrozenModel):
    game_id: str
    league: str = "NFL"
    season: int = Field(ge=1920)
    season_type: str
    week: int | None = Field(default=None, ge=1)
    scheduled_start_utc: UtcDatetime
    home_team_id: str
    away_team_id: str
    venue_id: str | None = None
    status: GameStatus
    created_at_utc: UtcDatetime
    updated_at_utc: UtcDatetime

    _scheduled_is_utc = field_validator("scheduled_start_utc", "created_at_utc", "updated_at_utc")(
        _require_utc
    )

    @model_validator(mode="after")
    def validate_game(self) -> CanonicalGame:
        if self.league != "NFL":
            raise ValueError("league must be NFL")
        if self.home_team_id == self.away_team_id:
            raise ValueError("home and away teams must differ")
        return self


class ProviderEventMapping(FrozenModel):
    provider: str
    provider_event_id: str
    game_id: str
    first_seen_at_utc: UtcDatetime
    last_seen_at_utc: UtcDatetime
    method: str
    confidence: float = Field(ge=0, le=1)
    audit_notes: str | None = None

    _timestamps_are_utc = field_validator("first_seen_at_utc", "last_seen_at_utc")(_require_utc)


LIVE_OBSERVATION_SOURCE = "odds_api_live"
HISTORICAL_OBSERVATION_SOURCE = "odds_api_historical"


class OddsObservation(FrozenModel):
    observation_id: str
    game_id: str
    provider: str
    provider_event_id: str
    bookmaker: str
    segment: Segment
    market: Market
    side: str
    line: float | None
    american_price: int | None
    decimal_price: float = Field(gt=1)
    implied_probability_raw: float = Field(gt=0, lt=1)
    provider_timestamp_utc: UtcDatetime
    ingested_at_utc: UtcDatetime
    is_live: bool
    raw_payload_ref: str
    source_quality_flags: tuple[str, ...] = ()
    source: str = "odds_api_live"
    available_at_utc: UtcDatetime | None = None

    _timestamps_are_utc = field_validator("provider_timestamp_utc", "ingested_at_utc")(
        _require_utc
    )

    @field_validator("available_at_utc")
    @classmethod
    def _available_at_is_utc(cls, value: UtcDatetime | None) -> UtcDatetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("available_at_utc must be timezone-aware (UTC)")
        return value


def is_pre_event_available(
    observation: OddsObservation,
    *,
    as_of_utc: datetime,
    kickoff_utc: datetime,
) -> bool:
    """Whether an odds observation was locally available before the event.

    Provider time establishes when the quote was produced; local ingestion time establishes
    when this system could have used it. Both must be available at the requested as-of and
    strictly before kickoff. This rejects late historical backfills that would otherwise
    make a replay appear to know a quote before it was locally observable.
    
    For historical backfill data (source=odds_api_historical), available_at_utc is the
    Odds API snapshot timestamp, allowing pre-kickoff snapshots to be admitted while
    still rejecting post-kickoff ones.
    """
    if as_of_utc.utcoffset() is None or kickoff_utc.utcoffset() is None:
        raise ValueError("pre-event availability requires timezone-aware timestamps")
    as_of = as_of_utc.astimezone(UTC)
    kickoff = kickoff_utc.astimezone(UTC)
    
    availability_time = (
        observation.available_at_utc
        if observation.source == HISTORICAL_OBSERVATION_SOURCE
        and observation.available_at_utc is not None
        else observation.ingested_at_utc
    )
    
    return (
        not observation.is_live
        and observation.provider_timestamp_utc <= as_of
        and availability_time <= as_of
        and observation.provider_timestamp_utc < kickoff
        and availability_time < kickoff
    )


class DroppedQuote(FrozenModel):
    """A provider quote that could not be mapped to a 15-cell market.

    Preserved as data (never silently discarded) so consensus bias from systematically
    unmappable books is auditable. The raw payload remains the source of truth.
    """

    dropped_quote_id: str
    game_id: str
    provider: str
    provider_event_id: str
    bookmaker: str
    provider_market_key: str
    outcome_name: str
    description: str
    line: float | None
    decimal_price: float
    provider_timestamp_utc: UtcDatetime
    ingested_at_utc: UtcDatetime
    reason: str
    raw_payload_ref: str

    _timestamps_are_utc = field_validator("provider_timestamp_utc", "ingested_at_utc")(_require_utc)


class MarketState(FrozenModel):
    game_id: str
    segment: Segment
    market: Market
    availability: AvailabilityStatus
    decision: DecisionStatus
    provider: str | None = None
    bookmaker: str | None = None
    reason: str | None = None
    provenance: tuple[str, ...] = ()

    @model_validator(mode="after")
    def unavailable_is_explained(self) -> MarketState:
        if self.availability is AvailabilityStatus.UNAVAILABLE:
            if self.decision is not DecisionStatus.UNAVAILABLE:
                raise ValueError("unavailable markets must have an UNAVAILABLE decision")
            if not self.reason or not self.provenance:
                raise ValueError("unavailable markets require reason and provenance")
        return self


def complete_market_states(
    game_id: str,
    observed: dict[tuple[Segment, Market], MarketState],
    *,
    unavailable_reason: str,
    provenance: tuple[str, ...],
) -> tuple[MarketState, ...]:
    """Return all 15 states; never silently drop an absent provider quote."""
    states = tuple(
        observed.get(
            (cell.segment, cell.market),
            MarketState(
                game_id=game_id,
                segment=cell.segment,
                market=cell.market,
                availability=AvailabilityStatus.UNAVAILABLE,
                decision=DecisionStatus.UNAVAILABLE,
                reason=unavailable_reason,
                provenance=provenance,
            ),
        )
        for cell in EXPECTED_CELLS
    )
    if len(states) != EXPECTED_CELLS_PER_GAME:
        raise RuntimeError("game output must contain exactly 15 states")
    if len({(state.segment, state.market) for state in states}) != len(states):
        raise RuntimeError("game output contains duplicate segment-market states")
    if any(state.game_id != game_id for state in states):
        raise ValueError("observed state belongs to a different game")
    return states
