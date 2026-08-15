"""Canonical venue identities and source-specific roof observations."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import NAMESPACE_URL, uuid5


class RoofType(StrEnum):
    CLOSED = "closed"
    DOME = "dome"
    OUTDOORS = "outdoors"
    OPEN = "open"
    RETRACTABLE = "retractable"


def canonical_venue_id(source_venue_id: str) -> str:
    """Create an internal ID for an explicitly mapped nflverse venue identifier."""
    if not source_venue_id.strip():
        raise ValueError("source venue ID is required")
    identity = f"nfl|venue|nflverse|{source_venue_id.strip().upper()}"
    return f"nfl-venue-{uuid5(NAMESPACE_URL, identity)}"


@dataclass(frozen=True, slots=True)
class VenueRoofObservation:
    venue_id: str
    source: str
    source_venue_id: str
    source_venue_name: str
    roof: RoofType | None
    observed_for_game_id: str
    observed_at_utc: datetime
