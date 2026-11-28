"""Canonical venue identities and source-specific roof observations."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from importlib import resources
from uuid import NAMESPACE_URL, uuid5


class RoofType(StrEnum):
    CLOSED = "closed"
    DOME = "dome"
    OUTDOORS = "outdoors"
    OPEN = "open"
    RETRACTABLE = "retractable"


# Retractable-roof NFL home stadiums by nflverse ``stadium_id`` (maintained list, tested in
# tests/unit/test_retractable_roof_rule.py). nflverse leaves ``roof`` blank until a game
# is played; training and backtests see the realized ``closed``/``open`` label. Before
# kickoff a blank roof at these venues is served as CLOSED (owner-approved 2026-11-21;
# docs/audits/ROOF_RULE_RESEARCH_2026-11-21.md: 91.5% accurate on 2023-25).
RETRACTABLE_ROOF_STADIUM_IDS: frozenset[str] = frozenset(
    {
        "PHO00",  # State Farm Stadium (ARI)
        "ATL97",  # Mercedes-Benz Stadium (ATL)
        "DAL00",  # AT&T Stadium (DAL)
        "HOU00",  # NRG Stadium (HOU)
        "IND00",  # Lucas Oil Stadium (IND)
    }
)
PREGAME_RETRACTABLE_ROOF = "closed"


def pregame_roof_value(roof: object, source_venue_id: str | None) -> str | None:
    """Roof string the live code uses to decide indoor vs outdoor.

    A recorded roof (``dome``/``closed``/``open``/``outdoors``/...) is returned as is. A
    blank roof at a retractable-roof stadium is ``closed``; any other blank stays None
    (treated as outdoors). Never applied to backtests, which read the realized roof.
    """
    value = getattr(roof, "value", roof)
    text = str(value).strip().lower() if value is not None else ""
    if text:
        return text
    if (source_venue_id or "").strip().upper() in RETRACTABLE_ROOF_STADIUM_IDS:
        return PREGAME_RETRACTABLE_ROOF
    return None


def canonical_venue_id(source_venue_id: str) -> str:
    """Create an internal ID for an explicitly mapped nflverse venue identifier."""
    if not source_venue_id.strip():
        raise ValueError("source venue ID is required")
    identity = f"nfl|venue|nflverse|{source_venue_id.strip().upper()}"
    return f"nfl-venue-{uuid5(NAMESPACE_URL, identity)}"


@dataclass(frozen=True, slots=True)
class CanonicalVenue:
    venue_id: str
    stadium_name: str
    latitude: float | None
    longitude: float | None
    timezone: str | None
    pfr_stadium_id: str | None
    primary_team: str | None
    roof: RoofType | None
    surface: str | None
    source: str
    retrieved_at_utc: datetime
    is_unresolved: bool


@dataclass(frozen=True, slots=True)
class VenueRoofObservation:
    venue_id: str
    source: str
    source_venue_id: str
    source_venue_name: str
    roof: RoofType | None
    observed_for_game_id: str
    observed_at_utc: datetime


_VENUES_BY_SOURCE_ID: dict[str, CanonicalVenue] = {}


def _load_venues() -> None:
    if _VENUES_BY_SOURCE_ID:
        return
    text = resources.read_text("gbsv_nfl.canonical", "venues_data.json")
    data = json.loads(text)

    # Rows from the greerreNFL/Stadiums snapshot share one retrieval time; rows added
    # later (international venues) carry their own explicit source and retrieval time.
    default_source = "https://github.com/greerreNFL/Stadiums"
    default_retrieved_at = datetime(2026, 8, 30, tzinfo=UTC)

    for row in data:
        source_id = row["source_stadium_id"]
        roof_val = row["roof"]
        roof_type = RoofType(roof_val) if roof_val else None
        source = row.get("source", default_source)
        retrieved_raw = row.get("retrieved_at_utc")
        retrieved_at = (
            datetime.fromisoformat(retrieved_raw) if retrieved_raw else default_retrieved_at
        )
        if retrieved_at.tzinfo is None:
            raise ValueError(f"venue {source_id} retrieved_at_utc must be timezone-aware")

        venue = CanonicalVenue(
            venue_id=canonical_venue_id(source_id),
            stadium_name=row["stadium_name"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            timezone=row["timezone"],
            pfr_stadium_id=source_id,
            primary_team=None,
            roof=roof_type,
            surface=row["surface"],
            source=source,
            retrieved_at_utc=retrieved_at,
            is_unresolved=False,
        )
        _VENUES_BY_SOURCE_ID[source_id] = venue


def resolve_venue(source_stadium_id: str) -> CanonicalVenue:
    _load_venues()
    if not source_stadium_id.strip():
        raise ValueError("source stadium ID is required")

    venue = _VENUES_BY_SOURCE_ID.get(source_stadium_id)
    if not venue:
        # Create an explicit unresolved venue for international / neutral sites
        # that aren't mapped in greerreNFL/Stadiums.
        return CanonicalVenue(
            venue_id=canonical_venue_id(source_stadium_id),
            stadium_name=source_stadium_id,
            latitude=None,
            longitude=None,
            timezone=None,
            pfr_stadium_id=None,
            primary_team=None,
            roof=None,
            surface=None,
            source="unresolved",
            retrieved_at_utc=datetime.now(UTC),
            is_unresolved=True,
        )
    return venue
