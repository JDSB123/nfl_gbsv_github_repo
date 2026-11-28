"""Central-time (America/Chicago) wall-clock views over UTC instants.

UTC remains the single source of truth for every stored timestamp and every join.
These helpers only derive a human-facing Central-time rendering plus the Central
calendar "slate date" that US operators use to group an NFL slate. ``America/Chicago``
is used (not a fixed UTC-6) so the CST/CDT daylight-saving transition that occurs inside
an NFL season is handled correctly: early-season kickoffs render as CDT and late-season
kickoffs render as CST without any manual offset bookkeeping.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

CENTRAL_ZONE = ZoneInfo("America/Chicago")


def ensure_utc(instant: datetime, name: str = "timestamp") -> datetime:
    """Return a timezone-aware ``instant`` converted to UTC; reject naive datetimes.

    ``datetime.astimezone`` silently reads a naive value as the *host's* local time, so
    the same replay would use different cutoffs on UTC and non-UTC hosts. Every
    caller-supplied instant (``as_of``, ``now``, kickoff, capture time) must carry an
    explicit offset.
    """
    if instant.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware (UTC)")
    return instant.astimezone(UTC)


def parse_utc(text: str) -> datetime:
    """Parse a stored ISO-8601 timestamp deterministically as UTC.

    Stored ``*_utc`` fields are UTC by contract; a value persisted without an offset
    (or with a trailing ``Z``) is read as UTC, never as host-local time.
    """
    parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def to_central(instant: datetime) -> datetime:
    """Return ``instant`` expressed in America/Chicago wall-clock time."""
    if instant.utcoffset() is None:
        raise ValueError("instant must be timezone-aware")
    return instant.astimezone(CENTRAL_ZONE)


def central_slate_date(instant: datetime) -> date:
    """Central calendar date for grouping a slate.

    A kickoff stored as UTC after midnight still belongs to the prior US slate day; the
    Central date reflects that (e.g. a UTC ``Dec 20 01:00`` kickoff is the ``Dec 19``
    Central slate), which the UTC calendar date would get wrong.
    """
    return to_central(instant).date()


def central_label(instant: datetime) -> str:
    """Human-readable Central kickoff, e.g. ``2026-10-04 12:00 CDT``."""
    return to_central(instant).strftime("%Y-%m-%d %H:%M %Z")
