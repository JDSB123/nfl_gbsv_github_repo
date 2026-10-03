"""Central-time (America/Chicago) wall-clock views over UTC instants.

UTC remains the single source of truth for every stored timestamp and every join.
These helpers only derive a human-facing Central-time rendering plus the Central
calendar "slate date" that US operators use to group an NFL slate. ``America/Chicago``
is used (not a fixed UTC-6) so the CST/CDT daylight-saving transition that occurs inside
an NFL season is handled correctly: early-season kickoffs render as CDT and late-season
kickoffs render as CST without any manual offset bookkeeping.
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

CENTRAL_ZONE = ZoneInfo("America/Chicago")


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
