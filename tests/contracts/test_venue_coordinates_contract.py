import csv
import io
from typing import cast
from zoneinfo import ZoneInfo

import httpx
import pytest

from gbsv_nfl.canonical.venues import (
    canonical_venue_id,
    resolve_venue,
)


def get_nflverse_schedule_rows() -> list[dict[str, str]]:
    with httpx.Client(follow_redirects=True) as client:
        resp = client.get(
            "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
        )
    resp.raise_for_status()
    text = resp.content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    return [cast(dict[str, str], row) for row in reader]


@pytest.fixture(scope="module")
def schedule_rows() -> list[dict[str, str]]:
    return get_nflverse_schedule_rows()


def test_active_venues_have_valid_coordinates_and_timezone(
    schedule_rows: list[dict[str, str]],
) -> None:
    # Test years current + next
    target_seasons = {"2025", "2026"}

    for row in schedule_rows:
        if row["season"] not in target_seasons:
            continue

        stadium_id = row["stadium_id"]
        assert stadium_id, "nflverse schedule missing stadium_id"

        venue = resolve_venue(stadium_id)
        assert venue is not None

        assert not venue.is_unresolved, (
            f"active venue {stadium_id} ({row.get('stadium')}) is not canonicalized"
        )

        # Active resolved stadium
        assert venue.latitude is not None
        assert venue.longitude is not None
        assert venue.timezone is not None

        # Valid IANA timezone
        try:
            ZoneInfo(venue.timezone)
        except Exception as e:
            pytest.fail(f"Invalid timezone {venue.timezone} for {venue.stadium_name}: {e}")


def test_2026_international_venues_resolve_with_explicit_provenance() -> None:
    # International Series venues were absent from greerreNFL/Stadiums; each was added
    # with its own source and retrieval time, and none may fall back to the snapshot.
    for stadium_id, timezone in {
        "MEL00": "Australia/Melbourne",
        "RIO00": "America/Sao_Paulo",
        "PAR00": "Europe/Paris",
        "MAD01": "Europe/Madrid",
        "MUN01": "Europe/Berlin",
    }.items():
        venue = resolve_venue(stadium_id)
        assert not venue.is_unresolved, stadium_id
        assert venue.latitude is not None and venue.longitude is not None
        assert venue.timezone == timezone
        ZoneInfo(timezone)
        assert venue.source.startswith("https://en.wikipedia.org/wiki/"), stadium_id
        assert venue.retrieved_at_utc.tzinfo is not None


def test_resolve_venue_is_keyed_by_nflverse_stadium_id_not_canonical_uuid() -> None:
    # Regression guard: the pipeline once looked venues up by canonical UUID and every
    # venue silently resolved as "no coordinates".
    assert not resolve_venue("SEA00").is_unresolved
    assert resolve_venue(canonical_venue_id("SEA00")).is_unresolved


def test_shared_stadiums_resolve() -> None:
    # MetLife (Giants / Jets)
    metlife = resolve_venue("NYC01")
    assert metlife.stadium_name == "MetLife Stadium"

    # SoFi (Rams / Chargers)
    sofi = resolve_venue("LAX01")
    assert sofi.stadium_name == "SoFi Stadium"
