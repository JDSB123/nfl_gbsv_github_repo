import csv
import io
from typing import cast
from zoneinfo import ZoneInfo

import httpx
import pytest

from gbsv_nfl.canonical.venues import (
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

        if venue.is_unresolved:
            # Must not have coordinates or timezone if unresolved
            assert venue.latitude is None
            assert venue.longitude is None
            assert venue.timezone is None

            # Neutral sites/international games usually have 'Neutral' location or specific stadiums
            # We enforce that they don't leak fake coords
            continue

        # Active resolved stadium
        assert venue.latitude is not None
        assert venue.longitude is not None
        assert venue.timezone is not None

        # Valid IANA timezone
        try:
            ZoneInfo(venue.timezone)
        except Exception as e:
            pytest.fail(f"Invalid timezone {venue.timezone} for {venue.stadium_name}: {e}")


def test_shared_stadiums_resolve() -> None:
    # MetLife (Giants / Jets)
    metlife = resolve_venue("NYC01")
    assert metlife.stadium_name == "MetLife Stadium"

    # SoFi (Rams / Chargers)
    sofi = resolve_venue("LAX01")
    assert sofi.stadium_name == "SoFi Stadium"
