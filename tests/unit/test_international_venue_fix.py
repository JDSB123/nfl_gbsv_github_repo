"""Test that international neutral-site games use correct venue coordinates.

Regression test for the PHI@JAX London game (2026-10-09) which incorrectly
used Jacksonville weather (76F) instead of London (Tottenham Hotspur Stadium).
"""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.providers.nflverse import NflverseArtifact, normalize_schedule_csv
from gbsv_nfl.storage.raw import RawObjectStore


def _make_test_artifact(csv_data: str) -> NflverseArtifact:
    """Helper to create test artifact with real storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = RawObjectStore(Path(tmpdir))
        ref = store.persist("test", {"test": "data"}, datetime.now(UTC))
        
        return NflverseArtifact(
            commit_sha="test",
            source_url="test",
            immutable_url="test",
            retrieved_at_utc=datetime.now(UTC),
            sha256="test",
            commit_metadata_ref=ref,
            csv_ref=ref,
            columns=tuple(csv_data.split('\n')[0].split(',')),
        )


def test_phi_jax_london_uses_tottenham_stadium() -> None:
    """PHI@JAX in London should resolve to LON02 (Tottenham), not JAX00."""
    
    # This is the actual nflverse CSV row for the 2026-10-11 PHI@JAX London game
    # ruff: noqa: E501
    csv_data = """game_id,season,game_type,week,gameday,weekday,gametime,away_team,away_score,home_team,home_score,location,result,total,overtime,old_game_id,gsis,nfl_detail_id,pfr,pff,espn,ftn,away_rest,home_rest,away_moneyline,home_moneyline,spread_line,away_spread_odds,home_spread_odds,total_line,under_odds,over_odds,div_game,roof,surface,temp,wind,away_qb_id,home_qb_id,away_qb_name,home_qb_name,away_coach,home_coach,referee,stadium_id,stadium
2026_05_PHI_JAX,2026,REG,5,2026-10-11,Sunday,09:30,PHI,,JAX,,Neutral,,,,2026101100,60243,,202610110jax,30671,401872981,7084,7,7,300,-380,7.5,100,-120,41.5,-108,-112,0,outdoors,grass,,,00-0036389,00-0036971,Jalen Hurts,Trevor Lawrence,Nick Sirianni,Liam Coen,,JAX00,Tottenham Hotspur Stadium
"""
    
    artifact = _make_test_artifact(csv_data)
    records = normalize_schedule_csv(csv_data.encode('utf-8'), season=2026, artifact=artifact)
    
    assert len(records) == 1
    record = records[0]
    
    # The bug: nflverse has stadium_id=JAX00 but stadium name is Tottenham
    # Our fix: when location=Neutral and stadium name contains "tottenham", use LON02
    assert record.venue_observation.source_venue_id == "LON02", (
        f"Expected LON02 (Tottenham), got {record.venue_observation.source_venue_id}"
    )
    
    # Verify it's marked as neutral site
    assert record.is_neutral_site is True
    
    # Verify the venue resolves to London coordinates
    from gbsv_nfl.canonical.venues import resolve_venue
    venue = resolve_venue(record.venue_observation.source_venue_id)
    
    assert venue.latitude is not None
    assert venue.longitude is not None
    # Tottenham is in London, roughly 51.6N, 0.07W
    assert 51.5 < venue.latitude < 51.7, f"London latitude expected, got {venue.latitude}"
    assert -0.2 < venue.longitude < 0.0, f"London longitude expected, got {venue.longitude}"
    assert venue.timezone == "Europe/London"


def test_wembley_london_game() -> None:
    """Test Wembley Stadium identification."""
    # ruff: noqa: E501
    csv_data = """game_id,season,game_type,week,gameday,weekday,gametime,away_team,away_score,home_team,home_score,location,result,total,overtime,old_game_id,gsis,nfl_detail_id,pfr,pff,espn,ftn,away_rest,home_rest,away_moneyline,home_moneyline,spread_line,away_spread_odds,home_spread_odds,total_line,under_odds,over_odds,div_game,roof,surface,temp,wind,away_qb_id,home_qb_id,away_qb_name,home_qb_name,away_coach,home_coach,referee,stadium_id,stadium
2026_06_GB_NYG,2026,REG,6,2026-10-18,Sunday,09:30,GB,,NYG,,Neutral,,,,2026101800,60250,,202610180nyg,30678,401872988,7091,7,7,150,-200,3.5,100,-120,45.5,-108,-112,0,outdoors,grass,,,00-0036212,00-0033873,Jordan Love,Daniel Jones,Matt LaFleur,Brian Daboll,,NYG00,Wembley Stadium
"""
    
    artifact = _make_test_artifact(csv_data)
    records = normalize_schedule_csv(csv_data.encode('utf-8'), season=2026, artifact=artifact)
    
    assert len(records) == 1
    record = records[0]
    
    assert record.venue_observation.source_venue_id == "LON00"  # Wembley
    assert record.is_neutral_site is True


def test_mexico_city_game() -> None:
    """Test Estadio Azteca identification."""
    # ruff: noqa: E501
    csv_data = """game_id,season,game_type,week,gameday,weekday,gametime,away_team,away_score,home_team,home_score,location,result,total,overtime,old_game_id,gsis,nfl_detail_id,pfr,pff,espn,ftn,away_rest,home_rest,away_moneyline,home_moneyline,spread_line,away_spread_odds,home_spread_odds,total_line,under_odds,over_odds,div_game,roof,surface,temp,wind,away_qb_id,home_qb_id,away_qb_name,home_qb_name,away_coach,home_coach,referee,stadium_id,stadium
2026_11_MIA_KC,2026,REG,11,2026-11-25,Monday,20:15,MIA,,KC,,Neutral,,,,2026112500,60288,,202611250kan,30716,401873026,7129,10,10,250,-310,7.0,100,-120,49.5,-108,-112,0,outdoors,grass,,,00-0035228,00-0033873,Tua Tagovailoa,Patrick Mahomes,Mike McDaniel,Andy Reid,,KC00,Estadio Azteca
"""
    
    artifact = _make_test_artifact(csv_data)
    records = normalize_schedule_csv(csv_data.encode('utf-8'), season=2026, artifact=artifact)
    
    assert len(records) == 1
    record = records[0]
    
    assert record.venue_observation.source_venue_id == "MEX00"  # Estadio Azteca
    assert record.is_neutral_site is True
    
    # Verify Mexico City coordinates
    from gbsv_nfl.canonical.venues import resolve_venue
    venue = resolve_venue(record.venue_observation.source_venue_id)
    
    assert venue.timezone == "America/Mexico_City"
    assert venue.latitude is not None and 19.0 < venue.latitude < 19.5  # Mexico City
    assert venue.longitude is not None and -99.5 < venue.longitude < -99.0
