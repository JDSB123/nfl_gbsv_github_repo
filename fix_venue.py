with open('tests/unit/test_cli.py', 'r') as f:
    content = f.read()

content = content.replace(
    'VenueRoofObservation(venue_id="SEA00", venue_name="test", location="test", roof_type_source="test", roof_type=RoofType.OUTDOORS, game_id="game-1", kickoff_utc=kickoff)',
    'VenueRoofObservation(venue_id="SEA00", source="test", source_venue_id="test", source_venue_name="test", roof=RoofType.OUTDOORS, observed_for_game_id="game-1", observed_at_utc=kickoff)'
)
content = content.replace(
    'VenueRoofObservation(venue_id="FAKE_UNRESOLVED", venue_name="test", location="test", roof_type_source="test", roof_type=RoofType.OUTDOORS, game_id="game-2", kickoff_utc=kickoff)',
    'VenueRoofObservation(venue_id="FAKE_UNRESOLVED", source="test", source_venue_id="test", source_venue_name="test", roof=RoofType.OUTDOORS, observed_for_game_id="game-2", observed_at_utc=kickoff)'
)

with open('tests/unit/test_cli.py', 'w') as f:
    f.write(content)
