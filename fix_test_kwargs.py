with open('tests/unit/test_cli.py', 'r') as f:
    content = f.read()

content = content.replace(
    'ProviderEventMapping("test", "test", "game-1", kickoff, kickoff, "test", 1.0)',
    'ProviderEventMapping(provider="test", provider_event_id="test", game_id="game-1", first_seen_at_utc=kickoff, last_seen_at_utc=kickoff, method="test", confidence=1.0)'
)
content = content.replace(
    'ProviderEventMapping("test", "test", "game-2", kickoff, kickoff, "test", 1.0)',
    'ProviderEventMapping(provider="test", provider_event_id="test", game_id="game-2", first_seen_at_utc=kickoff, last_seen_at_utc=kickoff, method="test", confidence=1.0)'
)

content = content.replace(
    'VenueRoofObservation("SEA00", "test", "test", "test", RoofType.OUTDOORS, "game-1", kickoff)',
    'VenueRoofObservation(venue_id="SEA00", venue_name="test", location="test", roof_type_source="test", roof_type=RoofType.OUTDOORS, game_id="game-1", kickoff_utc=kickoff)'
)
content = content.replace(
    'VenueRoofObservation("FAKE_UNRESOLVED", "test", "test", "test", RoofType.OUTDOORS, "game-2", kickoff)',
    'VenueRoofObservation(venue_id="FAKE_UNRESOLVED", venue_name="test", location="test", roof_type_source="test", roof_type=RoofType.OUTDOORS, game_id="game-2", kickoff_utc=kickoff)'
)

with open('tests/unit/test_cli.py', 'w') as f:
    f.write(content)
