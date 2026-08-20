# Venue Coordinates Data Contract

**Domain**: Canonical
**Entity**: Canonical Venue

## Purpose
Provides immutable and verified geographic coordinates (latitude, longitude) and IANA timezone for NFL venues, enabling accurate historical and point-in-time weather lookups.

## Fields
- `venue_id` (string): Stable UUID for the canonical venue identity.
- `stadium_name` (string): Name of the stadium.
- `pfr_stadium_id` (string, optional): Pro Football Reference stadium ID.
- `primary_team` (string, optional): Canonical team abbreviation.
- `latitude` (float): Latitude of the stadium.
- `longitude` (float): Longitude of the stadium.
- `timezone` (string): IANA timezone string (e.g., `America/New_York`).
- `roof` (string, optional): Roof type (e.g., dome, open, retractable).
- `surface` (string, optional): Playing surface type.
- `source` (string): Source URL or attribution for the data.
- `retrieved_at_utc` (datetime): Timestamp when the raw data was ingested.

## Invariants
1. All active regular season and postseason stadiums MUST have non-null `latitude`, `longitude`, and `timezone`.
2. The `timezone` MUST be a valid IANA string parsable by Python's `zoneinfo.ZoneInfo`.
3. Ambiguous matches during join (e.g., schedule to venue) MUST be rejected.
4. Neutral-site / international games without a verified venue row must have an explicit "unresolved" status and must NOT be populated with fake/default coordinates. Weather querying will be blocked for such events.

## Source
- **Primary enrichment**: [greerreNFL/Stadiums](https://github.com/greerreNFL/Stadiums)
- **Persisted Payload Provider**: `greerreNFL_stadiums`
