# Venue Source Selection Audit

**Date**: 2026-08-20
**Target**: Canonical venue coordinates and timezone mapping

## Goal
A version-controlled canonical venue table with verified lat/lon + IANA timezone for every stadium that appears in the active nflverse schedule, so weather can be queried without invented locations.

## Inventory of Existing Sources
1. **nflverse schedule**: Contains `stadium_id`, `stadium` (name), `roof`, `surface`. Typically does not have latitude, longitude, and IANA timezone.
2. **greerreNFL/Stadiums**: Recommended primary enrichment. Built to join with nflfastR (nflverse). Has `stadium_id` matching nflverse, `lat`, `lon`, `tz` (IANA timezone), and other features.

## Decision
Selected **greerreNFL/Stadiums** (`stadiums.csv`) as the primary enrichment source for NFL venues.
It provides exact matches on `stadium_id` used by `nflverse` and includes manually verified `lat`, `lon`, and `tz`.
The raw source has been persisted immutably in `RawObjectStore` using provider name `greerreNFL_stadiums`.

## Attribution and Source URL
- **Source Repository**: `https://github.com/greerreNFL/Stadiums`
- **File**: `data/stadiums.csv`
- **Retrieved At**: `2026-08-20`
