# Virtual Crossing Probe Audit

**Date**: 2026-08-20
**Target**: Visual Crossing API (virtual_crossing provider)

## Overview
A live probe was executed to verify weather entitlement and API integration using the newly mapped canonical venue coordinates.

## Venues Selected
1. **BAL00** (M&T Bank Stadium)
   - Status: Outdoor
   - Coordinates: 39.277958, -76.6227221

2. **ATL97** (Mercedes-Benz Stadium)
   - Status: Retractable / Outdoors
   - Coordinates: 33.7555052, -84.4008484

## Results
The `providers probe` command executed successfully, returning `HTTP 200 OK` for both venues. The raw responses were persisted immutably in `RawObjectStore` using the provider tag `virtual_crossing`. 

### Normalized Output
Weather observations were properly extracted with fields mapping to the `WeatherObservation` domain model.
- `BAL00` generated 48 hourly observations, sample conditions: "Partially cloudy", temp: 82.6 F.
- `ATL97` generated 48 hourly observations, sample conditions: "Clear", temp: 87.5 F.

No secret values were exposed. Weather lookups are correctly functioning and utilizing real coordinates from the Canonical Venue Table.

## Next Steps
Integrate this weather lookup logic into the live weekly Azure data pipeline, respecting the rule to only query weather for venues that are not explicitly marked as `is_unresolved`.
