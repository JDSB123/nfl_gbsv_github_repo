# Virtual Crossing Capability Evidence

Evidence review timestamp: 2026-08-14 UTC  
Live probe status: `CONFIGURED_NOT_PROBED` (the key is present only in ignored local configuration; no request or entitlement claim has been made)

Current official documentation recommends the Timeline Weather API for new work. The legacy API is scheduled for retirement on 2026-12-31 and will not be used.

## Documented interface

- Base URL: `https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/`
- Location can be venue latitude/longitude.
- Date ranges use `/timeline/{location}/{date1}/{date2}`.
- `timezone=Z` makes request/result date-times UTC; persisted records must also retain the provider IANA timezone and original strings.
- `datetimeEpoch` is UTC epoch seconds and is preferred for unambiguous normalization.
- Relevant elements include temperature, humidity, precipitation/probability/type, wind speed/gust/direction, pressure, conditions, source, stations, timezone, and offset.
- `source` distinguishes observation (`obs`), forecast (`fcst`), historical forecast (`histfcst`), statistical forecast (`stats`), and combined data.
- Historical forecast controls require a historical-forecast license. Subscription entitlement is `UNKNOWN` until authenticated probing.
- Official responses can return 401 for key/subscription issues and 429 for assigned-limit exhaustion. No account-specific limit is asserted without a live response/account evidence.

## Point-in-time rule

Historical observed weather must never be substituted for a forecast that would have been available before kickoff. Training weather features require a forecast issuance/basis timestamp at or before the prediction timestamp. If historical-forecast entitlement is unavailable, forecast-derived historical features remain unavailable rather than being backfilled from future observations.

## Venue/roof rule

Weather records remain traceable for every venue. Indoor or confirmed-closed-roof games carry an explicit relevance state; weather provenance is not discarded and outdoor impact is not assumed.

## Sources

- [Timeline Weather API documentation](https://www.visualcrossing.com/resources/documentation/weather-api/timeline-weather-api/)
- [Weather service terms](https://www.visualcrossing.com/weather-service-terms/)

Pages fetched on 2026-08-14.
