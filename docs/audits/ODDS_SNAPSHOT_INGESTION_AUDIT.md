# Live Odds Snapshot Ingestion Audit

Verified: 2026-08-20 UTC

## Command

```text
uv run gbsv-nfl ingest odds-snapshot --season 2026
uv run gbsv-nfl reports coverage --date 2026-08-20
```

## Evidence

- The authenticated The Odds API event-market discovery returned 10 bookmakers for
  the selected upcoming event and documented availability for all requested
  1Q/1H/FG scope keys.
- Event odds were requested only for the market keys returned by that discovery.
- Team identities and a UTC kickoff within the documented 10-minute tolerance
  resolved the provider event to canonical game
  `nfl-15d72e8f-ce2e-5ed8-8f0f-8a15f4d6adc2`; ambiguous events are rejected.
- The ingestion persisted immutable raw provider responses before normalization,
  then wrote 106 direct normalized quote observations: 106 inserted and 0
  duplicates.
- The normalized observations carry 2026-08-20 UTC provider timestamps and
  preserve direct provider/bookmaker/event/raw-payload provenance.
- The coverage report emitted 10 event/provider/bookmaker/date groups. Every
  group has exactly 15 cells. Observed quoted-cell counts were 3, 6, or 13;
  missing cells remain `quote_count=0` rather than inferred or fabricated.
- Two groups contained at least one 1Q quote, three contained at least one 1H
  quote, and two contained at least one direct team-total quote. This is a
  snapshot of actual availability, not a claim of universal provider coverage.

## Boundaries

- This capture does not establish historical entitlement, closing lines, or
  full 15-cell availability for every bookmaker.
- Virtual Crossing remains configured but unprobed. No weather request was made
  because verified canonical venue coordinates and timezone history have not
  been added.
