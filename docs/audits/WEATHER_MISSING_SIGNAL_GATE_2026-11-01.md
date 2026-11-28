# Weather missingness blocks unvalidated edges (2026-11-01)

A real outdoor kickoff requires a named weather source with both temperature
and wind inside the model's supported seven-day forecast horizon. Missing
values must not silently become neutral weather and then produce a prominent
unvalidated market edge or five-fire research card.

The model may retain its score projection for auditability, but all FG, 1H and
1Q preview edge/fire fields and 15 market-cell expected-value fields are
suppressed for that game. The producer exports
`weather_integrity_status=BLOCKED` and
`WEATHER_DATA_QUALITY_BLOCK`. Concurrent QB blocks remain separately visible.

Games outside the forecast horizon are explicitly marked
`OUTSIDE_FORECAST_WINDOW` rather than counted as missing. Domes and
closed-roof games are `NOT_APPLICABLE_INDOOR`.

This patch does not invent weather, change model weights, turn on recalibration,
promote unvalidated segment skill, or change staking `PASS`.

Regression tests:
```sh
PYTHONPATH=src uv run pytest tests/unit/test_feature_health.py -q
uv run ruff check .
uv run mypy
```
