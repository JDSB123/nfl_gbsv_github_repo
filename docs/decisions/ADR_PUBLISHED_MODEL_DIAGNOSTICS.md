# ADR: Published NFL model diagnostics are separate from stake eligibility

Date: 2026-10-05 UTC

## Status
ACCEPTED — implemented locally and validated before any deployment. This decision
changes the published research-card contract only; it does not authorize a push,
deployment, paid provider capture, or a staking-policy change.

## Context
The NFL pipeline already produces a pre-event feature artifact, prediction rows,
per-target quality statistics, and a 15-cell decision grid for every eligible
game:

- 3 segments: `1Q`, `1H`, `FG`.
- 5 markets per segment: spread, total, moneyline, away-team total, home-team
  total.
- Exactly 15 segment-market cells per game.

Previously, the published card emphasized `picks` and `tracking_leans`. When
fresh two-sided pre-kickoff quotes were absent, the fail-closed policy correctly
returned no stakeable rows, but the dashboard did not display the existing model
outputs or their quality and data-status evidence. That made a valid `PASS`
state look like missing model work.

Raw artifacts cannot be given to the browser. They can contain filesystem paths,
post-event labels, player identifiers, names, detailed provider records, and
other fields that are not part of the public research contract.

## Decision
Publish a separate, read-only `model_diagnostics` projection in the stored NFL
research card with schema version `nfl-model-diagnostics-v1`.

For each candidate game, the projection publishes all 15 cells and includes:

- segment, market, target, decision, and explicit blocking reason;
- pre-event model output (`p_calibrated_at_artifact_line` or `mu`/`sigma`),
  model family, model kind, public-safe feature metadata, and validation
  statistics;
- explicit model-quality blockers and configured pre-event feature-column
  exclusions;
- quote provenance only when a fresh valid quote exists, otherwise an explicit
  no-fresh-quote state;
- a curated pre-event context/form/injury-count/weather/market-anchor summary
  with a missing-fields list;
- an explicit feature timestamp state. `NOT_RECORDED` is never reinterpreted as
  fresh or pre-event verified.

The public projection never publishes raw player identifiers or names, realized
outcomes, model-training rows, artifact paths, odds-provider secrets, stakes,
or bet controls. Identifier-like feature-column names are withheld from the
public metadata.

Add `GET /api/nfl/diagnostics` as a dashboard-safe read-only view of the
published card. It reuses the stored-card path and never invokes `/fetch/nfl` or
paid odds capture. An optional `game_id` query parameter filters only the
already-published diagnostics.

The dashboard façade preserves `model_diagnostics`; the weekly desk caches and
renders it as a separate research-only audit panel. The panel has no tracking,
staking, or recommendation control. A zero-pick `PASS` card therefore remains
inspectable without weakening the pricing, freshness, or promotion gates.

## Consequences

### Positive

- Model scores, quality evidence, curated features, and all 15 cell decisions
  are visibly distinct from stake eligibility.
- Missing/stale quotes remain honest and auditable instead of being silently
  replaced with historical or synthetic prices.
- The browser continues to use stored-card reads only.
- Quality states such as candidate/stub remain visible rather than being
  promoted by presentation.

### Trade-offs

- Published card payloads are larger.
- Feature timestamp status exposes a pipeline gap (`NOT_RECORDED`) rather than
  masking it.
- The dashboard needs a compatible façade and module-cache revision before the
  panel is visible in a deployed environment.

## Non-goals

- No model retrain, promotion, calibration, or quality-threshold modification.
- No conversion of research cells into bets or recommendations.
- No fresh quote inference from stale, historical, or derived values.
- No deployment, Azure mutation, or cross-product integration.

## Evidence / reproducible checks

- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run python scripts/secret_scan.py`
- Dashboard façade tests, client tests, lint, format check, and build from the
  dashboard repository.
- Local evidence report: `docs/audits/PUBLISHED_MODEL_DIAGNOSTICS_2026-10-05.md`
  and machine-readable companion JSON.
