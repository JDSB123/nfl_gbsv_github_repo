# Published NFL Model Diagnostics — Local Integration Audit

Date: 2026-10-05 UTC  
Status: **PASS — local implementation validated; not pushed or deployed**

## Problem addressed

The producer already generated predictions and quality artifacts for every NFL
segment-market target, but the published dashboard surface emphasized stakeable
rows. A missing fresh quote correctly produced `PASS`/blocked decisions, while
hiding the model score, quality evidence, feature context, and reason for the
block from the normal browser view.

This change makes the audit evidence visible without changing the fail-closed
pricing or staking policies.

## Delivered contract

### Producer

- `build_today_pick_card()` now attaches `model_diagnostics` using
  `nfl-model-diagnostics-v1`.
- Each candidate game has exactly 15 cells: 3 segments × 5 markets.
- Each cell includes a decision/reason, safe model score, quality state and
  metrics, pre-event eligibility exclusions, and fresh-quote context.
- Curated game features expose context, form, injury counts, weather, market
  anchors, and a `missing_fields` list. Raw player names/identifiers, realized
  outcomes, raw artifact rows, and artifact paths are excluded.
- `feature_as_of_utc` is exposed only as a truthful status. The current local
  artifact does not record it, so the contract reports `NOT_RECORDED`; it never
  claims freshness or pre-event verification.
- `GET /api/nfl/diagnostics` is a safe stored-card view, supports optional
  `game_id` filtering, and does not invoke `/fetch/nfl` or a paid capture.

### Dashboard

- The NFL façade preserves `model_diagnostics` from the producer card.
- Weekly Lineup preserves it in cache and renders a separate read-only
  **NFL model audit** panel even when `picks` is empty.
- The panel displays the model score (`P` or `μ`/`σ`), quote availability,
  validation statistics, quality blockers, unverified feature-column blocks,
  curated pre-event feature summary, and explicit missingness.
- The panel does not render a tracker, stake, bet, or recommendation control.
- All weekly desk loader and child-module cache references were moved to
  `38.27.0-desk`.

## Local artifact evidence

The inspected local artifact was `data/pipeline/2026-10-05/`:

- 15 unique prediction targets and 15 quality-target records.
- 3 classification and 12 regression quality records.
- 20,685 prediction rows and 1,411 feature rows.
- All 1,411 feature rows lack `feature_as_of_utc`; this is now visible as
  `NOT_RECORDED`, not suppressed.
- `home_win_1q` includes configured pre-event-unverified schedule identity
  feature columns. Its diagnostics expose the exclusion and the existing
  decision policy remains blocked; no quality promotion or stake inference was
  added.

See [machine-readable evidence](PUBLISHED_MODEL_DIAGNOSTICS_2026-10-05.json).

## Validation

| Surface | Result |
| --- | --- |
| Producer `ruff` | pass |
| Producer `mypy` | pass |
| Producer tests | 356 passed; coverage 84.69% |
| Producer secret scan | 0 findings |
| Dashboard Functions lint | pass |
| Dashboard Functions format check | pass |
| Dashboard Functions tests | 30 suites / 339 tests passed |
| Dashboard client tests | 43 tests passed |
| Dashboard client build | pass; existing bundle-budget warnings remain |
| Dashboard contract validation | pass |
| Dashboard tooling validation | pass |
| `git diff --check` | pass in both local repositories |

## Boundaries retained

- NFL scope only.
- No paid provider capture, remote push, Azure deployment, or cloud mutation.
- No synthetic or stale quote substituted for a missing live quote.
- No promotion of candidate/stub quality into an actionable bet.
- No post-event outcomes, player identifiers, secrets, or filesystem paths in
  the public diagnostics projection.
