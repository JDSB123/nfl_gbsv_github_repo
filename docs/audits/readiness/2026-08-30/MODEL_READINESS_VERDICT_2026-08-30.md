# NFL Model Readiness Verdict (2026-08-30)

## Verdict
**NO_GO** for production betting / live staking.

Hosted HTTP surface (`/api/health`, `/api/scope`) is authenticated and correct. That is not the same as a staking-ready model.

## Executed Evidence
- Local gates: `uv run ruff check .`, `uv run mypy`, `uv run python -m pytest`, `uv run python scripts/secret_scan.py`
- Provider probe: `uv run gbsv-nfl providers probe --provider the_odds_api`
- Historical entitlement: `uv run gbsv-nfl providers probe --provider the_odds_api --historical`
- Historical featured backfill: five Sunday 17:00Z (18:00Z on 2026-01-04) snapshots
- Live snapshot: `uv run gbsv-nfl ingest odds-snapshot --season 2026`
- Live dry-run: `uv run gbsv-nfl pipeline live-dry-run --season 2026`
- FG baselines: `uv run gbsv-nfl models evaluate --target ml|spread|total --season 2025`
- Hosted: ARM GET Function App + authenticated GET `/api/health` and `/api/scope`
- AZDO: pipeline 12 latest build **1661** still `failed` on the pre-fix verify hostname path

## What Passed
- Local gates: 96 passed, coverage 83.68%, ruff/mypy/secret_scan 0 findings.
- The Odds API live events: HTTP 200, 272 NFL events.
- Historical events entitlement: **ENTITLED**, HTTP 200, 29 events at 2025-12-07T17:00:00Z.
- Historical featured backfill inserted **6286** observations across 5 snapshots (1 unmatched event on 2025-10-05).
- Point-in-time leakage tests added and passing (post-kickoff quotes/weather excluded; 15 cells always emitted).
- FG walk-forward logistic unstubbed to `walk_forward_logistic_fg_baseline` at n=108 quote-complete rows.
- Live capture for NE @ SEA requested all 12 documented market keys including `team_totals*` (144 observations).
- Live dry-run wrote operator HTML/CSV; **1** game (NE @ SEA) has **15/15 cells AVAILABLE as a union across books**. Decision remains **PASS** (no bet policy).
- Function App `azfnw4mvyt43ca5us` is Running (Flex Consumption, Python 3.14).
- Unauthenticated `/api/health` = **401**. Authenticated health = **200** `status=ready`, `expected_cells_per_game=15`. Authenticated scope = **200** `league=NFL` `count=15`.
- Verify script now falls back when ARM/CLI `defaultHostName` is empty: `${function_app}.azurewebsites.net`.

## Blocking Findings
- Book-level coverage on 2026-08-30: `full_15_count=0`, `max_quoted_cells=13`. The 15-cell live union for NE @ SEA used FanDuel (12), DraftKings (2, 1Q team totals), LowVig (1, FG total).
- Historical featured markets are only `h2h` / `spreads` / `totals`. Historical `full_15_count=0`, max 3 cells. 1Q/1H/team-total history stays **UNAVAILABLE**.
- CLV remains null. Reason: single as-of featured snapshot, no later genuine pre-kickoff close quote. No silent imputation.
- FG baseline is a research walk-forward fit, not a staking policy. Hit rates (ml 0.46 / spread 0.61 / total 0.56) are not an edge claim.
- Hosted CD pipeline 12 has not yet been re-run with this commit. Last run 1661 failed verify, then rollback-gate timed out.

## FG 2025 baseline metrics
| Target | n | logloss | brier | hit_rate | CLV | quality |
| --- | --- | --- | --- | --- | --- | --- |
| ml | 108 | 1.108 | 0.291 | 0.463 | null | walk_forward_logistic_fg_baseline |
| spread | 108 | 1.358 | 0.255 | 0.611 | null | walk_forward_logistic_fg_baseline |
| total | 108 | 1.078 | 0.279 | 0.556 | null | walk_forward_logistic_fg_baseline |

## Artifact Paths
- `docs/audits/readiness/2026-08-30/readiness_verdict.json`
- `docs/audits/readiness/2026-08-30/local_gates.json`
- `docs/audits/readiness/2026-08-30/hosted_function_probe.json`
- `docs/audits/readiness/2026-08-30/historical_entitlement.json`
- `docs/audits/readiness/2026-08-30/historical_backfill.json`
- `docs/audits/readiness/2026-08-30/live_dry_run.json`
- `docs/audits/readiness/2026-08-30/dashboard.html`
- `docs/audits/readiness/2026-08-30/model_{ml,spread,total}_2025.json`

## Immediate Next Commands
1. Push this commit to AZDO `main` and watch pipeline **12** through Verify (hostname fallback).
2. Do not stake. Keep cells at PASS until a book-complete 15-cell series and two-quote CLV exist.
3. Historical additional-markets backfill (period/team totals) only if event-odds historical is separately entitled; do not invent keys.
