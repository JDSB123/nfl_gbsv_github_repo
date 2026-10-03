# Azure Functions Code Generation and Deployment Status

Updated: 2026-10-03 UTC

| Phase | Status | Evidence |
| --- | --- | --- |
| Governing instructions | Complete | `START_HERE.md` and `AGENTS.md` read completely. |
| Local environment audit | Complete | Host, runtimes, Docker, Git, Azure/ADO tools and isolated auth contexts recorded in `docs/audits/LOCAL_ENVIRONMENT_AUDIT.md`. |
| Git/environment skeleton | Complete | Git initialized on `main`; workspace Python 3.12 `.venv`; `uv.lock`; `.env` and `.venv` ignored. |
| Secret scan | Complete | Repository-local non-value-printing scan: zero findings. |
| Provider documentation | Complete for initial sources | Current official provider evidence and source gaps recorded under `docs/provider_research`. |
| Live provider probes | Partial authenticated evidence | The Odds API authenticated health/current-event probe returned HTTP 200 with 272 preserved NFL event records and quota-header names, and a live event-markets/event-odds snapshot inserted 72 observations for quote date `2026-08-21`. Bookmaker-level 15-cell completeness is still partial (`full_15_count=0`, `max_quoted_cells=13`), and historical entitlement remains `UNKNOWN`. Virtual Crossing live probe returned `live-ok` for two resolved venues. |
| Canonical domain/invariant | Complete foundation | Typed UTC records, all 32 NFL franchises, deterministic event IDs, and exactly 15 cells per game. |
| Odds ingestion/replay | Complete foundation | Current adapter, immutable content-addressed raw store, direct-quote normalization, team-total split, replay and malformed-side tests. |
| Weather ingestion | Complete foundation + live current-weather evidence | UTC Timeline adapter and raw persistence; live capability probe succeeded for two resolved venues, while historical-forecast entitlement remains unproven. |
| Coverage and pricing | Complete local foundation | Explicit 15-cell coverage rows, per-event/provider/bookmaker/UTC-date machine-readable coverage report, American/decimal conversion and proportional margin-free utility. |
| Silver observation storage | Complete locally | SQLite-backed normalized observation store preserves validated JSON records, raw references, UTC quote date filtering, and deterministic duplicate detection by observation ID. |
| Local validation | Passing | 84 tests; 84.37% coverage; Ruff, strict mypy, pytest, and secret scan pass locally on 2026-08-21. Existing clean Functions-host startup and local endpoint checks remain verified. |
| Functions application | Generated; locally validated | Python v2 function app exposes function-authenticated health and exact 15-cell scope endpoints. |
| Azure infrastructure | Validated | Authoritative Azure validation workflow complete; Bicep compile, policy review, read-only preview, package, RBAC review, and proof pass. |
| Historical/model/live pipeline | Partial local dry-run evidence | Local `weekly-dry-run` executed and produced pipeline artifacts (`predictions.json`, `features.json`) for `2026-08-21`, but historical provider entitlement/backfill evidence and production-grade model readiness remain incomplete. |
| Readiness verdict | `NO_GO` | Consolidated evidence published in `docs/audits/readiness/2026-08-21/MODEL_READINESS_VERDICT_2026-08-21.md` and `docs/audits/readiness/2026-08-21/readiness_verdict.json`. |
| Azure/ADO discovery | Complete | Dedicated resource boundaries, reusable-vs-isolated decisions, target subscription/project/repository, and non-destructive constraints were audited before provisioning. |
| Deployment | Complete | Dedicated FC1 stack provisioned; corrected application deployed; no shared resource changed or deleted. |
| Post-deployment verification | Complete | Two functions indexed; authenticated endpoints, 15-cell invariant, telemetry, RBAC, security posture, tags, and containment passed. |
| Azure DevOps CI/CD | CI + CD + verify + rollback proven in hosted run | Pipeline 12 (`nfl-gbsv-ci`) hosted run **3157** (build `20261003.2`, SHA `51e6823`) completed `succeeded` 2026-10-03: Validate (ruff, strict mypy, tests + coverage, Bicep compile, package), Deploy Non-Production (`azd provision and deploy` to function `azfnw4mvyt43ca5us` in `nfl_gbsv_v1.26_az_rg`), Verify Non-Production Deployment (authenticated endpoint checks), and Rollback Gate (skipped — healthy). No MLB/NBA/NCAAF pipeline or resource was touched. Prior hosted evidence: run 1571 (`8aef270`), run 2435 (`a0907bf`). |
| VS Code local/AZDO/Azure boundaries | Complete | F5 task chain pins `.venv`, Functions Core Tools 4.11.0, and Azurite 3.36.0; clean host startup, debug port, both endpoints, 15 unique cells, scoped cleanup, Azure DevOps pipeline/policy, azd target, and deployed RG inventory verified. |
| nflverse schedule foundation | Complete locally | Public commit `3f376514919d24fa00430b0160f44d9cf1134435` produced 272 canonical 2026 games, eight neutral-site observations, exact-byte SHA-256 evidence, strict schema validation, Eastern-to-UTC conversion, and schedule-odds quarantine. No Azure mutation or commercial quota was used. |

## Failures and recovery

- Deterministic compressed storage initially used an unsupported convenience API; changed to the lower-level file API that accepts a fixed modification time.
- Initial type/lint/coverage failures were corrected and validated.
- A 101-character test line was wrapped; the final all-gates rerun passed.

## Blocker resolution

Configure provider keys locally in ignored `.env` or process environment; never place key values in chat. Then run authenticated low-cost capability probes and persist actual responses before asserting any book/cell availability.
