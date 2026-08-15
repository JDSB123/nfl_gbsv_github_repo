# Azure Functions Code Generation and Deployment Status

Updated: 2026-08-14 UTC

| Phase | Status | Evidence |
| --- | --- | --- |
| Governing instructions | Complete | `START_HERE.md` and `AGENTS.md` read completely. |
| Local environment audit | Complete | Host, runtimes, Docker, Git, Azure/ADO tools and isolated auth contexts recorded in `docs/audits/LOCAL_ENVIRONMENT_AUDIT.md`. |
| Git/environment skeleton | Complete | Git initialized on `main`; workspace Python 3.12 `.venv`; `uv.lock`; `.env` and `.venv` ignored. |
| Secret scan | Complete | Repository-local non-value-printing scan: zero findings. |
| Provider documentation | Complete for initial sources | Current official provider evidence and source gaps recorded under `docs/provider_research`. |
| Live provider probes | Partial authenticated evidence | The Odds API zero-credit health/current-event probe returned HTTP 200 with 272 preserved NFL event records and quota-header names. Bookmaker 15-cell coverage and historical entitlement remain `UNKNOWN`. Virtual Crossing is configured but not yet probed. |
| Canonical domain/invariant | Complete foundation | Typed UTC records, all 32 NFL franchises, deterministic event IDs, and exactly 15 cells per game. |
| Odds ingestion/replay | Complete foundation | Current adapter, immutable content-addressed raw store, direct-quote normalization, team-total split, replay and malformed-side tests. |
| Weather ingestion | Complete foundation | UTC Timeline adapter and raw persistence; live/historical entitlement probe blocked. |
| Coverage and pricing | Complete foundation | Explicit 15-cell coverage rows, American/decimal conversion and proportional margin-free utility. |
| Local validation | Passing | 31 tests; 95.58% coverage; Ruff, strict static typing, secret scan, Bicep compile, clean Functions host startup, and live local endpoints pass. |
| Functions application | Generated; locally validated | Python v2 function app exposes function-authenticated health and exact 15-cell scope endpoints. |
| Azure infrastructure | Validated | Authoritative Azure validation workflow complete; Bicep compile, policy review, read-only preview, package, RBAC review, and proof pass. |
| Historical/model/live pipeline | Not started | Requires genuine provider history; no synthetic production outputs will be substituted. |
| Azure/ADO discovery | Deferred | Authentication audited; discovery starts only after local data/provider gates. |
| Deployment | Complete | Dedicated FC1 stack provisioned; corrected application deployed; no shared resource changed or deleted. |
| Post-deployment verification | Complete | Two functions indexed; authenticated endpoints, 15-cell invariant, telemetry, RBAC, security posture, tags, and containment passed. |
| Azure DevOps CI | Complete | Pipeline 12 (`nfl-gbsv-ci`) hosted run 1571 passed against commit `8aef270`; all 17 timeline tasks succeeded. Blocking automatic build policy 10 is enabled for the exact `main` branch scope. |
| VS Code local/AZDO/Azure boundaries | Complete | F5 task chain pins `.venv`, Functions Core Tools 4.11.0, and Azurite 3.36.0; clean host startup, debug port, both endpoints, 15 unique cells, scoped cleanup, Azure DevOps pipeline/policy, azd target, and deployed RG inventory verified. |

## Failures and recovery

- Deterministic compressed storage initially used an unsupported convenience API; changed to the lower-level file API that accepts a fixed modification time.
- Initial type/lint/coverage failures were corrected and validated.
- A 101-character test line was wrapped; the final all-gates rerun passed.

## Blocker resolution

Configure provider keys locally in ignored `.env` or process environment; never place key values in chat. Then run authenticated low-cost capability probes and persist actual responses before asserting any book/cell availability.
