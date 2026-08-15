# Local Environment Audit

Audit timestamp: 2026-08-14T20:57:18Z  
Repository: `C:\Users\JB\dev_local_jb\nfl_gbsv_local`

> Historical bootstrap snapshot. Azure deployment and Azure DevOps setup were completed
> after this audit; current evidence is recorded in the deployment and boundary audits.
> A formerly considered supplemental-provider variable was removed on 2026-08-15 after
> that provider was excluded from the source strategy.

## Host and repository

- OS: Microsoft Windows 11 Business, 64-bit, version 10.0.26200, build 26200.
- Bootstrap SHA-256: `2C5653220987BD3B128465BB3E7F0D31F9C86873684F2C28DD6F617EAE33AFA4`.
- Git: 2.54.0.windows.1.
- Repository initialized locally on branch `main`; no remote was added and no commit/push was performed.
- Global Git `user.name` and `user.email`: not configured, so automated commits are intentionally deferred.
- `.env` and `.venv` are confirmed ignored by `git check-ignore`.
- The bootstrap archive remains intact. No existing data or cloud resources were deleted or modified.

## Runtime and tooling

| Tool | Result |
| --- | --- |
| Python | 3.12.10, 3.13.13, and 3.14 installed; project uses workspace-local Python 3.12.10 |
| uv | 0.11.24 |
| pip | 26.1.1 (global 3.13 installation; not used for project mutation) |
| Poetry | Not installed |
| Node.js / npm | 24.15.0 / 11.12.1 |
| Docker | Client/server 29.6.2; Docker Desktop responsive |
| Azure CLI | 2.86.0 |
| Azure Developer CLI | Installed |
| Azure Functions Core Tools | Installed |
| Azure DevOps CLI extension | 1.0.3 |
| Ruff / mypy / pytest | Locked in `uv.lock` and executed from `.venv` |
| gitleaks / trufflehog / git-secrets | Not installed; repository-local non-value-printing scanner used |

## Authentication state

Azure CLI is authenticated with a user identity. The default subscription is enabled:

- Subscription name: Azure Green Bier Capital
- Subscription ID: `3a1a4a94-45a5-4f7c-8ada-97978221052c`
- Tenant: Green Bier Capital
- Tenant ID: `18ee0910-417d-4a81-a3f5-7945bdbd5a78`

The VS Code Azure extensions are independently authenticated to the same tenant and subscription. Azure CLI and VS Code extension authentication contexts are isolated even though they are currently aligned.

No Azure resource inventory, provisioning, role assignment, deployment, or resource mutation was performed in this bootstrap phase.

## Configuration names only

No secret values were displayed or written to this report.

| Variable name | Process/user environment | Local `.env` |
| --- | --- | --- |
| `AZURE_SUBSCRIPTION_ID` | Configured | Empty |
| `AZURE_TENANT_ID` | Configured | Empty |
| `XAI_API_KEY` | Configured | Empty |
| `THE_ODDS_API_KEY` | Not detected | Empty |
| `VIRTUAL_CROSSING_API_KEY` | Not detected | Empty |
| `ACTION_NETWORK_USERNAME` | Not detected | Empty |
| `AZURE_DEVOPS_ORG_URL` | Not detected in process | Configured to the non-secret bootstrap URL |
| `AZURE_DEVOPS_PROJECT` | Not detected | Empty |

The project settings read process environment before `.env`. Blank provider entries are treated as not configured.

## Secret scan

Command: `uv run python scripts/secret_scan.py`

- Result: `secret_scan_findings=0`.
- The scanner excludes `.env`, `.git`, `.venv`, caches, the bootstrap archive, and lockfile; it reports only file path and rule name, never matched content.
- This is an initial pattern scan, not proof that Git history is clean. There is no pre-existing history yet.

## Quality evidence

Commands executed:

- `uv sync --all-groups`
- `uv run gbsv-nfl doctor`
- `uv run ruff check .`
- `uv run mypy`
- `uv run pytest`
- `uv run python scripts/secret_scan.py`

Results:

- Ruff: all checks passed.
- mypy strict mode: no issues in 14 source files.
- pytest: 21 passed.
- Coverage: 95.09%, exceeding the 80% gate.
- Doctor: confirms NFL scope and exactly 15 expected cells; Odds API and Virtual Crossing are not configured.

## Immediate blockers

1. A live The Odds API capability probe cannot run because `THE_ODDS_API_KEY` is not configured in the process or local `.env`.
2. A live Virtual Crossing probe cannot run because `VIRTUAL_CROSSING_API_KEY` is not configured.
3. Sportsbook/book-specific NFL availability and subscription-specific historical access therefore remain `UNKNOWN`; documentation alone is not treated as current availability evidence.
4. Git commits are deferred because repository/global Git identity is not configured.
