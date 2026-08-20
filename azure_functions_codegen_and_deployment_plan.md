# Azure Functions Code Generation and Deployment Plan

Updated: 2026-08-14 UTC

## Immutable scope

NFL only. Every game output contains exactly 15 states: `1Q`, `1H`, and `FG` crossed with spread, total, moneyline, away team total, and home team total. Missing quoted markets are `UNAVAILABLE` with provenance and reason. Provider quotes are never fabricated or algebraically substituted.

## Execution phases

1. Bootstrap: audit local tools/authentication, initialize Git, create a Python 3.14 `uv` environment and package skeleton, scan for secrets, and establish lint/type/test gates.
2. Provider evidence: safely probe only configured providers, preserve sanitized response evidence, and verify capability claims against current official documentation and actual responses.
3. Canonical domain: implement typed UTC-aware game/provider/odds/availability models, canonical NFL identities, and the 15-cell invariant.
4. Ingestion and storage: implement provider adapters, immutable content-addressed raw persistence, normalization, deduplication, and replay tests.
5. Historical and live paths: coverage reports, point-in-time datasets, leakage checks, baselines, and complete 15-cell exports.
6. Azure/ADO: after local gates pass, discover existing resources without mutation, then prepare isolated non-production IaC using managed identity, Key Vault, monitoring, and Flex Consumption if Azure Functions is selected.
7. Continuous integration: register a secretless Azure DevOps YAML pipeline that restores the locked environment, runs every local quality gate, compiles Bicep, validates the Function package, publishes auditable results, and protects `main` with required automatic build validation.
8. VS Code orchestration: commit reviewed workspace metadata that pins Python to `.venv` and Functions Core Tools to a repository-local exact version, supports local F5 debugging on port 7072, exposes the same quality gates as CI, and preserves `azd`/Bicep as the only infrastructure deployment workflow.

## Validation gates

- Python 3.14 environment reproducible from lockfile.
- Ruff, mypy, and pytest pass; coverage target at least 80%.
- No secret values logged or committed.
- UTC-awareness and point-in-time rules tested.
- Exactly 15 unique output cells per game, including explicit unavailable states.
- Provider capabilities supported by dated official documentation and/or actual sanitized responses.
- No Azure/ADO provisioning or mutation before local gates and discovery.
- Every pull request targeting `main` must pass the registered CI pipeline before completion.
- VS Code local execution must not resolve the globally installed preview Functions Core Tools or add external Python analysis paths.
- VS Code metadata must not contain secrets, Azure credentials, or an alternate one-click infrastructure mutation path.
