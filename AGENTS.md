# AGENTS.md — GBSV NFL Agent Operating Rules

Read `START_HERE.md` first. Its requirements are authoritative.

## Source of truth
Migrating to GitHub (owner-directed, 2026-11-28): `https://github.com/JDSB123/nfl_gbsv_github_repo`
holds the full history imported from Azure DevOps (`gbsv-dashboard/nfl_gbsv_AZDO`, main @ `159ecc6`)
and is where new work happens. CI runs in GitHub Actions (`.github/workflows/ci.yml`).
Until the cutover in `docs/runbooks/GITHUB_ACTIONS_CUTOVER.md` is complete, the Azure DevOps
pipeline `nfl-gbsv-ci` remains the live deployer and `.github/workflows/deploy.yml` stays off
(`NFL_DEPLOY_ENABLED` unset). Never deploy from both systems at once, and do not commit the same
change to both repositories.

## Scope invariant
NFL only unless explicitly expanded.

Segments:
- `1Q`
- `1H`
- `FG`

Markets per segment:
- spread
- total
- moneyline
- away_team_total
- home_team_total

Exactly **15 segment-market cells per game**.

## Highest-priority prohibitions
- No fabricated production data.
- No secret values committed or printed.
- No naive timezone joins.
- No post-event leakage into pre-event predictions.
- No silently stale odds.
- No treating derived team totals as sportsbook quotes.
- No random final train/test split.
- No cloud deletion or shared-infrastructure mutation without explicit authorization.
- No mixing with `mlb-gbsv-v1`, `gbsv-dashboard`, or NBA Azure resources.
- No unsupported claims that a feed, market, model, or deployment works without executable evidence.

## Work style
Prefer doing and testing over writing speculative plans.

Keep implementation reversible.
Use ADRs for material architecture decisions.
Commit logical units with clear messages if Git identity is configured.
Do not push to remote unless the user has authorized/expected that workflow.

## Required proof
Every major phase should leave:
- tests,
- machine-readable outputs,
- concise markdown audit/report,
- reproducible command.

## Current-vs-legacy
Anything in `legacy/` is untrusted reference material.

## Provider keys
Read only from environment/configuration secret stores.
Never paste keys into source, docs, tests, fixtures, logs, or issue descriptions.

## Data quality
Missingness is data.
Provider disagreement is data.
Freshness is data.
Do not "clean" either away without preserving original observations.
