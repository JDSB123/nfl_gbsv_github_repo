# AGENTS.md — GBSV NFL Agent Operating Rules

Read `START_HERE.md` first. Its requirements are authoritative.

## Source of truth
GitHub: `https://github.com/JDSB123/nfl_gbsv_github_repo` (owner-directed migration, 2026-11-28).
It holds the full history imported from Azure DevOps (`gbsv-dashboard/nfl_gbsv_AZDO`, main @
`159ecc6`). CI runs in GitHub Actions (`.github/workflows/ci.yml`) and deploys go through
`.github/workflows/deploy.yml` (Entra OIDC, app `gh-nfl-gbsv-deploy`). The Azure DevOps pipeline
`nfl-gbsv-ci` (definition 12) is disabled and the AZDO repo is frozen at `159ecc6`: do not commit
to it and never re-enable that pipeline while GitHub deploys are on. Kill switch for GitHub
deploys: repository variable `NFL_DEPLOY_ENABLED=false`. See
`docs/runbooks/GITHUB_ACTIONS_CUTOVER.md`.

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
