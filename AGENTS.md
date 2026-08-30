# AGENTS.md — GBSV NFL Agent Operating Rules

Read `START_HERE.md` first. Its requirements are authoritative.

## Source of truth
Azure DevOps Git only: `https://dev.azure.com/greenbiercapital/gbsv-dashboard/_git/nfl_gbsv_AZDO`.
There is no GitHub repository for this product. Do not create a GitHub remote, Actions workflow, or mirror.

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
