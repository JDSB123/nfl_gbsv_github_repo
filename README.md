# GBSV NFL

Point-in-time-safe foundation for the GBSV NFL betting research, modeling, and
live-decision platform.

## Scope

Exactly:

- 3 segments: 1Q, 1H, Full Game
- 5 markets in each segment: Spread, Total, Money line, Away Team Total, Home Team Total
- 15 segment-market cells per game

## Current architecture

- **Score model (stats-only):** `gbsv_nfl.models.stats_ensemble` combines 538-style Elo,
  ridge Massey and Poisson attack/defense components (plus the QB adjustment in
  `stats_qb_adjust` and the joint/Platt coefficients in `stats_joint`/`stats_joint_coefs`).
  Market lines and odds are never model inputs; the market is attached afterwards only
  for comparison (edge, cover/over probabilities).
- **Market-signals layer:** `gbsv_nfl.features.market_signals` derives line movement,
  reverse line movement, steam, sharp-vs-square gaps, key-number crossings and juice shifts
  from stored odds snapshots (point-in-time safe, no extra provider calls). Gated by
  `market_signals_enabled` via `gbsv_nfl.features.registry`.
- **Segments:** FG, 1H and 1Q. `pipeline/board_preview.py` builds the FG preview row and
  `pipeline/board_preview_segments.py` scales the ensemble's FG points to segment means and
  prices spread/total/moneyline/team totals per segment by seeded Monte Carlo.
- **Fire ratings:** one canonical rating per market in `preview.fire_ratings` (and each
  `preview.segments.{1H,1Q}.fire_ratings`), from `pipeline/board_fire.py`: `rating` =
  `board_pricing.fire(edge)` for the projected side, plus a `status` flag
  (`OFFICIAL_ELIGIBLE` / `RESEARCH_ONLY` / `UNRATED`) from `fire_eligibility.fire_gate`.
  The older flat `*fire_rating` / `research_*fire_rating` fields are deprecated
  (see `docs/data_contracts/MODEL_OUTPUTS.md`).
- **Player statistics:** play-by-play efficiency, QB performance, depth charts, snap
  shares and injuries feed game/segment predictions. The default board does not produce
  individual player-prop forecasts. Existing `gbsv_nfl.props` research modules and their
  historical data remain available for explicit manual research; prop-market capture is
  disabled by default.
- **Serving:** `function_app.py` (Azure Functions). The board is published to blob
  `predictions/latest.json` and served by the anonymous `GET /api/nfl` route; timers and
  `POST /api/pipeline/trigger` refresh it. The trigger queues full runs
  (`pipeline-requests/v1/` in blob, 202 + `request_id`) for `model_pipeline_timer`,
  which runs them at the next quiet 15-min tick; poll `GET /api/pipeline/request?id=`.
  `board_only=true` and `sync=true` still run inline (HTTP-bound, ~60 min drain limit).

## Local setup

1. Use Python 3.14.
2. Run `pwsh -NoProfile -File scripts/bootstrap_local.ps1`. This restores the frozen
   Python environment and the exact repository-local Functions Core Tools version.
3. Copy `.env.example` to ignored `.env` and configure keys locally.
4. Run `uv run gbsv-nfl doctor`.
5. Run the validation commands below.

Never paste secrets into prompts or commit `.env`.

## Schedule ingestion

Run `uv run gbsv-nfl ingest schedule --season 2026` to ingest the public nflverse
schedule. The command resolves the latest schedule commit first, downloads through an
immutable commit URL, stores exact compressed source bytes and commit metadata under the
ignored data directory, verifies the exact schema, and converts the documented Eastern
kickoff time to UTC.

Schedule odds are retained only as explicitly sourced historical close-time market anchors;
direct pick pricing always uses stored, timestamped two-sided sportsbook observations. Active
2025–2026 venues, including international sites, are canonicalized with coordinates, IANA
timezones, source URLs, and retrieval timestamps. See the
[schedule data contract](docs/data_contracts/NFLVERSE_SCHEDULE_INGESTION.md) and
[verification audit](docs/audits/NFLVERSE_SCHEDULE_INGESTION_AUDIT.md).

## Validation

- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run python scripts/secret_scan.py`

The root Azure DevOps pipeline in [azure-pipelines.yml](azure-pipelines.yml)
(ADO pipeline `nfl-gbsv-ci`, also the `main` PR build policy) provides both CI and
code deployment to the dedicated **live NFL production** stack. CI reuses
[.pipelines/templates/ci-steps.yml](.pipelines/templates/ci-steps.yml).
[.pipelines/nfl-gbsv-deploy.yml](.pipelines/nfl-gbsv-deploy.yml) is a manual-only
infrastructure pipeline and is not registered.

The pipeline enforces a measured 78% combined line/branch coverage floor, audits
the frozen runtime dependency export, compiles Bicep, and packages the validated
source with a release manifest.
It publishes test/coverage/audit/infra artifacts. On `main`, the deployment stage
downloads that same package and runs `azd deploy api --from-package` through
[scripts/ado/deploy_production.sh](scripts/ado/deploy_production.sh), with deployment
guarded by:

- an Azure service connection in variable `azureServiceConnection`;
- the exclusive lock on the existing Azure DevOps environment `nfl-gbsv-dev`
  (its historical name refers to the live production stack);
- branch condition `refs/heads/main` and variable gate `runDeploy=true`.

After deployment, the pipeline explicitly rebuilds and publishes the board from
stored odds with zero paid capture. It then verifies the bundled source revision
and file hashes, the board's matching release provenance, the exact 15-cell scope,
and fresh usable predictions/quoted odds through
[scripts/ado/verify_postdeploy.sh](scripts/ado/verify_postdeploy.sh). If deployment
or verification fails, `Rollback Gate` is raised as a manual approval stage before
any rollback action.

## VS Code workflow and boundaries

- **Local:** use **Run and Debug > Attach to Python Functions** or press F5. The
  pre-launch task restores locked tools and starts the host on port 7072. VS Code is
  pinned to `.venv` and `.tools/functions-core-tools`; it does not use the globally
  installed preview Functions Core Tools. The ignored `.azurite` directory provides
  repository-local development storage and is started before the Functions host. The
  post-debug task stops only processes whose ancestry is scoped to this repository.
- **Azure DevOps:** use pull requests into protected `main`. `azure-pipelines.yml`
  is the authoritative CI/CD entrypoint.
- **Azure:** use only the reviewed `azd`/Bicep commands below, with the selected
  `nfl-gbsv-v126-dev` environment targeting `nfl_gbsv_v1.26_az_rg`. Do not use the
  Azure Functions extension's direct Publish command for infrastructure changes.

The ignored `local.settings.json`, `.env`, `.azure`, `.venv`, and installed `.tools`
payload remain machine-local. Only tool manifests and VS Code workflow metadata are
tracked.

## Azure Functions deployment

The repeatable deployment uses the [deployment manifest](azure.yaml) and subscription-scope
Bicep under [infra](infra). It targets only:

- Subscription: Azure Green Bier Capital
- Region: Central US
- Environment: `nfl-gbsv-v126-dev`
- Resource group: `nfl_gbsv_v1.26_az_rg`
- Hosting: Linux Flex Consumption `FC1`, Python 3.14

The registered Azure DevOps `nfl-gbsv-ci` pipeline is the authoritative
production **code-only** release path. On merged `main`, it validates the
source, verifies the immutable package, and executes `azd deploy api
--from-package` with `AZD_SKIP_PROVISION=true`. PR validation never
deploys. The pipeline then checks release identity and stored-odds freshness
and enters its rollback decision gate on deployment or verification failure.

Infrastructure changes are **separate and opt-in**. An operator may use
`azd env select nfl-gbsv-v126-dev`, `azd provision --preview --no-prompt`,
and `azd provision --no-prompt` after reviewing the infrastructure changes.
Do not provision from the current `infra/resources.bicep` until its app-settings
circular reference has been repaired without replacing live settings.
See [the deployment runbook](docs/runbooks/DEPLOYMENT.md).

Routes below reflect the Function App's registered triggers and
`host.json`'s empty HTTP route prefix. Protected routes require a Function
key in the `x-functions-key` header; do not print or commit keys. Public
read-only routes are anonymous.

- Protected health: `https://azfnw4mvyt43ca5us.azurewebsites.net/api/health`
- Protected immutable scope: `https://azfnw4mvyt43ca5us.azurewebsites.net/api/scope`
- Protected predictions: `https://azfnw4mvyt43ca5us.azurewebsites.net/api/predictions`
- Protected single-game prediction: `https://azfnw4mvyt43ca5us.azurewebsites.net/predict?game_id=<game_id>`
- Protected paid odds capture (POST): `https://azfnw4mvyt43ca5us.azurewebsites.net/fetch/nfl?season=2026&capture_limit=1`
- Protected research pick card: `https://azfnw4mvyt43ca5us.azurewebsites.net/picks/today?season=2026&lookahead_hours=24`
- Public stored board (GET): `https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl`
- Public picks (GET): `https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl/picks`
- Public dashboard alias (GET/POST; no paid capture):
  `https://www.greenbiersportventures.com/api/nfl/fetch?season=2026&lookahead_hours=120`

Provider settings are configured in Azure via Key Vault references (no secret
values in source control). Authenticated health reports both providers as
`configured`; bookmaker-level availability and full 15-cell completeness must
still be proven from captured responses and coverage artifacts. See
[docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md](docs/audits/AZURE_DEPLOYMENT_VERIFICATION.md)
for deployed inventory and verification evidence.

The project currently enforces exactly 15 segment-market states per game,
immutable content-addressed raw payloads, UTC persisted timestamps, direct quotes
only, and explicit unavailability provenance. Current bookmaker availability is
not asserted until authenticated provider responses are captured.

The pick-card may emit research `LEAN` rows, but staking is always `PASS`. The legacy
`GBSV_NFL_UNLOCK_STAKING=true` request is recorded as
`REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE`; a configuration flag cannot bypass model
promotion, same-book CLV, book completeness, sizing, exposure, or kill-switch evidence.

`/fetch/nfl` returns versioned schema `nfl-fetch-v2`, board-capture evidence, strict readiness,
top-level pick fields, and nested `nfl-pick-card-v2`. If one or more target families fail
promotion, it returns HTTP 200 with `ready=false`, `serving_status=DEGRADED_RESEARCH_ONLY`,
explicit blockers, all 15 cell rows, and only research leans. Public `/api/nfl/fetch` is a
read-only GET/POST dashboard alias for the stored pick card; it never performs paid capture. Paid refresh
remains authenticated at `/fetch/nfl` only.

The weekly pipeline emits exactly 15 prediction targets per game: moneyline classifiers plus
continuous score/margin models for spread, total, away team total, and home team total in each
of 1Q, 1H, and FG. Each non-moneyline model is priced at the current direct sportsbook line;
team totals are never derived from game spread/total quotes.

## No silent failures, assumptions, or fallbacks

Every stage either produces a value with provenance or reports exactly why it could not.
See [docs/audits/NO_SILENT_FAILURES_2026-09-21.md](docs/audits/NO_SILENT_FAILURES_2026-09-21.md).

- `gbsv-nfl pipeline weekly-dry-run` aborts (exit 2) on any provider ingestion error unless
  `--continue-on-ingestion-error` is passed, in which case the error is echoed to stderr and
  recorded. It always writes `data/pipeline/<date>/pipeline_run.json` with `ingestion_errors`,
  `ingestion_skips`, `source_gaps`, `fold_skips_by_target`, and `dataset_row_count`.
- Pick cards never widen the requested lookahead window and never invent a market baseline.
  Each cell needs a two-sided, pre-kickoff, non-live bookmaker quote at the model's line
  (`market_probability_method=consensus_no_vig`, `market_book_count`, `market_books`,
  `market_quote_asof_utc`); otherwise the cell is `DATA_QUALITY_BLOCK` with a specific
  `blocked_reason`, and the payload's `blocked_reasons` histogram, `candidate_window`, and
  `quote_window` explain the result.
- Strict readiness evaluates an explicit quote window, a maximum prediction-manifest age,
  ingestion/source gaps, artifact structure, and independent promotion for all 15 target
  families. It never guesses a quote date.
- Weather features use only Virtual Crossing forecasts whose ingestion timestamp existed by the
  row's as-of timestamp. Untimestamped schedule weather is not substituted.
- Period labels require explicit PBP `quarter_end` markers; last-play and full-game-score
  substitution are prohibited.
- Signed CLV is available only from two complete, same-book, two-sided pre-kickoff snapshots at
  the same line. Cross-book average price movement and changed-line equivalence are not called CLV.
- Spread lines are always labelled by convention: nflverse `spread_line` is the expected home
  margin (`spread_line_convention=nflverse_home_margin`); model/CLV/pick spreads use the
  sportsbook home handicap (`line_convention=home_handicap`, negative when home is favoured).

See `START_HERE.md`, `AGENTS.md`, and `docs/ROADMAP.md` for governing constraints
and delivery status.
