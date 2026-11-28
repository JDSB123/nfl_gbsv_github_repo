# GBSV NFL — START HERE

You are the primary coding agent for a production-grade NFL betting research, modeling, live-odds, and decision-support platform.

This repository starts from a clean architecture. Legacy scripts may be supplied later only as reference material. Do not assume legacy code is correct, current, safe, canonical, leakage-free, or production-ready.

## 0. Mission

Build an auditable, reproducible, point-in-time-correct NFL analytics platform that supports:

### Segments
1. First Quarter (`1Q`)
2. First Half (`1H`)
3. Full Game (`FG`)

### Markets within EACH segment
1. Spread
2. Total
3. Moneyline
4. Away Team Total
5. Home Team Total

**Hard invariant: 3 segments × 5 markets = exactly 15 market/segment decision cells per NFL game.**

Do not invent additional markets. Do not silently omit unsupported markets. If a provider does not offer a requested segment/market combination, represent it explicitly as unavailable with provenance and reason.

The system must support:
- historical research/backtesting,
- current/live odds ingestion,
- line movement,
- market consensus,
- point-in-time features,
- team/player/injury/weather/context features,
- sharp-vs-square/public-market supplementation where legitimately available,
- probabilistic modeling,
- fair-price estimation,
- edge/EV calculation,
- confidence/uncertainty,
- closing-line-value tracking,
- exportable CSV,
- interactive HTML dashboard/API-ready outputs,
- local development first,
- then Azure + Azure DevOps deployment.

## 1. Non-negotiable rules

### 1.1 No fake data
Never use simulated, fabricated, placeholder, assumed, defaulted, synthetic, or silently imputed sportsbook lines, scores, injuries, weather, public percentages, or model inputs in production paths.

If a required source cannot be reached:
- mark the source/feed unavailable,
- preserve the error,
- continue only where logically safe,
- make missingness explicit,
- never fabricate a replacement.

Synthetic data is allowed only inside isolated unit tests and must be clearly labeled test-only.

### 1.2 UTC first
All persisted event and observation timestamps must be UTC-aware.

Every external observation should preserve, when available:
- provider timestamp,
- provider event ID,
- provider bookmaker/source ID,
- ingestion timestamp,
- normalized UTC timestamp,
- original timezone/string,
- source/provider name,
- raw payload reference/hash.

Do not join games using naive local dates.

### 1.3 Canonical identity before modeling
Create canonical IDs and mapping tables for:
- league,
- season,
- week,
- game/event,
- franchise/team,
- venue,
- bookmaker,
- market,
- segment,
- provider event ID.

A canonical game must not depend on one provider's identifier.

Never merge records merely because team-name strings and dates look similar.

### 1.4 Point-in-time correctness
Every feature used for a prediction at timestamp T must be derivable exclusively from information that existed at or before T.

No post-game stats, closing lines, final injury status published after T, future depth charts, or future weather observations may leak into training rows.

Build automated leakage tests.

### 1.5 Raw data is immutable
Persist raw provider responses before normalization when licensing/terms allow.

Pipeline layers:
1. `raw`
2. `bronze` / parsed provider records
3. `silver` / canonical normalized records
4. `gold` / point-in-time features, labels, model-ready datasets
5. `predictions`
6. `evaluation`

Never overwrite historical raw observations to "fix" normalization. Correct transformation code and replay.

### 1.6 Evidence over claims
Do not report a phase complete without executable evidence:
- command run,
- tests passed,
- row counts,
- timestamps,
- schemas,
- sample records,
- API response status,
- reconciliation stats,
- artifact path.

### 1.7 Secrets
Never commit secrets.

Use:
- `.env` for local development,
- Azure Key Vault for cloud,
- managed identity / workload identity federation where possible.

Never print full secret values in logs.

If secrets are found in existing source files or Git history, flag them as exposed and recommend rotation.

## 2. Known data/provider context

Primary commercial odds source:
- The Odds API Premium

Weather source available:
- Virtual Crossing

Potential supplemental sources to investigate and document:
- Action Network / Action Labs, subject to legitimate access and terms
- Grok/xAI API for unstructured information extraction or sentiment/news workflows only where defensible
- open NFL statistics/play-by-play sources
- official NFL sources where permitted
- weather alternatives for validation
- sportsbook/market consensus sources where permitted
- injury/roster/depth-chart sources
- live score/play-by-play sources
- public/sharp betting split sources

Do NOT assume any provider offers every 1Q/1H/FG team-total or moneyline market. Build a provider capability matrix empirically from documentation and actual responses.

## 3. First action: environment and repository audit

Before writing application architecture, inspect the local environment.

Run and record, where available:
- OS/version
- current directory
- Git version/config
- Python version(s)
- `uv` / `pip` / `poetry` availability
- Node.js/npm if dashboard needs it
- Docker version/status
- Azure CLI version and current login context
- Azure DevOps CLI extension availability
- authenticated Azure tenant/subscription
- existing `.git` state
- existing files
- existing environment variables by NAME ONLY, never values
- VS Code workspace configuration

Create:
`docs/audits/LOCAL_ENVIRONMENT_AUDIT.md`

Do not make destructive changes.

## 4. Azure / ADO discovery before provisioning

The known environment includes an Azure subscription and a `greenbiercapital` Azure DevOps organization. Existing GBSV infrastructure may be reusable.

Before creating any cloud resource:
1. inspect current subscription/account context;
2. inventory relevant GBSV resource groups;
3. inventory Container Registries;
4. inventory Key Vaults;
5. inventory Storage Accounts;
6. inventory Container Apps/environments/jobs;
7. inventory Application Insights / Log Analytics;
8. inventory Azure ML resources if relevant;
9. inventory Azure DevOps organizations/projects/repos/pipelines/service connections visible to the logged-in user;
10. identify reusable resources vs resources that should remain isolated.

Write:
`docs/audits/AZURE_ADO_DISCOVERY.md`

Never delete or repurpose existing production resources without explicit user authorization.

Prefer a dedicated NFL resource grouping/naming scheme rather than mixing with unrelated applications.

## 5. Repository architecture

Use a structure close to:

```text
.
├─ AGENTS.md
├─ START_HERE.md
├─ README.md
├─ .env.example
├─ .gitignore
├─ pyproject.toml
├─ Makefile
├─ docker/
├─ infra/
│  ├─ bicep/ or terraform/
│  └─ ado/
├─ config/
│  ├─ teams.yaml
│  ├─ venues.yaml
│  ├─ bookmakers.yaml
│  ├─ markets.yaml
│  └─ providers.yaml
├─ data/
│  └─ .gitkeep
├─ docs/
│  ├─ architecture/
│  ├─ audits/
│  ├─ data_contracts/
│  ├─ decisions/
│  ├─ provider_research/
│  └─ runbooks/
├─ src/gbsv_nfl/
│  ├─ cli.py
│  ├─ settings.py
│  ├─ logging.py
│  ├─ domain/
│  ├─ providers/
│  ├─ canonical/
│  ├─ ingestion/
│  ├─ storage/
│  ├─ features/
│  ├─ models/
│  ├─ pricing/
│  ├─ evaluation/
│  ├─ orchestration/
│  ├─ api/
│  └─ dashboard/
├─ tests/
│  ├─ unit/
│  ├─ integration/
│  ├─ contracts/
│  ├─ replay/
│  └─ leakage/
└─ scripts/
```

Python package/module names must be import-safe.

Prefer Python 3.14+ if the local environment and dependencies support it.

Use `pyproject.toml`. Prefer `uv` if available, otherwise use a conventional virtual environment with pip.

## 6. Domain schema

Design typed domain models.

### 6.1 Canonical game
Minimum fields:
- `game_id`
- `league`
- `season`
- `season_type`
- `week`
- `scheduled_start_utc`
- `home_team_id`
- `away_team_id`
- `venue_id`
- `status`
- `created_at_utc`
- `updated_at_utc`

### 6.2 Provider mapping
- `provider`
- `provider_event_id`
- `game_id`
- `first_seen_at_utc`
- `last_seen_at_utc`
- mapping confidence/method
- audit notes

### 6.3 Odds observation
Minimum:
- `observation_id`
- `game_id`
- `provider`
- `provider_event_id`
- `bookmaker`
- `segment` = one of `1Q`, `1H`, `FG`
- `market` = one of `spread`, `total`, `moneyline`, `away_team_total`, `home_team_total`
- `side`
- `line`
- `american_price`
- `decimal_price`
- `implied_probability_raw`
- `provider_timestamp_utc`
- `ingested_at_utc`
- `is_live`
- `raw_payload_ref`
- `source_quality_flags`

Representation must support both sides of a two-way market and detect malformed one-sided records.

### 6.4 Availability
For every canonical game × segment × market × provider/book:
- available / unavailable / unknown
- first seen
- last seen
- reason
- provider capability vs temporary absence

### 6.5 Game result / grading
Support grading for every one of the 15 cells including pushes/ties/voids when applicable.

Explicitly define settlement semantics.

## 7. Segment-market invariant

Define enums/constants only once.

```python
SEGMENTS = ("1Q", "1H", "FG")
MARKETS = (
    "spread",
    "total",
    "moneyline",
    "away_team_total",
    "home_team_total",
)
EXPECTED_CELLS_PER_GAME = 15
```

Create tests proving:
- exactly 3 segments,
- exactly 5 markets,
- exactly 15 expected cells,
- no duplicate cells,
- a requested output contains all 15 states even when some are `UNAVAILABLE`.

Do not infer a Q1 or 1H market from a full-game market.

Do not derive a team total by algebra from spread/total and pretend it is a quoted sportsbook team-total market. If a derived theoretical number is useful analytically, call it explicitly `derived_*`; never label it provider odds.

## 8. Provider-adapter architecture

Each provider adapter must implement a common interface, such as:
- `healthcheck()`
- `capabilities()`
- `list_events()`
- `fetch_odds()`
- `fetch_scores()` when supported
- `fetch_historical()` when supported/licensed
- `normalize_*()`

Provider-specific code must not leak through the rest of the system.

Create provider contract tests with saved sanitized fixtures.

### 8.1 The Odds API
Treat as primary market source.

Research CURRENT official documentation before implementation and document:
- NFL sport key(s)
- current odds endpoint(s)
- scores endpoint(s)
- historical endpoint availability under the current subscription
- supported markets
- supported bookmakers/regions
- market keys for Q1, 1H, full game, and team totals if available
- request-credit/quota behavior
- timestamps
- historical snapshot semantics
- live/in-play limitations
- rate limits
- Terms/licensing constraints

Do not guess market-key names.

Implement a live capability probe using the configured API key.

Write results to:
`docs/provider_research/THE_ODDS_API_CAPABILITY_MATRIX.md`

### 8.2 Virtual Crossing
Use for venue-specific weather.

Model:
- venue coordinates,
- roof type,
- timezone,
- kickoff time,
- forecast issuance/observation timestamp,
- temperature,
- wind,
- gusts,
- precipitation,
- humidity,
- pressure if useful,
- conditions.

For domes/closed roofs, represent weather relevance explicitly rather than dropping provenance.

Prevent future-weather leakage in historical training.

### 8.3 Supplemental source research
Create:
`docs/provider_research/SOURCE_GAP_ANALYSIS.md`

For every candidate source include:
- data type,
- historical depth,
- real-time latency,
- NFL coverage,
- segment/market coverage,
- price,
- authentication,
- licensing/TOS considerations,
- API vs scrape vs downloadable dataset,
- canonicalization difficulty,
- timestamp quality,
- whether appropriate for training,
- whether appropriate for live production,
- unique value not already supplied by The Odds API.

Investigate current, legitimate options for:
- schedules/results/play-by-play,
- historical team/player statistics,
- EPA/success rate,
- injuries,
- rosters/depth charts,
- officials,
- venue/roof,
- live score,
- public betting percentages,
- sharp indicators,
- steam/reverse-line movement,
- market bet/ticket splits,
- weather,
- news.

Do not implement fragile scraping before documenting that it is legally/technically appropriate.

## 9. Recommended source classes

Prefer sources in this order:
1. official/licensed API or official downloadable data;
2. stable documented open-source dataset/package;
3. paid provider with explicit API/data rights;
4. scraping only after explicit review and as a replaceable adapter.

For open historical NFL data, evaluate actively maintained play-by-play/statistical projects and datasets rather than assuming old packages still work.

All current source claims must be verified from current documentation.

## 10. Raw storage and provenance

Local development may use:
- raw JSON/JSONL compressed files,
- Parquet,
- DuckDB for analytics.

Production should support Azure Blob Storage / ADLS-compatible layout.

Suggested partitioning:

```text
raw/provider=<provider>/date=<YYYY-MM-DD>/...
silver/entity=<entity>/season=<season>/...
gold/dataset=<name>/as_of_date=<YYYY-MM-DD>/...
predictions/model=<version>/prediction_date=<YYYY-MM-DD>/...
```

Every transformed record must be traceable to raw observations.

Use content hashes or stable raw-object references.

## 11. Canonicalization

Create canonical lookup tables for all 32 NFL teams including:
- current abbreviation,
- common aliases,
- historical aliases if needed,
- franchise identity,
- city/name,
- provider-specific IDs/names.

Handle relocations/name changes explicitly for historical work.

Create venue mapping:
- coordinates,
- timezone,
- indoor/outdoor/retractable roof,
- team,
- historical naming aliases.

### Event matching
Match in tiers:
1. exact persisted provider mapping;
2. exact home+away canonical teams plus kickoff-time tolerance;
3. carefully audited fallback;
4. unresolved quarantine.

Never auto-resolve ambiguous games silently.

Write unit tests for time-zone edge cases, international games, neutral sites, DST, rescheduled games, and postponed/cancelled games.

## 12. Odds normalization and pricing

Implement:
- American ↔ decimal odds conversion;
- raw implied probability;
- two-way overround/vig;
- no-vig probability methods (at minimum proportional; document alternatives);
- consensus price;
- median line;
- best available price;
- bookmaker dispersion;
- stale-book detection;
- line movement;
- opening/current/closing definitions;
- market snapshot as-of timestamp.

Never mix lines from different timestamps without making that fact explicit.

Never call the latest database row "closing" unless it satisfies a defined closing-line rule relative to kickoff.

## 13. Historical ingestion

Historical research must be reproducible.

For every season/game:
- canonical schedule/result;
- scoring by quarter/half/full game;
- market observations with timestamps where available;
- relevant pregame statistics with as-of semantics;
- injuries/context where historically timestamped;
- weather forecasts/observations with point-in-time caveat;
- label/grading.

Do not restrict training to 2022–2024 merely because legacy scripts did.

Determine empirically how far back trustworthy feature + odds coverage extends.

Create a coverage report by season:
- games,
- games with results,
- games with FG odds,
- games with 1H odds,
- games with 1Q odds,
- games with each team-total market,
- timestamp density,
- missingness,
- source changes.

## 14. Feature engineering

Feature families may include:
- market-implied probabilities,
- vig,
- consensus,
- opening-to-current movement,
- book dispersion,
- stale/fresh book counts,
- offense/defense efficiency,
- EPA/play,
- success rate,
- early-down efficiency,
- explosiveness,
- pace,
- neutral situation pass rate,
- red-zone performance,
- turnover/regression signals,
- special teams,
- quarterback,
- offensive line,
- injuries/availability,
- rest/travel,
- home/away,
- surface,
- weather,
- roof,
- coaching,
- opponent-adjusted metrics,
- schedule strength.

For 1Q and 1H, emphasize segment-relevant historical performance and avoid blindly reusing FG features.

For team totals, build team-scoring-distribution models rather than treating them as a trivial derivative of side/total predictions.

Feature definitions must live in documentation/code and carry:
- name,
- type,
- source,
- availability lag,
- lookback,
- point-in-time rule.

## 15. Modeling strategy

Do not start with a giant black-box model.

Establish baselines first.

For each segment/market cell, evaluate appropriate formulations:
- score/distribution modeling,
- regression,
- classification,
- calibrated probability models,
- gradient boosting,
- hierarchical/multitask approaches where justified,
- ensembles only after baseline evidence.

Primary target is not raw winner accuracy. The platform should estimate fair probabilities/prices/lines and compare them with offered market prices.

Metrics should include, as appropriate:
- log loss,
- Brier score,
- calibration error/plots,
- MAE/RMSE for score/line targets,
- ATS/O-U grading,
- ROI under explicitly defined execution assumptions,
- CLV,
- sample size,
- confidence intervals,
- performance by season,
- performance by market,
- performance by segment,
- performance by edge bucket,
- performance by bookmaker/consensus definition.

Do not optimize on the test set.

## 16. Time-series validation

Use chronological / walk-forward validation.

Example conceptual scheme:
- train older seasons,
- validate next block,
- test forward,
- roll.

No random train/test split for final claims.

Create embargo/gap rules if observations from neighboring games could leak through rolling features.

All hyperparameter tuning must be nested or otherwise protected from test-set contamination.

## 17. Prediction object

For each of the 15 game cells, output a structured object including at minimum:
- game ID
- teams
- kickoff UTC
- segment
- market
- side/selection
- sportsbook/book or consensus target
- line
- offered price
- as-of timestamp
- market freshness
- model version
- model fair line/probability
- no-vig market probability
- edge
- expected value
- uncertainty/confidence
- data-completeness score
- key rationale drivers
- provider/source provenance
- availability/status
- warnings

If the market is unavailable, still emit the cell with `status=UNAVAILABLE`.

## 18. Decision policy

Separate:
1. model prediction,
2. pricing/edge calculation,
3. bet recommendation policy.

Do not force a bet in every cell.

A cell can be:
- `BET`
- `LEAN`
- `PASS`
- `UNAVAILABLE`
- `DATA_QUALITY_BLOCK`

Thresholds must be config-driven and backtested.

## 19. Sharp/public signals

Treat "sharp" labels cautiously.

Public betting %, money %, steam, reverse line movement, respected-book movement, and market disagreement are potential features—not ground truth.

For every signal:
- source it,
- timestamp it,
- quantify its historical predictive/CLV relationship,
- test incremental value out-of-sample,
- do not include it merely because marketing calls it sharp.

If Action Network/Action Labs access is available legitimately:
- investigate official/current access first,
- do not automate browser login or scraping of gated pages without user authorization and terms review,
- model its observations behind a provider adapter,
- record timestamps and source labels.

## 20. Grok/xAI role

If a Grok/xAI API credential is later configured, use it only where it adds measurable value, such as:
- extracting structured injury/news facts from permitted inputs,
- classifying news relevance,
- summarizing market-moving information,
- producing candidate signals for validation.

Never treat LLM sentiment as authoritative data.

All extracted facts need provenance and timestamps.

Do not send secrets or unnecessarily sensitive local data to external LLM APIs.

## 21. Live pipeline

A live run should conceptually:
1. health-check providers;
2. refresh canonical schedule;
3. ingest odds;
4. ingest scores/status;
5. ingest context/injury/weather;
6. normalize/canonicalize;
7. run freshness checks;
8. build point-in-time feature snapshot;
9. run models;
10. price available offers;
11. assign BET/LEAN/PASS/etc.;
12. persist prediction snapshot;
13. export dashboard and CSV;
14. log metrics/errors.

Every live run gets a `run_id`.

A failed provider must not silently cause stale data to look current.

## 22. Freshness rules

Define explicit freshness SLA by source class.

Examples must be configuration, not hard-coded assumptions.

Track:
- `provider_timestamp_utc`
- `ingested_at_utc`
- `age_seconds`
- `freshness_status`

Surface stale odds prominently.

Never place a current recommendation against a price that has disappeared unless the output clearly identifies it as historical/unavailable.

## 23. Dashboard

Initial deliverable can be a static interactive HTML artifact generated from Python if that keeps architecture simple.

It must support:
- BLUF/top opportunities,
- filtering by game,
- segment,
- market,
- book,
- recommendation,
- edge,
- confidence,
- freshness,
- data-quality status.

Show all 15 cells/game, including PASS/UNAVAILABLE.

Provide flattened CSV export.

Later, the same underlying service/domain objects should support a web API/UI without rewriting core modeling.

## 24. Observability

Structured logs.

Metrics:
- provider success/failure,
- response latency,
- quota headers where available,
- observations ingested,
- unknown team aliases,
- unmatched events,
- duplicate records,
- stale odds,
- missing market cells,
- prediction counts,
- pipeline runtime.

Production:
- Application Insights / Log Analytics where appropriate.

Never log secrets.

## 25. Tests required before modeling claims

Minimum:
- odds conversion tests;
- vig removal tests;
- canonical team alias tests;
- canonical event mapping tests;
- UTC/timezone/DST tests;
- duplicate observation tests;
- stale-data tests;
- 15-cell invariant tests;
- market availability tests;
- provider contract tests;
- raw-to-normalized replay tests;
- grading tests;
- feature as-of tests;
- leakage tests;
- train/test temporal ordering tests;
- reproducibility tests.

## 26. Phase gates

### Phase A — Bootstrap
Done only when:
- repo initialized;
- environment reproducible;
- secrets ignored;
- tests run;
- local audit written.

### Phase B — Provider research/probes
Done only when:
- live health checks executed where credentials exist;
- capabilities documented;
- no guessed market keys;
- source gap analysis written.

### Phase C — Canonical domain
Done only when:
- canonical schemas implemented;
- 32 NFL teams mapped;
- venues/timezones covered;
- event mapping tests pass;
- 15-cell invariant tests pass.

### Phase D — Ingestion/storage
Done only when:
- raw responses persist;
- normalized odds persist;
- provenance works;
- idempotency/duplicates tested;
- replay tested.

### Phase E — Historical dataset
Done only when:
- coverage report generated;
- results/grading validated;
- point-in-time dataset can be rebuilt from code.

### Phase F — Baseline models
Done only when:
- chronological validation is used;
- baseline calibration and error metrics reported;
- results are broken out by segment × market;
- no profitability claim is made without execution assumptions and uncertainty.

### Phase G — Live decision pipeline
Done only when:
- all available games get exactly 15 output states;
- source health/freshness visible;
- HTML + CSV generated;
- prediction snapshots stored;
- no missing cell is silently dropped.

### Phase H — Azure/ADO
Done only after local tests pass.

Use infrastructure-as-code.
Use Key Vault.
Use managed identity/WIF where possible.
Use CI gates.
Deploy a non-production environment first.
Produce a rollback/runbook.

## 27. Azure target architecture

Validate against discovered existing resources before finalizing.

Suggested logical components:
- Azure DevOps Git repo + CI/CD
- Azure Container Registry
- Azure Key Vault
- Azure Storage / Data Lake
- Azure Container Apps Jobs for scheduled ingestion/training
- Azure Container App/API for serving/dashboard if needed
- Application Insights / Log Analytics
- optional Azure ML only if it provides concrete value

Avoid Kubernetes unless there is a demonstrated need.

Keep cloud bill small during development.

Tag resources with project/environment/owner/purpose.

## 28. ADO workflow

Use:
- main branch protected,
- short-lived feature branches,
- PR validation,
- tests/lint/type-check in pipeline,
- infrastructure plan/check before deploy,
- environment separation.

Never push secrets.

Write:
- `azure-pipelines.yml`
- deployment documentation
- service connection requirements
- WIF/managed identity notes.

Do not create/alter service connections without explicit authorization if that action affects existing shared infrastructure.

## 29. Documentation to maintain

At minimum:
- `README.md`
- `docs/architecture/SYSTEM_ARCHITECTURE.md`
- `docs/architecture/DATA_FLOW.md`
- `docs/data_contracts/ODDS_OBSERVATION.md`
- `docs/data_contracts/PREDICTION.md`
- `docs/provider_research/THE_ODDS_API_CAPABILITY_MATRIX.md`
- `docs/provider_research/SOURCE_GAP_ANALYSIS.md`
- `docs/audits/LOCAL_ENVIRONMENT_AUDIT.md`
- `docs/audits/AZURE_ADO_DISCOVERY.md`
- `docs/runbooks/LOCAL_RUN.md`
- `docs/runbooks/LIVE_RUN.md`
- `docs/runbooks/DEPLOYMENT.md`
- `docs/runbooks/DATA_QUALITY_INCIDENT.md`
- `docs/decisions/` ADRs for important choices

## 30. Legacy-code policy

If legacy GBSV NFL code is copied into `legacy/`:
- do not import it into production code automatically;
- inventory what it does;
- identify hard-coded secrets;
- identify timezone assumptions;
- identify string joins;
- identify fabricated/default values;
- identify leakage;
- identify deprecated APIs;
- identify valuable algorithms/tests.

Write:
`docs/audits/LEGACY_CODE_AUDIT.md`

Port logic only after tests prove its behavior is desired.

## 31. Security

Immediately flag:
- secrets in source;
- secrets in shell history where visible;
- overly broad Azure permissions;
- public storage;
- anonymous endpoints;
- hard-coded tokens;
- credential logging.

Do not echo user API keys into generated documentation.

## 32. Reproducible commands

Create CLI commands eventually similar to:

```bash
gbsv-nfl doctor
gbsv-nfl providers probe
gbsv-nfl ingest schedule --season 2026
gbsv-nfl ingest odds --date 2026-09-10
gbsv-nfl ingest weather --date 2026-09-10
gbsv-nfl canonicalize
gbsv-nfl coverage report
gbsv-nfl dataset build --as-of ...
gbsv-nfl train --config ...
gbsv-nfl backtest --config ...
gbsv-nfl live --date ...
gbsv-nfl export --run-id ...
```

Exact syntax may change, but keep one discoverable CLI.

## 33. Coding standards

Use:
- type hints,
- Pydantic/dataclasses where useful,
- Ruff,
- pytest,
- mypy or pyright where practical,
- structured configuration,
- deterministic random seeds in research,
- dependency pinning/lockfile,
- small provider adapters,
- pure transformation functions where possible.

Avoid giant scripts and notebooks as production orchestration.

Notebooks may be used only for exploration, with final logic ported into tested modules.

## 34. Required behavior while you work

You are an autonomous coding agent, but not an autonomous product owner.

Proceed through non-destructive local implementation without repeatedly asking permission.

Stop and explicitly flag before:
- deleting cloud resources,
- modifying existing shared production infrastructure,
- rotating/revoking credentials,
- spending materially on new paid services,
- automating access that may violate terms,
- pushing destructive schema migrations.

When a non-destructive implementation choice is ambiguous, choose the simplest reversible architecture, record an ADR, and continue.

## 35. First execution sequence

Start now with these steps, in order:

1. Read this entire file and `AGENTS.md`.
2. Inspect the directory and environment.
3. Initialize Git if needed.
4. Create/verify `.gitignore`.
5. Create a Python environment and project skeleton.
6. Run a secret scan of the repo without printing secret values.
7. Create `docs/audits/LOCAL_ENVIRONMENT_AUDIT.md`.
8. Probe configured providers safely and write provider capability reports.
9. Confirm from actual/current provider docs/responses which of the 15 cells are directly quoted and by which provider/book.
10. Implement domain enums and the 15-cell invariant tests.
11. Implement canonical NFL teams and event identity.
12. Implement The Odds API adapter and raw persistence.
13. Implement normalization and replay tests.
14. Implement coverage reporting.
15. Add weather adapter.
16. Research and document supplemental source gaps.
17. Build historical pipeline.
18. Build baseline point-in-time datasets/models.
19. Build live 15-cell prediction/export pipeline.
20. Only then inspect/deploy Azure/ADO infrastructure.

## 36. Your first response to the user

Do not respond with a long theoretical plan.

After inspecting the local environment, report:
- repository path,
- Python/Git/Docker/Azure CLI status,
- whether credentials are configured by variable NAME only,
- Azure login/subscription status,
- immediate blockers,
- files created,
- tests run/results,
- the next concrete implementation action.

Then continue doing the work.

## 37. Definition of success

The project is not successful because it "generates picks."

It is successful when:
- data is canonical,
- timestamps are correct,
- provenance is preserved,
- missing data is explicit,
- all 15 cells are represented,
- training is point-in-time safe,
- models are calibrated and evaluated forward in time,
- market prices are compared fairly,
- recommendations can PASS,
- historical results are reproducible,
- live outputs are auditable,
- data quality is visible,
- cloud deployment is reproducible and monitored.
