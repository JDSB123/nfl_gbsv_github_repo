# Integrated repository-review corrections

Date: 2026-10-19

The user authorized correction of the repository assessment findings and asked
whether the system's forecasts are driven by statistics or by market prices.
The integrated base is `85302d6bf8a0cd973ac3c5a1ed421c986471d752`. Concurrent main
changes to quote alignment, stale-board handling, run-status discovery,
market isolation, ledger deduplication, SQL retry, and the telemetry dependency
were preserved. This report documents source corrections and local evidence;
the Azure DevOps PR/build records establish subsequent remote validation and
deployment status.

## Local verification

| Check | Result |
| --- | --- |
| Full regression run | 1,022 passed; 8 skipped; 117.38 seconds |
| Late main SQL retry regressions | 6 passed; coverage appended to the full run |
| Total distinct passing tests | 1,028 |
| Ruff | Passed |
| Strict mypy, including Function App | Passed; 270 source files |
| Repository secret scanner | 0 findings |
| Frozen runtime export | Byte-identical to the locked export |
| Runtime dependency audit | 60 entries; 0 skipped; 0 vulnerability findings |
| Application line coverage | 13,780 / 16,923 statements; 81.43% |
| Application branch coverage | 3,652 / 5,074 branches; 71.97% |
| Combined application coverage | 79.25%; blocking CI floor 78% |

The local runtime is Python 3.12.14; Azure CI uses Python 3.14. Seven dashboard
contract tests require live odds observations absent from this local checkout.
One Bicep test requires Azure CLI. CI still compiles Bicep, and the release
workflow separately verifies real served scope, release identity, future games,
and provider-quote freshness. Unit fixtures are not evidence that a live feed
currently supplies every market.

Reproduction uses the locked development environment, then:

```bash
uv run ruff check .
uv run mypy src tests function_app.py
uv run python scripts/secret_scan.py
bash scripts/ado/export_requirements.sh --check
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest \
  --cov=gbsv_nfl --cov=function_app --cov-fail-under=78 \
  --cov-report=xml:coverage.xml --cov-report=json:coverage.json
bash scripts/ado/audit_runtime.sh pip-audit.json
```

The full-suite and later SQL test commands and exact numeric results are
recorded in `integrated_validation_2026-10-19.json`.

## Corrected behavior

### Model identity and temporal inputs

Quarterback joins use GSIS IDs first, with full names or unique aliases as
fallbacks. Shared surnames do not pool players. Historical identity resolution,
QBR fallback, and quarterback-change flags cannot be rewritten by later rows.
An injured quarterback replacement cannot retain the original player's ID.
The ElasticNet research learner branch is reachable rather than dispatching to
the gradient-boosting branch.

The old surname-based total residual seed is incompatible with the corrected
identity contract and is disabled. Historical serialized coefficients remain
unchanged and explicitly require revalidation. Candidate-artifact promotions,
CLV metrics, and feature counts cannot validate a different statistics forecast.

### Executable odds and grading

A usable offer requires a complete same-provider, event, bookmaker, timestamp,
and capture snapshot. A newer incomplete offer invalidates that book; it cannot
be repaired using an older opposite side. Card pricing uses the board's actual
displayed book, line, prices, and timestamp. No missing opposite-side price is
invented, and consensus timestamps reflect the oldest contributing observation.

The selected side and quote provenance are persisted. Closing-line comparisons
use the same book and contract, with correct away/under/spread direction.
Probability CLV requires matching two-sided no-vig prices. Settled ROI uses
settled stake. Unverified legacy records remain auditable and are excluded from
corrected performance aggregates with an explicit reason.

Props use actual complete bookmaker offers; consensus is descriptive. Both sides
of scheduled prop snapshots are persisted. Receiving-yard statistics and all
three prop identity paths use strictly prior-season/week information, preventing
future observations, transfers, or namesakes from changing an earlier forecast.

### Recovery and serving

Training checkpoints use versioned generations with payload hashes, preventing
an interrupted new attempt from resuming rows or targets from an older attempt.
Missing, truncated, expired, naive-time, or incompatible checkpoints trigger
recomputation.

Computation success and publication success have separate receipts. Required
artifact bundles are hashed, publication failures remain retryable, and a
pending retry reuses matching completed bytes rather than silently treating the
run as finished. The manifest is published last; this is not a claim of an
atomic transaction across multiple blobs.

Cached cards are evaluated again at read time. Kickoff, stale snapshots, or stale
quotes invalidate recommendation fields, lists, counts, diagnostics, and
headlines while retaining the originally published fields for audit. The same
checks apply to the first response from a slow computation that crosses kickoff.
All fifteen segment/market states remain represented.

Logging and response sanitization cover formatted messages, nested structures,
late-added logging metadata, malformed arguments, and exception chains.
Persisted error messages are sanitized before truncation.

### Release integrity

CI measures application coverage, enforces the frozen dependency audit, and
builds a release package with a source revision and runtime-file hashes. The
deployment uses that validated package. The runtime and newly generated board
both expose verified release provenance.

An explicit board-only refresh uses existing odds with capture limit zero,
under the same stable renewable lease as scheduled and synchronous manual model
runs. It validates the completed board hash, persists its artifacts, and requires
an explicit storage acknowledgment for the exact latest board. The read-only
verifier then requires matching release metadata and fresh usable data.

The existing dedicated NFL resource group and service connection remain the
deployment target. Infrastructure provisioning is off by default. See the
release audit and deployment runbook for gates and rollback behavior.

## What drives the forecasts

The board and card's primary score forecasts are statistics-driven. Sportsbook
lines and prices enter afterward as comparison thresholds and executable
offers. The repository also retains a separate market-informed candidate path;
these two paths must not be described as interchangeable.

| Path | Model structure | Role of the market |
| --- | --- | --- |
| Primary full-game statistics ensemble | Elo v2; recency-weighted Massey ridge; offense/defense ridge; Poisson GLM; PBP efficiency, QB and availability context; serialized ElasticNet/linear margin stack and totals ridge with QB adjustment | Quotes do not set statistical score means |
| 1H and 1Q score forecasts | Historical home/away shares of full-game predicted points | Quotes price the derived segment distributions; these are not independent fitted score heads |
| Retained fifteen-target training path | Twelve RidgeCV continuous targets and three logistic moneyline classifiers | Market/context features; moneyline output is 20% classifier plus 80% same-segment no-vig market, and the classifier itself also uses a market anchor |
| Receiving yards Over | EWMA alpha 0.1 plus empirical ratio quantiles | Line sets the event threshold; actual book price determines edge |
| Solo tackles Under | EWMA alpha 0.1 plus empirical ratio quantiles | Line and price enter probability/selection after the rolling projection |
| Tackles plus assists Under | Recursive EWMA alpha 0.2 plus up to 500 historical rank-neighborhood observations | Line and price enter probability/selection after the rolling projection |

The primary margin stack combines a serialized statistical ElasticNet head with
the v4 statistical margin; it is not the retained moneyline model's 20/80 market
blend. Team points are derived from total and margin. First-half home/away shares
are 0.5244 / 0.4866; first-quarter shares are 0.2052 / 0.1861.

Card moneyline probabilities derive from the displayed score margin using a
normal distribution. The board's full-game win-probability field still exposes
its statistical Monte Carlo estimate. Segment spread/total pricing uses normal
residual uncertainty; older segment Monte Carlo/Platt helpers do not determine
the current segment preview.

## Limits of the result

Correctness tests and release verification do not establish predictive edge or
profitability. Nine required historical replay inputs were unavailable locally,
and the original coefficient-fitting programs were absent from the repository.
No coefficient refit, complete historical replay, or forward validation is
claimed. Historical weather replay requires archived pre-kickoff forecasts.

Corrected statistical forecasts therefore carry `REQUIRES_REVALIDATION` and stay
research-only. Historical MAE, ATS, and CLV figures for previous input or execution
contracts cannot serve as proof for the corrected pipeline. The staking policy
remains PASS.

## Supporting reports

- `MODEL_IDENTITY_REMEDIATION_2026-10-19.md`
- `ODDS_PRICE_CLV_REMEDIATION_2026-10-19.md`
- `RECOVERY_RETRY_REMEDIATION_2026-10-19.md`
- `RELEASE_CI_REMEDIATION_2026-10-19.md`
- `../decisions/2026-10-19-statistics-validation-and-release-provenance.md`
