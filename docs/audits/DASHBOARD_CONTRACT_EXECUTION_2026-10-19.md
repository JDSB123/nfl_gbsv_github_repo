# Dashboard contract execution correction — 2026-10-19

Base: `590d5a84b7a0156b662ab536a00ce9209a30dc8c`.

## Defect reproduced

The seven dashboard contract tests did not exercise the card builder. Their fixture
received a new, empty pytest `tmp_path`, checked whether an odds database already
existed there, and skipped immediately. A second catch-all handler would also have
converted any builder defect into a skip. Several assertions were conditional on
nonempty promoted picks, and the permitted segment set incorrectly included `2H`
and `2Q`.

Running that unchanged module reproduced **seven skipped, zero passed**, in 1.93
seconds. These were a test defect, not a need for live production data.

## Corrected contract

The test module now creates explicitly labeled `TEST_ONLY` inputs entirely under
pytest's temporary directory: a canonicalized NFL schedule, pipeline artifacts and
manifest, a board projection, raw quote references, and 28 observations persisted
through the real SQLite store. Time is fixed and UTC-aware. Only the external
schedule-fetch boundary is replaced; unexpected socket connections fail the test.

The actual `build_today_pick_card` function, stats projection overlay, bookmaker
snapshot matching, pricing, model diagnostics, and research/staking guards run
unchanged. All original contract concerns now execute against the 15 game rows;
an empty promoted-picks list does not suppress validation.

The fixture deliberately exercises these simultaneous states:

| State | Cells | Required behavior |
| --- | ---: | --- |
| Fresh, complete bookmaker quote and stats projection | 13 | Expose exact book, line, price, UTC observation time, probabilities and edge; retain `DATA_QUALITY_BLOCK` pending the stats model's own revalidation. |
| Missing direct quote (`1Q/home_team_total`) | 1 | Preserve the cell and model diagnostic; expose quote unavailability and a specific reason without inventing a price or probability. |
| Missing model artifact (`1H/away_team_total`) | 1 | Preserve the cell and explain model unavailability even though quote observations exist. |

Both decision rows and diagnostic rows must contain exactly `1Q`, `1H`, and `FG`
crossed with spread, total, moneyline, away team total, and home team total. The
tests verify all five market text formats, strict JSON serialization, and the
Central slate date for a kickoff after midnight UTC. The card remains `PASS`,
with zero official bets and zero promoted tracking leans; an explicit staking
override remains rejected.

Additional failure cases cover duplicate or malformed prediction rows, an
out-of-scope second-half target, invalid JSON, missing required files, naive/future/
stale artifact timestamps, an empty odds store, and a newer one-sided quote that
must not reuse an older opposite side. Builder exceptions propagate instead of
being converted into skips.

## Executable result

```text
PYTHONPATH=src .venv/bin/python -m pytest tests/contracts/test_nfl_dashboard_contract.py -q -rs --no-cov --junitxml=/tmp/nfl-dashboard-contract-tests.xml
18 passed in 2.39s; zero skipped

.venv/bin/python -m ruff check tests/contracts/test_nfl_dashboard_contract.py
All checks passed!

.venv/bin/python -m mypy tests/contracts/test_nfl_dashboard_contract.py
Success: no issues found in 1 source file
```

The machine-readable evidence, exact testcase names, scenario matrix, and source/
JUnit hashes are in `dashboard_contract_validation_2026-10-19.json`.

The fixture rewrite changes no production source, production data, model guard
or player-prop target. Fixtures model only game-level markets within the existing
15-cell scope. The accompanying CI enforcement is described below.

## CI execution gate

The hosted environment already provides pandas and Azure CLI. The CI template
now invokes `scripts/ado/verify_test_results.py` after pytest and requires a
nonempty JUnit report, execution of the dashboard contract module, and zero
skipped/xfail, failed or errored test cases. The gate counts actual testcase
elements rather than trusting summary attributes, fails on missing or malformed
reports, and emits `test-results/execution-gate.json`. Existing pytest and
coverage failures remain blocking.

Nine isolated gate regressions passed. They cover passing execution, absent
dashboard contracts, skipped/failed/errored cases, empty reports with misleading
summary counts, and missing/malformed files. The remaining source-level optional
skips concern absent local tooling; they do not justify any skipped case in the
hosted pipeline.
