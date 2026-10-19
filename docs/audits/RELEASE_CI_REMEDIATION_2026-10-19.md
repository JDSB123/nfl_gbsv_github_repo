# Release and CI remediation

Date: 2026-10-19 UTC  
Originally reviewed source: `37ec66b30f41466c429b65a74c95a136396c6e73`  
Integrated latest-main base: `85302d6bf8a0cd973ac3c5a1ed421c986471d752`

## Corrections

The shared CI template now measures application coverage for `gbsv_nfl` and
`function_app`, emits both Cobertura XML and JSON, fails when coverage is missing,
and preserves the pytest exit status. A **78% combined line/branch coverage floor**
is enforced after measuring 79.17% locally, with a small allowance for differences
between local Python 3.12 and CI Python 3.14. This is a measured regression gate,
not a claim that the remaining application paths or model performance are proven.
Final combined coverage is **79.2472%**. The full-run baseline and final validation state are recorded in
`release_ci_validation_2026-10-19.json`.
Failed validation cannot enter deployment; diagnostic artifacts are still published.

`requirements.txt` is now the complete production export of the existing `uv.lock`,
with exact transitive versions, hashes, and environment markers. CI checks the
export byte for byte and audits that same file once with pinned `pip-audit==2.10.1`.
Vulnerability findings and incomplete audit collection fail validation. Development
dependencies and the local project are excluded from the runtime requirements.

The actual audit found one advisory in locked Werkzeug 3.1.8:
`PYSEC-2026-4312` (aliases `CVE-2026-102598`, `GHSA-g6x2-hccm-hh4m`). Only Werkzeug was
upgraded, to the reported fixed version 3.1.9; no other lock entries changed. A new
audit of the regenerated export reported **60 dependency entries, zero skipped
entries, and zero vulnerabilities**. This is evidence about the audited dependency
graph, not evidence that the earlier Linux-hosted service was exploitable.

CI packages a single validated ZIP containing the application, runtime assets,
build metadata, frozen dependency files, and a release manifest. The manifest binds
the full build source SHA to individual file hashes and an aggregate source hash.
Deployment verifies the downloaded artifact and passes that exact ZIP to the
existing `azd deploy api --from-package` remote-build path. Runtime health verifies
the bundled immutable files once per worker and exposes the verified source SHA
and dependency/source hashes. Mutable data, logs, reports, and Python caches are
excluded from release hashing.

The active pipeline and script display names now describe the dedicated live NFL
production stack accurately. Historical Azure environment names remain unchanged.
The old `deploy_nonprod.sh` delegates to the guarded production implementation.
Both entry points retain the live resource-group restriction and explicit override.
The active pipeline skips provisioning. The manual maintenance workflow shares the
same quality gates, defaults provisioning off, and uses the same package path for
rollback. Its Azure connection, environment, and resource identifiers are unchanged.

## Post-deployment contract

Verification polls read-only health, scope, predictions, and dashboard routes for
up to ten minutes. It requires the artifact's exact source revision and all three
hash summaries, the defined 15 segment/market pairs, and fresh available boards with
model/run provenance and the producing release's revision/hashes. At least one
future game must have finite statistical predictions and fresh directly quoted
odds. Provider quote timestamps are checked
against verification time rather than trusting a stored age or freshness label.

An explicit rebuild step first waits for the expected worker release, then invokes
only the Function-key-protected `board_only=true&force=true` route. It rebuilds from
stored observations with zero paid capture, respects the shared model-pipeline
lease, and requires acknowledgement of durable publication. The subsequent verifier
remains read-only. A fresh board produced by an earlier release fails the gate.

The board and quote age defaults are eight hours, matching the current hosted
observation SLA. Unsupported cells remain explicitly unavailable. Quoted games now
expose their existing cells after a zero-capture rebuild; `captured_this_run` still
identifies actual captures. The gate preserves `staking_policy=PASS` and does
not require any bet or universal bookmaker coverage. Model-promotion evidence
remains a separate research gate. Verification never invokes provider capture.

## Validation evidence

The focused suite exercises manifest/file tampering, revision mismatch, immutable
package contents, missing metadata, fresh PASS-only output, unsupported markets,
stale/empty/malformed output, provider timestamps, exact scope, and nonfinite model
outputs. It proves newly built boards carry their producing release, and a fresh
board from a previous release is rejected. It also executes the actual audit,
refresh, and post-deployment shell gates with isolated test-only HTTP and Azure
executables, covering unpublished refreshes, wrong workers, and lock contention.
These fixtures do not call providers or change cloud resources.

Local focused results: **76 passed, one skipped**, combining the 52 release
regressions with board provenance/visibility, seven actual board-only publication
fault cases, ARM hostname fallback, stale-quote, and infrastructure naming/guard
contracts. The skipped test requires
the Azure CLI for Bicep compilation; CI retains an explicit Bicep compilation gate.
Ruff and strict mypy pass for the new Python modules/tests. Bash syntax checks pass
for the seven release shell scripts, and the four pipeline/configuration YAML files
parse. The frozen export also matches output from the pipeline's pinned uv 0.11.24.

Final integrated validation completed with **1,022 passed and eight skipped** in
117.38 seconds. Six SQL retry tests added by the final concurrent main commit then
passed separately in 6.48 seconds with coverage appended, giving **1,028 passing
tests across those runs**. The final collected scope for CI is 1,036 tests.
Combined line/branch coverage is 79.2472%, above the enforced 78% floor; line coverage
is 13,780/16,923 (81.4276%) and branch coverage is 3,652/5,074 (71.9748%). The full
repository also passed Ruff, strict mypy across 270 source files, and the secret scan
with zero findings. The final SQL retry change did not alter the frozen dependency
export or its audit results.

These focused checks used Python 3.12.14 on Linux. The configured CI runtime remains
Python 3.14. CI and hosted-release results remain separate execution records;
this note records local validation and does not assert a production deployment occurred.

## Reproduction

```bash
uv sync --locked --all-groups
bash scripts/ado/export_requirements.sh --check
uv run python -m pytest tests/unit/test_verify_postdeploy.py tests/unit/test_release_corrections.py tests/unit/test_prediction_board_sharp.py tests/unit/test_board_stale_quotes.py tests/unit/test_board_refresh_publication.py tests/infra/test_bicep_naming.py -q
uv run ruff check src/gbsv_nfl/release_metadata.py src/gbsv_nfl/deployment_validation.py src/gbsv_nfl/pipeline/board.py scripts/ado/package_release.py scripts/ado/verify_payloads.py tests/unit/test_release_corrections.py tests/unit/test_prediction_board_sharp.py tests/unit/test_verify_postdeploy.py tests/infra/test_bicep_naming.py
uv run mypy src/gbsv_nfl/release_metadata.py src/gbsv_nfl/deployment_validation.py tests/unit/test_release_corrections.py tests/unit/test_verify_postdeploy.py
python -m pip install pip-audit==2.10.1
bash scripts/ado/audit_runtime.sh artifacts/pip-audit.json
bash -n scripts/ado/deploy_production.sh scripts/ado/deploy_nonprod.sh scripts/ado/verify_postdeploy.sh scripts/ado/export_requirements.sh scripts/ado/audit_runtime.sh scripts/ado/refresh_release_board.sh scripts/ado/function_endpoint_context.sh
```

For full validation, use the coverage command in `.pipelines/templates/ci-steps.yml`.
For package creation, release identity, deployment verification, and legacy rollback
handling, follow `docs/runbooks/DEPLOYMENT.md`.
