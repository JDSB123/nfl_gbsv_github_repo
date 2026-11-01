# NFL production deployment

Updated: 2026-11-01 UTC

## Target and ownership

The active pipeline deploys code to the dedicated **live NFL production** Function App
`azfnw4mvyt43ca5us` in `nfl_gbsv_v1.26_az_rg`. This is the existing production stack.
The Azure DevOps environment `nfl-gbsv-dev` and azd environment
`nfl-gbsv-v126-dev` retain their historical resource identifiers. Their names do not
indicate a separate staging service. The pipeline display names identify production.

The existing service connection is `gbsv-dashboard-wif`. This workflow does not
create or change service connections or resources for another application.
The registered code pipeline sets `AZD_SKIP_PROVISION=true`, and the deployment script honors this on `main` and PRs. The code-only release uses the previously validated package. Infrastructure provisioning is a separate, operator-reviewed operation; do not opt in until the `infra/resources.bicep` app-settings self-reference is repaired without overwriting existing production configuration.

## Active Azure DevOps workflow

`azure-pipelines.yml` is registered as `nfl-gbsv-ci` (pipeline 12). PR validation runs
quality checks; only a successful build on `refs/heads/main` with `runDeploy=true`
enters production deployment. `trigger.batch: true` can combine successive main
changes into one build. Check builds by exact source revision before queuing a
manual retry.

1. Restore the existing dependency graph with `uv sync --locked --all-groups`.
2. Verify `requirements.txt` exactly equals the frozen production export of `uv.lock`.
3. Run Ruff, strict mypy, and pytest with coverage for both `gbsv_nfl` and `function_app`.
   Combined line/branch coverage below 78% or missing coverage output fails validation.
   Coverage reports are published with test results. The measured baseline and floor
   rationale are recorded in `docs/audits/release_ci_validation_2026-10-19.json`.
4. Run the repository secret scan and a blocking vulnerability audit of the same
   pinned, hashed runtime requirements that will be deployed. Audit collection
   failures and vulnerability findings fail this step.
5. Compile Bicep for validation, then create `gbsv-nfl-function.zip` from the validated
   source and runtime assets. The archive contains a `release_manifest.json` with
   the exact build source revision, dependency-file hashes, and runtime-file hashes.
6. Download that validation artifact in the deployment job. Verify its manifest,
   honor `AZD_SKIP_PROVISION=true` on `main`, then pass the same ZIP to `azd deploy api --from-package`. The existing Flex
   remote build installs the committed, hash-pinned requirements; it does not
   resolve the broad dependency ranges in `pyproject.toml`.
7. Wait for the expected worker release, then explicitly rebuild and publish the
   board from stored odds with `board_only=true`. This action uses the model-pipeline
   lease and never captures paid odds. It must acknowledge durable publication.
8. Poll read-only endpoints for the expected revision and fresh usable research
   output. A failure enters the existing manual rollback decision gate.

`Publish validation artifacts` runs even when validation fails so test/coverage/audit
reports remain available. A failed build cannot enter the deployment stage.

## Updating dependencies

Change `pyproject.toml` when dependency constraints need to change, update `uv.lock`
with uv, then regenerate the runtime export:

```bash
bash scripts/ado/export_requirements.sh
bash scripts/ado/export_requirements.sh --check
```

Commit `pyproject.toml`, `uv.lock`, and `requirements.txt` together when applicable.
The export excludes development dependencies and the local project, includes all
transitive runtime pins and hashes, and preserves Python/platform markers. Do not
hand-edit generated requirements or use a fresh compile as the deployment audit input.

## Release identity

`GET /api/health` remains a liveness endpoint. Its `release` object separately reports
`VERIFIED`, `UNAVAILABLE`, or `INVALID` bundle metadata. A worker reports `VERIFIED`
only after matching the bundled immutable files to its release manifest. The check
is cached once per worker; runtime data, logs, reports, and Python caches are excluded.
An unbundled local checkout honestly reports release metadata as unavailable.

Post-deployment verification compares the worker's full `source_revision`,
`requirements_sha256`, `uv_lock_sha256`, and `source_tree_sha256` with the artifact
from that pipeline build. This uses the source revision of the artifact, including
an Azure DevOps merge revision when applicable, rather than an app setting or a
mutable deployment tag.

Each computed board also records the verified `release` metadata of its producing
worker. Both serving endpoints must return a board with that expected revision and
the same hashes. A board created before deployment cannot pass merely because it
is less than eight hours old. Unbundled local runs record unavailable provenance.

## Explicit board rebuild

`scripts/ado/refresh_release_board.sh` is a distinct deployment action before the
read-only verifier. It uses the same resource/app and expected-manifest variables
listed below, waits for matching worker health, then makes a Function-key-protected
POST to `/api/pipeline/trigger?board_only=true&force=true`. The route chooses the
current NFL season; `DEPLOYMENT_SEASON` can specify a season explicitly.

The route rebuilds from the stored observation set with `capture_limit=0`, respects
the shared model-pipeline lease, and confirms that `predictions/latest.json` was
published before returning `publication=published`. HTTP 409 causes a bounded wait;
publication failure blocks the release. There is no fallback to a full model run or
paid capture. The default wait for the expected worker/lease is 600 seconds, set by
`REFRESH_MAX_WAIT_SECONDS`. If quotes in storage are stale, rebuilding does not make
their provider timestamps fresh; subsequent verification still fails.

## Serving verification

Run `scripts/ado/verify_postdeploy.sh` with:

- `AZURE_RESOURCE_GROUP` and `AZURE_FUNCTION_NAME` for the dedicated NFL app;
- `EXPECTED_SOURCE_REVISION` for the artifact's full Git SHA;
- `EXPECTED_RELEASE_MANIFEST` pointing to `gbsv-nfl-function.manifest.json` from that artifact.

The verifier requires:

- authenticated `/api/health`: liveness, unchanged 15-cell contract, verified expected release;
- authenticated `/api/scope`: exactly the defined 15 segment/market pairs;
- authenticated `/api/predictions` and anonymous `/api/nfl`: `AVAILABLE`, a fresh
  generation timestamp, expected release provenance, model/run provenance, and at
  least one future game with finite statistical predictions and a directly quoted
  market whose provider timestamp is fresh;
- `staking_policy=PASS` throughout. Unsupported markets remain explicit unavailable
  cells. The verifier does not require a bet or require all 15 markets to be quoted.

The default board and quote freshness ceilings are eight hours, matching the existing
hosted observation SLA. Set `VERIFY_MAX_BOARD_AGE_SECONDS` or
`VERIFY_MAX_QUOTE_AGE_SECONDS` to enforce a stricter deployment SLA. Timestamps are
checked against verification time; a previously stored freshness label cannot make
old odds current. `VERIFY_MAX_WAIT_SECONDS` defaults to 600 to allow startup and
already queued refresh work to complete. Polling never invokes a paid capture.

Model-promotion readiness and release readiness are different checks. The research
CLI `gbsv-nfl reports readiness --latest-artifact --fail-on-blockers` still evaluates
its model/evidence gates when requested. It is not a prerequisite for serving
explicit PASS-only research output. Release verification always enforces the data
and code checks above.

## Reproduce packaging locally

After the same validation commands pass, use the clean source revision being deployed:

```bash
release_revision="$(git rev-parse HEAD)"
uv run python scripts/ado/package_release.py build \
  --source-root . --output artifacts/gbsv-nfl-function.zip --revision "$release_revision"
uv run python scripts/ado/package_release.py verify \
  --package artifacts/gbsv-nfl-function.zip --expected-revision "$release_revision"
```

Deploy the validated artifact through the active pipeline. For an authorized operator
fallback, export `FUNCTION_PACKAGE`, `DEPLOYMENT_COMMIT_SHA`, `AZD_ENV_NAME`,
`AZURE_LOCATION`, `AZURE_RESOURCE_GROUP`, and `AZURE_FUNCTION_NAME`, then run
`bash scripts/ado/deploy_production.sh`. The script requires and verifies the package
before deployment. `deploy_nonprod.sh` is a compatibility wrapper that explicitly
identifies the target as production.

## Manual maintenance pipeline

`.pipelines/nfl-gbsv-deploy.yml` is an unregistered manual maintenance workflow for the
same live stack. It uses the shared CI template and release package. Infrastructure
provisioning defaults off and requires an intentional `skipProvision=false` run.
No infrastructure change is needed for this code deployment workflow.

The manual workflow writes `.deployment/latest-deployment.json` and
`.deployment/last-known-good.json` in `gbsv-nfl-data`. Those markers are maintained
by that workflow; the active pipeline uses its build artifacts and successful
verification as release evidence and does not claim to maintain these blob markers.

## Rollback

Use the existing rollback decision gate when deployment or verification fails.
Redeploy the retained, verified package of a known-good build, then verify against
that package's manifest and revision. A source ZIP must use the same remote-build
path; it is not a ready-to-run package with bundled Python dependencies.

For code predating release manifests, prepare a new rollback revision that retains
the release-metadata health contract and current packaging controls, validate it,
and build its package. An old ZIP without that contract cannot pass the new
verification gate. Do not relabel it or bypass manifest or freshness checks.
If infrastructure must be repaired, record and authorize that distinct change before
running provisioning; code rollback does not require it.

## Failure evidence

Record the failed task and exact command, source SHA, build ID, release manifest,
verification reason, and relevant report artifacts. Do not include Function keys,
provider keys, access tokens, or unsanitized response/exception bodies in the record.
