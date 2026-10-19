# Logging and publication retry remediation

Reviewed base: `37ec66b30f41466c429b65a74c95a136396c6e73`.

## Corrected behavior

The model runner now distinguishes successful computation from successful publication.
A completed computation stores its result plus a separate publication receipt in the
idempotency record. Hosted execution is complete only after the required artifacts
upload successfully. A transient upload failure preserves the computation for retry;
it no longer causes a later run to report an idempotent completed operation while
cloud outputs remain unpublished.

| State | Result and next action |
| --- | --- |
| Computation fails | The failure remains recorded and a later authorized run may retry. |
| Computation completes, upload fails | Return `publication_failed`; keep the successful computation and failed publication receipt. |
| Matching local artifact bundle remains | Retry publication without recomputing; return `republished` after success. |
| Pending bundle is missing or replaced | Recompute rather than claim the old bundle was published. |
| Newly computed required bundle is incomplete | Keep publication failed, with `artifact_bundle_unavailable`; do not report success or silently publish another date. |
| Publication already succeeded | Return `idempotent` without another computation or publication. |
| No publication target is configured | Local computation succeeds explicitly with `publication_status=not_required`. |

The required bundle is `features.json`, `model_quality.json`, `predictions.json`, and
`pipeline_run.json` under the actual computation's date directory. The optional
weather forecast joins that bundle when present. SHA-256 hashes bind retries to
the saved files; the publisher reads and checks the pinned bytes before uploading.
It retains publication of current allowlisted shared board/odds artifacts and never
substitutes a different date's pipeline directory. The pipeline manifest uploads
last. This is an idempotent retry boundary, not a claim of transactional multi-blob
storage: receipt success is written only after all attempted uploads succeed.

Daily, kickoff, queued manual, and synchronous manual execution use the same runner.
Scheduled failures can enqueue one retry for the original window. Queued retries
retain the original window and idempotency date across hour/day boundaries, so they
find the pending computation. A forced manual request forces its first computation;
its publication retry does not force another computation. Publication attempts are
bounded at six. Missing newly produced bundles remain failed instead of entering an
endless queue. Completed publications do not enqueue new retries. The existing
distributed lock behavior is unchanged. Synchronous publication failure returns HTTP
503 and preserves the retry state; success returns HTTP 200.

Historical idempotency records without a publication receipt do not prove that an
upload completed. Hosted reuse therefore recomputes these legacy successes before
claiming publication success. This may cause a one-time extra computation after
deployment; it avoids silently treating old computation records as upload evidence.

## Logging corrections

Redaction now wraps `Logger.makeRecord` once, after structured `extra` fields attach,
while preserving the configured `LogRecordFactory`. This covers handlers installed
after initialization and nested App Insights dimensions. Existing handler filters
remain an additional check.

The filter interpolates a valid logging template before applying text redaction.
Templates such as `apiKey=%s`, or keys/values split across arguments, therefore remain
valid and cannot trigger a logging error that prints the original arguments. A
malformed log call produces a safe diagnostic and clears its arguments. Redacted
exception chains retain their safe traceback text and clear unsanitized `exc_info`
so telemetry exporters cannot recover a second raw copy.

## Executable evidence

```bash
.venv/bin/pytest \
  tests/unit/test_review_publication_retry.py \
  tests/unit/test_pipeline_upload.py \
  tests/unit/test_pipeline_run_requests.py \
  tests/unit/test_concurrency_idempotency.py \
  tests/unit/test_review_recovery_and_serving.py \
  tests/unit/test_train_checkpoint.py \
  tests/unit/test_logging_redact.py \
  tests/unit/test_telemetry.py -q
```

Result: **95 passed in 3.05 seconds**. Synthetic fixtures and fault injection remain
inside unit tests; no external service or production data was used for these checks.

The publication regressions exercise partial uploads, repeat publication without a
second computation, missing/replaced bundles, legacy receipts, local-only execution,
bounded failures, cross-midnight scheduled retry, forced manual retry, and HTTP/lock
behavior. Logging tests emit actual records through a late standalone handler and
check both output and exporter-visible exception/structured fields.

Ruff and format checks passed for the nine affected source/test files. Targeted mypy
reported no issues in eight files (the four supporting source modules and four
affected test files). The repository-wide integration gate and real Azure deployment
verification are separate from this local evidence.

## Relevant implementation

- `src/gbsv_nfl/logging_redact.py`
- `src/gbsv_nfl/concurrency/idempotency.py`
- `src/gbsv_nfl/pipeline/timers.py`
- `src/gbsv_nfl/pipeline/run_requests.py`
- `function_app.py`, synchronous pipeline publication integration
- `tests/unit/test_review_publication_retry.py`
- `tests/unit/test_pipeline_upload.py`
- `tests/unit/test_pipeline_run_requests.py`
- `tests/unit/test_review_recovery_and_serving.py`, logging regressions
