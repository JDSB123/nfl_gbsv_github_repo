"""Container Apps Job entrypoint: ``python -m gbsv_nfl.batch_job <kind>``.

Kinds: ``model``, ``train``, ``refit``, ``selfcheck``, ``selfcheck-train``,
``odds-retention`` (operator-started archive-and-purge of old odds rows; dry run unless
``--apply``; docs/runbooks/ODDS_RETENTION.md).
``model`` / ``train`` run the exact Functions timer bodies
(``function_app.run_model_pipeline_once`` / ``run_model_training_once``) under the
same blob leases. ``refit`` (``function_app.run_model_refit_once``) is the weekly shadow
coefficient refit; it runs on the train job while Stack B is retired. ``selfcheck``
(alias ``selfcheck-train`` adds training imports) is
the read-only dark test. Exit code 0 = success or lock held, 1 = failure.
"""

from __future__ import annotations

import json
import logging
import os
import sys

KINDS = ("model", "train", "refit", "selfcheck", "selfcheck-train", "odds-retention")


def _configure_logging() -> None:
    os.environ.setdefault("GBSV_NFL_OTEL_EXPORT_ALL_LOGS", "true")
    # Never re-dispatch to Container Apps from inside a job.
    os.environ["NFL_BATCH_RUNNER"] = "function"
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in (
        "azure.core.pipeline.policies.http_logging_policy",
        "azure.identity",
        "azure.monitor.opentelemetry.exporter",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    kind = (args[0] if args else os.environ.get("NFL_BATCH_JOB_KIND", "selfcheck")).strip()
    if kind not in KINDS:
        print(f"unknown batch job kind {kind!r}; expected one of {KINDS}", file=sys.stderr)
        return 2
    _configure_logging()
    logger = logging.getLogger("gbsv_nfl.batch_job")
    revision = os.environ.get("GBSV_NFL_SOURCE_REVISION", "unknown")
    logger.info("BATCH_JOB_BEGIN kind=%s revision=%s", kind, revision)

    from gbsv_nfl.telemetry import configure_telemetry, flush_telemetry

    configure_telemetry()
    code = 1
    try:
        if kind.startswith("selfcheck"):
            from gbsv_nfl.batch.selfcheck import run_selfcheck

            results = run_selfcheck("train" if kind == "selfcheck-train" else "model")
            ok = all(item.get("ok") for item in results.values())
            logger.info("SELFCHECK_RESULT ok=%s %s", ok, json.dumps(results, default=str))
            code = 0 if ok else 1
        elif kind == "odds-retention":
            from gbsv_nfl.batch.odds_retention_job import run_odds_retention_once

            report = run_odds_retention_once(args[1:])
            logger.info("BATCH_JOB_END kind=%s status=%s", kind, report.mode)
            code = 0 if report.ok else 1  # failed games or manifest writes
        else:
            import function_app

            runner = {
                "model": function_app.run_model_pipeline_once,
                "train": function_app.run_model_training_once,
                "refit": function_app.run_model_refit_once,
            }[kind]
            status = runner(runner="aca")
            logger.info("BATCH_JOB_END kind=%s status=%s", kind, status)
            code = 0
            _record_completion(kind, status, revision)
    except Exception:
        logger.exception("BATCH_JOB_FAILED kind=%s revision=%s", kind, revision)
        code = 1
    finally:
        flush_telemetry()
    return code


def _record_completion(kind: str, status: str, revision: str) -> None:
    """Completion marker for the dispatcher (``aca_runner.completed_despite_failure``)."""
    from datetime import UTC, datetime

    from gbsv_nfl.batch.aca_runner import record_completion
    from gbsv_nfl.storage.blob_sync import open_container

    try:
        container = open_container()
    except Exception:
        container = None
    record_completion(
        container,
        kind,
        str(status),
        revision=revision,
        finished_at_utc=datetime.now(UTC).isoformat(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
