"""Synthetic test-only regressions for the October 19 reliability review."""

from __future__ import annotations

import copy
import gzip
import io
import json
import logging
import pickle
import sys
import time
from collections.abc import Iterator
from contextlib import redirect_stderr
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import azure.functions as func
import pytest

from gbsv_nfl.concurrency.idempotency import (
    IdempotencyRecord,
    IdempotencyTracker,
    model_pipeline_key,
)
from gbsv_nfl.evaluation.snapshot_serving import serve_pick_card
from gbsv_nfl.logging_redact import RedactSecretsFilter, install_log_redaction
from gbsv_nfl.pipeline import timers
from gbsv_nfl.pipeline.run_requests import write_status
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.train_checkpoint import TrainCheckpoint

NOW = datetime(2026, 10, 19, 21, 0, tzinfo=UTC)
MARKER = "TEST_ONLY_REDACTION_SENTINEL"
ERROR_URL = f"https://example.invalid/odds?apiKey={MARKER}&sport=nfl"


class MemoryContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.fail_rows = False

    def upload_blob(self, name: str, data: bytes) -> None:
        if self.fail_rows and name.endswith("rows.pkl.gz"):
            raise OSError("test-only interrupted row upload")
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)


def test_filter_redacts_actual_formatted_exception_chain_and_exporter_input() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactSecretsFilter())
    try:
        try:
            raise ValueError(ERROR_URL)
        except ValueError as error:
            raise RuntimeError(f"request failed: {ERROR_URL}") from error
    except RuntimeError:
        # Bypass the installed record factory so this tests the handler filter itself.
        record = logging.LogRecord(
            "review-test", logging.ERROR, __file__, 1, "provider failed", (), sys.exc_info()
        )
    handler.handle(record)
    output = stream.getvalue()
    assert MARKER not in output
    assert "ValueError" in output and "RuntimeError" in output and "Traceback" in output
    assert "apiKey=REDACTED" in output
    assert record.exc_info is None  # exporters cannot retrieve the original secret


@pytest.fixture
def late_redaction_logger() -> Iterator[tuple[logging.Logger, io.StringIO]]:
    previous_factory = logging.getLogRecordFactory()
    previous_make_record = logging.Logger.makeRecord
    logger = logging.getLogger("review.future-handler")
    previous_level, previous_propagate = logger.level, logger.propagate
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        logging.Formatter("%(message)s %(custom_dimensions)s", defaults={"custom_dimensions": ""})
    )
    try:
        install_log_redaction()
        logger.addHandler(handler)  # added after installation, with no handler filter
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # only the late handler sees this record
        yield logger, stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        logging.setLogRecordFactory(previous_factory)
        logging.Logger.makeRecord = previous_make_record  # type: ignore[method-assign]


def test_future_handler_receives_redacted_exception(
    late_redaction_logger: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = late_redaction_logger
    try:
        raise RuntimeError(ERROR_URL)
    except RuntimeError:
        logger.exception("test-only failure")
    assert MARKER not in stream.getvalue()
    assert "REDACTED" in stream.getvalue()


def test_late_handler_redacts_nested_extras_and_preserves_custom_record_factory(
    late_redaction_logger: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = late_redaction_logger
    previous_factory = logging.getLogRecordFactory()
    records: list[logging.LogRecord] = []

    def custom_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = previous_factory(*args, **kwargs)
        record.__dict__["custom_factory_used"] = True
        records.append(record)
        return record

    logging.setLogRecordFactory(custom_factory)
    installed_make_record = logging.Logger.makeRecord
    install_log_redaction()
    install_log_redaction()
    assert logging.getLogRecordFactory() is custom_factory
    assert logging.Logger.makeRecord is installed_make_record
    try:
        raise RuntimeError(ERROR_URL)
    except RuntimeError:
        logger.exception(
            "provider failure",
            extra={"custom_dimensions": {"request": {"api_key": MARKER, "url": ERROR_URL}}},
        )
    assert len(records) == 1 and records[0].__dict__["custom_factory_used"]
    assert records[0].exc_info is None
    assert MARKER not in stream.getvalue()
    assert MARKER not in json.dumps(records[0].__dict__["custom_dimensions"])
    assert "REDACTED" in stream.getvalue()


@pytest.mark.parametrize(
    ("template", "arguments"),
    [
        ("provider failed apiKey=%s", (MARKER,)),
        ("provider failed %s=%s", ("apiKey", MARKER)),
        ("provider failed %s%s", ("https://example.invalid/?apiKey=", MARKER)),
        ("provider failed %(field)s=%(value)s", {"field": "apiKey", "value": MARKER}),
        ("provider failed %s", ({"request": {"api_key": MARKER, "url": ERROR_URL}},)),
    ],
)
def test_real_logger_redacts_after_interpolation_without_argument_leak(
    late_redaction_logger: tuple[logging.Logger, io.StringIO],
    template: str,
    arguments: tuple[Any, ...] | dict[str, Any],
) -> None:
    logger, stream = late_redaction_logger
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        if isinstance(arguments, dict):
            logger.error(template, arguments)
        else:
            logger.error(template, *arguments)
    assert MARKER not in stream.getvalue() + stderr.getvalue()
    assert "REDACTED" in stream.getvalue()
    assert stderr.getvalue() == ""


def test_malformed_log_call_cannot_expose_original_arguments(
    late_redaction_logger: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = late_redaction_logger
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        logger.error("provider failed apiKey=%s %d", MARKER, object())
    assert MARKER not in stream.getvalue() + stderr.getvalue()
    assert "unformattable log message: TypeError" in stream.getvalue()
    assert stderr.getvalue() == ""


def test_nested_telemetry_dimensions_are_redacted() -> None:
    record = logging.LogRecord("review-test", logging.ERROR, __file__, 1, "error", (), None)
    record.__dict__["custom_dimensions"] = {"request": {"api_key": MARKER, "url": ERROR_URL}}
    RedactSecretsFilter().filter(record)
    assert MARKER not in json.dumps(record.__dict__["custom_dimensions"])


def _record(success: bool) -> IdempotencyRecord:
    return IdempotencyRecord(
        key=model_pipeline_key(2026, NOW, "daily:test-only", 2018, 3),
        run_id="test-success" if success else "test-failure",
        started_utc=NOW,
        completed_utc=NOW,
        success=success,
        result_summary={"diagnostic": ERROR_URL},
        error=None if success else ERROR_URL,
    )


def test_failed_idempotency_memory_and_disk_records_allow_retry(tmp_path: Path) -> None:
    tracker = IdempotencyTracker(None, data_dir=tmp_path)
    failed = _record(False)
    tracker.record_completion(failed)
    assert tracker.check_existing(failed.key) is None
    assert IdempotencyTracker(None, tmp_path).check_existing(failed.key) is None
    persisted = next(tmp_path.rglob("*.json")).read_text()
    assert MARKER not in persisted and "REDACTED" in persisted
    completed = _record(True)
    tracker.record_completion(completed)
    found = IdempotencyTracker(None, tmp_path).check_existing(completed.key)
    assert found is not None and found.success and found.run_id == "test-success"


def test_transient_pipeline_failure_executes_again_then_reuses_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    def pipeline(**kwargs: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(ERROR_URL)
        return {
            "pipeline_dir": "test-only",
            "dataset_row_count": 1,
            "prediction_count": 1,
            "model_quality": "research",
        }

    monkeypatch.setattr(timers, "run_model_pipeline", pipeline)
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    args = (settings, 2026, NOW, None, "daily:test-only", False)
    with pytest.raises(RuntimeError):
        timers.run_model_pipeline_with_idempotency(*args)
    assert timers.run_model_pipeline_with_idempotency(*args)["status"] == "executed"
    assert timers.run_model_pipeline_with_idempotency(*args)["status"] == "idempotent"
    assert attempts == 2


def test_request_status_redacts_before_blob_persistence() -> None:
    container = MemoryContainer()
    result = write_status(container, "test-only", "failed", error=ERROR_URL)
    assert MARKER not in json.dumps(result)
    assert all(MARKER.encode() not in value for value in container.blobs.values())


@pytest.mark.parametrize("reset", ["key", "age", "completed"])
def test_checkpoint_reset_interruption_never_reloads_previous_rows(reset: str) -> None:
    container = MemoryContainer()
    old = TrainCheckpoint(container, 2026, "old-code", NOW)
    old.put_row("game", {"built_by": "old-code"})
    old.put_target("target", "hash", [{"built_by": "old-code"}], [])
    old.flush()
    key = "new-code" if reset == "key" else "old-code"
    current_time = NOW + timedelta(hours=7) if reset == "age" else NOW
    if reset == "completed":
        old.mark_completed("test-only")
    reset_checkpoint = TrainCheckpoint(container, 2026, key, current_time)
    assert reset_checkpoint.generation != old.generation
    # Simulate process death after state write, before rows are flushed.
    resumed = TrainCheckpoint(container, 2026, key, current_time + timedelta(seconds=1))
    assert resumed.resumed and resumed.row_count == 0
    assert resumed.get_target("target", "hash") is None


def test_checkpoint_failed_flush_cannot_resurrect_old_generation() -> None:
    container = MemoryContainer()
    old = TrainCheckpoint(container, 2026, "old-code", NOW)
    old.put_row("game", {"built_by": "old-code"})
    old.flush()
    current = TrainCheckpoint(container, 2026, "new-code", NOW)
    container.fail_rows = True
    current.put_row("game", {"built_by": "new-code"})
    current.flush()
    assert TrainCheckpoint(container, 2026, "new-code", NOW).row_count == 0


def test_checkpoint_rejects_payload_with_wrong_generation() -> None:
    container = MemoryContainer()
    checkpoint = TrainCheckpoint(container, 2026, "code", NOW)
    wrong = {"key": "code", "generation": "0" * 32, "rows": {"game": {"bad": True}}}
    path = f"{checkpoint._slot}/generations/{checkpoint.generation}/rows.pkl.gz"
    container.blobs[path] = gzip.compress(pickle.dumps(wrong))
    assert TrainCheckpoint(container, 2026, "code", NOW).row_count == 0


def test_checkpoint_truncated_target_is_recomputed() -> None:
    container = MemoryContainer()
    checkpoint = TrainCheckpoint(container, 2026, "code", NOW)
    checkpoint.put_target("target", "hash", [{"prediction": 1}], [])
    path = f"{checkpoint._slot}/generations/{checkpoint.generation}/targets/target.json.gz"
    container.blobs[path] = container.blobs[path][:12]
    assert checkpoint.get_target("target", "hash") is None


def _card(generated: datetime, kickoff: datetime) -> dict[str, Any]:
    rows = [
        {
            "game_id": "test-game",
            "segment": segment,
            "market": market,
            "away_team_id": "TEST_AWAY",
            "home_team_id": "TEST_HOME",
            "kickoff_utc": kickoff.isoformat(),
            "decision": "LEAN",
            "pick": "test-only",
            "edge": 0.05,
            "market_quote_asof_utc": (generated - timedelta(minutes=1)).isoformat(),
        }
        for segment in ("FG", "1H", "1Q")
        for market in ("spread", "total", "moneyline", "away_team_total", "home_team_total")
    ]
    return {
        "snapshot_generated_at_utc": generated.isoformat(),
        "generated_at_utc": generated.isoformat(),
        "ready": True,
        "ready_semantics": "card_published",
        "staking_policy": "PASS",
        "games": rows,
        "tracking_leans": copy.deepcopy(rows),
        "picks": copy.deepcopy(rows[:10]),
        "official_bets": [],
        "quote_window": {"max_quote_age_hours": 8},
        "human_summary": {"odds_freshness": {"status": "FRESH", "fresh_quote_count": 30}},
    }


def test_stale_card_keeps_fifteen_rows_but_expires_every_recommendation() -> None:
    payload = _card(NOW - timedelta(hours=12), NOW + timedelta(hours=2))
    original = copy.deepcopy(payload)
    served = serve_pick_card(payload, NOW, max_snapshot_age_seconds=2700)
    assert payload == original  # no modification to the persisted snapshot
    assert len(served["games"]) == 15
    assert served["pick_count"] == served["tracking_lean_count"] == 0
    assert served["snapshot_freshness"]["status"] == "STALE"
    assert served["human_summary"]["odds_freshness"]["status"] == "STALE_SNAPSHOT"
    assert all(row["decision"] == "DATA_QUALITY_BLOCK" for row in served["games"])
    assert all(row["published_decision"] == "LEAN" for row in served["games"])


def test_fresh_snapshot_expires_at_kickoff_without_waiting_for_next_build() -> None:
    payload = _card(NOW - timedelta(minutes=1), NOW + timedelta(minutes=1))
    before = serve_pick_card(payload, NOW, max_snapshot_age_seconds=2700)
    assert before["tracking_lean_count"] == 15
    after = serve_pick_card(payload, NOW + timedelta(minutes=2), max_snapshot_age_seconds=2700)
    assert after["tracking_lean_count"] == 0
    assert all("game has started" in row["reason"] for row in after["games"])


def test_fresh_snapshot_with_stale_quotes_cannot_preserve_fresh_odds_label() -> None:
    payload = _card(NOW - timedelta(minutes=1), NOW + timedelta(hours=1))
    for row in payload["games"]:
        row["market_quote_asof_utc"] = (NOW - timedelta(hours=9)).isoformat()
    served = serve_pick_card(payload, NOW, max_snapshot_age_seconds=2700)
    assert served["snapshot_freshness"]["status"] == "FRESH"
    assert served["human_summary"]["odds_freshness"]["status"] == "NO_FRESH_ODDS"
    assert served["pick_count"] == 0


def test_repeated_matchup_cannot_keep_started_projection_actionable() -> None:
    future = _card(NOW, NOW + timedelta(hours=1))
    past = _card(NOW, NOW - timedelta(hours=1))
    for row in future["games"]:
        row["kickoff_central"] = "future-test-time"
    for row in past["games"]:
        row["game_id"] = "test-past-game"
        row["kickoff_central"] = "past-test-time"
    future["games"].extend(past["games"])
    future["model_projection"] = {
        "games": [
            {
                "matchup": "TEST_AWAY @ TEST_HOME",
                "kickoff_central": kickoff,
                "projections": [{"segment": "FG", "market": "spread", "status": "ACTIONABLE"}],
            }
            for kickoff in ("past-test-time", "future-test-time")
        ]
    }
    served = serve_pick_card(future, NOW, max_snapshot_age_seconds=2700)
    games = served["model_projection"]["games"]
    assert games[0]["projections"][0]["status"] == "RESEARCH_ONLY"
    assert games[1]["projections"][0]["status"] == "ACTIONABLE"


def test_snapshot_cache_rechecks_age_on_every_read(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app as app

    clock = [NOW]

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Clock:
            return cls.fromisoformat(clock[0].isoformat())

    raw = json.dumps(_card(NOW - timedelta(minutes=44), NOW + timedelta(hours=1))).encode()
    monkeypatch.setattr(app, "datetime", Clock)
    monkeypatch.setattr(app, "_snapshot_cache", {("", ""): (time.monotonic(), raw, True)})
    assert app._load_picks_snapshot() is not None
    clock[0] += timedelta(minutes=2)
    assert app._load_picks_snapshot() is None
    stale = app._load_picks_snapshot(allow_stale=True)
    assert stale is not None and json.loads(stale)["pick_count"] == 0


@pytest.mark.parametrize("dashboard_safe", [False, True])
def test_first_cold_response_expires_games_started_during_build(
    monkeypatch: pytest.MonkeyPatch, dashboard_safe: bool
) -> None:
    import function_app as app

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Clock:
            return cls.fromisoformat(NOW.isoformat())

    card = _card(NOW - timedelta(minutes=5), NOW - timedelta(minutes=1))

    def completed_build(req: Any, *, dashboard_safe: bool) -> Any:
        return func.HttpResponse(json.dumps(card), mimetype="application/json")

    monkeypatch.setattr(app, "datetime", Clock)
    monkeypatch.setattr(app, "_load_picks_snapshot", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "_picks_response_uncached", completed_build)
    monkeypatch.setattr(app, "_picks_cache", {})
    req = func.HttpRequest(method="GET", url="https://example.invalid/picks", body=b"")
    response = app._picks_response(req, dashboard_safe=dashboard_safe)
    served = json.loads(response.get_body())
    assert served["tracking_lean_count"] == served["pick_count"] == 0
    assert all(row["decision"] == "DATA_QUALITY_BLOCK" for row in served["games"])
