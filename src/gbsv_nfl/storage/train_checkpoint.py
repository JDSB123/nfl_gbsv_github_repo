"""Resumable training: a time budget plus blob checkpoints for the daily train.

Flex Consumption drains the instance running a long timer execution a few minutes
after it starts (scale-in) and stops it 60 minutes later, whatever functionTimeout
says (seen 2026-10-18/19: drain at +2..10 min, kill at drain+60 min, no exception,
nothing written). A train that needs more than that never finished, and every
retry started from zero.

``TrainBudget`` bounds one invocation's work; ``TrainCheckpoint`` keeps the
finished current-season feature rows and per-target predictions in blob storage
so the next invocation resumes instead of restarting. When the budget runs out the
pipeline raises ``TrainDeferred`` at a safe boundary (after a game, before a
target), the timer records a deferral and the next tick continues.

Layout (container gbsv-nfl-data), one slot per season:
    predictions-cache/v2/season-<s>/train-checkpoint/state.json
    predictions-cache/v2/season-<s>/train-checkpoint/generations/<id>/rows.pkl.gz
    predictions-cache/v2/season-<s>/train-checkpoint/generations/<id>/targets/<target>.json.gz

The slot is keyed by model code fingerprint, input policy and train window, so a
deploy or policy change never resumes from rows built by other code. Rows older
than ``MAX_CHECKPOINT_AGE`` are rebuilt.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

CHECKPOINT_PREFIX = "predictions-cache/v2"
DEFAULT_TRAIN_BUDGET_MINUTES = 40.0
TRAIN_BUDGET_ENV = "GBSV_NFL_TRAIN_BUDGET_MINUTES"
MAX_CHECKPOINT_AGE = timedelta(hours=6)
# Rows of games that were already final when a *completed* train built them are
# reused by the next train with the same key (same model code, policy and window):
# their pre-event features and outcomes do not change, and rebuilding all of them
# took ~20 min of every 35-45 min train on 2026-11-02.
MAX_COMPLETED_ROW_REUSE_AGE = timedelta(days=7)
MAX_TRAIN_ATTEMPTS = 6
ROW_FLUSH_INTERVAL_SECONDS = 60.0
CHECKPOINT_SCHEMA_VERSION = 2
_GENERATION = re.compile(r"^[0-9a-f]{32}$")


class TrainDeferred(Exception):
    """Raised when the invocation's train budget is spent; work so far is checkpointed."""

    def __init__(self, stage: str, attempt: int, detail: str = "") -> None:
        self.stage = stage
        self.attempt = attempt
        self.detail = detail
        super().__init__(f"train deferred at {stage} (attempt {attempt}) {detail}".strip())


@dataclass
class TrainBudget:
    """Wall-clock budget for one invocation (monotonic). ``minutes <= 0`` disables it."""

    minutes: float
    started: float = field(default_factory=time.monotonic)

    @classmethod
    def from_environment(cls) -> TrainBudget:
        raw = os.environ.get(TRAIN_BUDGET_ENV, "").strip()
        try:
            minutes = float(raw) if raw else DEFAULT_TRAIN_BUDGET_MINUTES
        except ValueError:
            logger.warning("Invalid %s=%r; using %s", TRAIN_BUDGET_ENV, raw, "default")
            minutes = DEFAULT_TRAIN_BUDGET_MINUTES
        return cls(minutes=minutes)

    @property
    def enabled(self) -> bool:
        return self.minutes > 0

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    def expired(self) -> bool:
        return self.enabled and self.elapsed_s() >= self.minutes * 60

    def remaining_s(self) -> float:
        """Seconds left (infinite when disabled)."""
        if not self.enabled:
            return float("inf")
        return self.minutes * 60 - self.elapsed_s()


def _slot(season: int) -> str:
    return f"{CHECKPOINT_PREFIX}/season-{season}/train-checkpoint"


class TrainCheckpoint:
    """Blob-backed rows/targets checkpoint for one season's training run."""

    def __init__(
        self,
        container: Any,
        season: int,
        key: str,
        now_utc: datetime,
        *,
        max_age: timedelta = MAX_CHECKPOINT_AGE,
        final_game_ids: frozenset[str] | None = None,
    ) -> None:
        self._container = container
        self.season = season
        self.key = key
        self.generation = uuid.uuid4().hex
        self._slot = _slot(season)
        self._rows: dict[str, dict[str, Any]] = {}
        self._rows_dirty = False
        self._last_flush = time.monotonic()
        self.attempt = 1
        self.resumed = False
        self.created_utc = now_utc
        self.final_game_ids = final_game_ids
        self.reused_final_rows = 0
        self._load(now_utc, max_age)

    # -- state -------------------------------------------------------------------------
    def _download(self, name: str) -> bytes | None:
        try:
            data: bytes | None = self._container.download_blob(f"{self._slot}/{name}")
            return data
        except Exception:
            logger.warning("train checkpoint: read failed for %s", name, exc_info=True)
            return None

    def _upload(self, name: str, data: bytes) -> bool:
        try:
            self._container.upload_blob(f"{self._slot}/{name}", data)
            return True
        except Exception:
            logger.warning("train checkpoint: write failed for %s", name, exc_info=True)
            return False

    def _load(self, now_utc: datetime, max_age: timedelta) -> None:
        raw = self._download("state.json")
        state: dict[str, Any] = {}
        if raw:
            try:
                loaded_state = json.loads(raw)
                if isinstance(loaded_state, dict):
                    state = loaded_state
            except (ValueError, TypeError):
                state = {}
        reason = None
        if not state:
            reason = "no checkpoint"
        elif (
            state.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or not _GENERATION.fullmatch(str(state.get("generation", "")))
            or state.get("season") != self.season
        ):
            reason = "checkpoint generation unavailable or incompatible"
        elif state.get("key") != self.key:
            reason = "different model code/policy"
        elif state.get("completed"):
            reason = "previous run completed"
        else:
            try:
                created = datetime.fromisoformat(str(state["created_utc"]))
            except (KeyError, ValueError):
                created = None
            if (
                created is None
                or created.utcoffset() is None
                or not timedelta(0) <= now_utc - created <= max_age
            ):
                reason = "checkpoint too old"
            else:
                self.created_utc = created
        if reason is None:
            self.generation = str(state["generation"])
            self.attempt = int(state.get("attempts", 1)) + 1
            rows_raw = self._download(self._generation_path("rows.pkl.gz"))
            if rows_raw:
                try:
                    loaded = pickle.loads(gzip.decompress(rows_raw))  # own blob
                    if (
                        isinstance(loaded, dict)
                        and loaded.get("generation") == self.generation
                        and loaded.get("key") == self.key
                        and isinstance(loaded.get("rows"), dict)
                    ):
                        self._rows = loaded["rows"]
                except Exception:
                    logger.warning("train checkpoint: rows unreadable; rebuilding", exc_info=True)
                    self._rows = {}
            self.resumed = True
            logger.info(
                "TRAIN_CHECKPOINT_RESUME: season=%d attempt=%d rows=%d targets=%s created=%s",
                self.season,
                self.attempt,
                len(self._rows),
                sorted(state.get("targets", {})),
                self.created_utc.isoformat(),
            )
        else:
            logger.info(
                "TRAIN_CHECKPOINT_NEW: season=%d key=%s reason=%s", self.season, self.key, reason
            )
            if reason == "previous run completed":
                self._carry_completed_final_rows(state, now_utc)
            state = {}
        self._state: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "generation": self.generation,
            "key": self.key,
            "season": self.season,
            "created_utc": self.created_utc.isoformat(),
            "attempts": self.attempt,
            "completed": False,
            "targets": dict(state.get("targets", {})) if self.resumed else {},
        }
        if not self.resumed:
            self._rows_dirty = True
        self._save_state()

    def _carry_completed_final_rows(self, state: dict[str, Any], now_utc: datetime) -> None:
        """Seed a new generation with rows of games final in a completed same-key run."""
        if not self.final_game_ids:
            return
        previous_final = state.get("final_game_ids")
        generation = str(state.get("generation", ""))
        if not isinstance(previous_final, list) or not _GENERATION.fullmatch(generation):
            return
        try:
            completed = datetime.fromisoformat(
                str(state.get("completed_utc") or state.get("updated_utc"))
            )
        except ValueError:
            return
        if completed.utcoffset() is None or not (
            timedelta(0) <= now_utc - completed <= MAX_COMPLETED_ROW_REUSE_AGE
        ):
            return
        reusable = set(previous_final) & set(self.final_game_ids)
        if not reusable:
            return
        raw = self._download(f"generations/{generation}/rows.pkl.gz")
        if not raw:
            return
        try:
            loaded = pickle.loads(gzip.decompress(raw))  # own blob
        except Exception:
            logger.warning("train checkpoint: completed rows unreadable", exc_info=True)
            return
        if (
            not isinstance(loaded, dict)
            or loaded.get("generation") != generation
            or loaded.get("key") != self.key
            or not isinstance(loaded.get("rows"), dict)
        ):
            return
        rows = {gid: row for gid, row in loaded["rows"].items() if gid in reusable}
        self._rows = rows
        self.reused_final_rows = len(rows)
        logger.info(
            "TRAIN_CHECKPOINT_REUSE_FINAL_ROWS: season=%d rows=%d from_generation=%s",
            self.season,
            len(rows),
            generation,
        )

    def _generation_path(self, name: str) -> str:
        """A new state can never reference payloads left by a previous run."""
        return f"generations/{self.generation}/{name}"

    def _save_state(self) -> None:
        self._state["updated_utc"] = datetime.now(UTC).isoformat()
        self._state["row_count"] = len(self._rows)
        self._upload("state.json", json.dumps(self._state, indent=2).encode("utf-8"))

    # -- rows --------------------------------------------------------------------------
    @property
    def row_count(self) -> int:
        return len(self._rows)

    def get_row(self, game_id: str) -> dict[str, Any] | None:
        row = self._rows.get(game_id)
        return dict(row) if row is not None else None

    def put_row(self, game_id: str, row: dict[str, Any]) -> None:
        self._rows[game_id] = dict(row)
        self._rows_dirty = True
        if time.monotonic() - self._last_flush >= ROW_FLUSH_INTERVAL_SECONDS:
            self.flush()

    def flush(self) -> None:
        if not self._rows_dirty:
            return
        envelope = {"generation": self.generation, "key": self.key, "rows": self._rows}
        payload = gzip.compress(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL), 6)
        if self._upload(self._generation_path("rows.pkl.gz"), payload):
            self._rows_dirty = False
            self._last_flush = time.monotonic()
            self._save_state()

    # -- targets -----------------------------------------------------------------------
    def get_target(
        self, target: str, data_hash: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
        meta = self._state["targets"].get(target)
        if not meta or meta.get("training_data_hash") != data_hash:
            return None
        raw = self._download(self._generation_path(f"targets/{target}.json.gz"))
        if not raw:
            return None
        try:
            body = json.loads(gzip.decompress(raw))
        except (ValueError, OSError, TypeError, EOFError):
            return None
        if (
            not isinstance(body, dict)
            or body.get("training_data_hash") != data_hash
            or body.get("generation") != self.generation
            or body.get("key") != self.key
            or not isinstance(body.get("predictions"), list)
        ):
            return None
        return list(body["predictions"]), list(body.get("fold_skips", []))

    def put_target(
        self,
        target: str,
        data_hash: str,
        predictions: list[dict[str, Any]],
        fold_skips: list[dict[str, Any]],
    ) -> None:
        body = {
            "generation": self.generation,
            "key": self.key,
            "training_data_hash": data_hash,
            "predictions": predictions,
            "fold_skips": fold_skips,
        }
        raw = gzip.compress(json.dumps(body, allow_nan=False, default=str).encode("utf-8"), 6)
        if self._upload(self._generation_path(f"targets/{target}.json.gz"), raw):
            self._state["targets"][target] = {
                "training_data_hash": data_hash,
                "prediction_count": len(predictions),
            }
            self._save_state()

    def mark_completed(
        self,
        run_id: str,
        *,
        input_signature: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        self._state["completed"] = True
        self._state["completed_run_id"] = run_id
        # Prefer an injected clock so reuse-age checks stay deterministic under tests.
        self._state["completed_utc"] = (now_utc or datetime.now(UTC)).isoformat()
        if input_signature is not None:
            self._state["input_signature"] = input_signature
        if self.final_game_ids is not None:
            self._state["final_game_ids"] = sorted(self.final_game_ids)
        self._save_state()


def read_checkpoint_state(container: Any, season: int) -> dict[str, Any] | None:
    """The season's train-checkpoint ``state.json`` (None when absent/unreadable)."""
    try:
        raw = container.download_blob(f"{_slot(season)}/state.json")
    except Exception:
        logger.warning("train checkpoint: state read failed", exc_info=True)
        return None
    if not raw:
        return None
    try:
        state = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return state if isinstance(state, dict) else None
