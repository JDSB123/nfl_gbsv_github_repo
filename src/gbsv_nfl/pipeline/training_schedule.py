"""Training/scoring separation (2026-11-02).

Before this module the 15-minute ``model_pipeline_timer`` both scored and, when the
cached artifact was rejected (new deployment fingerprint, age), bootstrapped a full
train inline. On Nov 2 2026 that turned 18-157 s scoring ticks into 35-44 min runs
and the singleton timer skipped the ticks in between (no board refresh 6:00-7:15 PM
CST before MNF).

With decoupling enabled (default):

* ``model_pipeline_timer`` only scores. A rejected artifact is served stale (flagged)
  and a ``train`` request is queued; it never trains inline unless no artifact exists
  at all (first deployment of a season).
* ``model_train_timer`` (hourly at :20, its own ``model-train`` lease) runs the daily
  train window and queued ``train`` requests, resuming from the blob train
  checkpoint, and skips work when training inputs are unchanged.

Set ``GBSV_NFL_DECOUPLED_TRAINING=false`` to restore the previous inline behaviour.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from typing import Any

DECOUPLED_TRAINING_ENV = "GBSV_NFL_DECOUPLED_TRAINING"
MODEL_TRAIN_LOCK_SCOPE = "model-train"
SCORING_REQUEST_MODES = frozenset({"predict"})
TRAINING_REQUEST_MODES = frozenset({"train"})


# Stack B (this module's training plus run_model_pipeline scoring) is retired from
# production (docs/decisions/ADR_RETIRE_STACK_B.md): the card and readiness read only the
# board. Off unless explicitly re-enabled; GBSV_NFL_STACK_B_ENABLED=true restores the
# daily/kickoff/refresh pipeline runs, the train timer and train/predict requests without
# a code change (rollback).
STACK_B_ENV = "GBSV_NFL_STACK_B_ENABLED"


def stack_b_enabled() -> bool:
    raw = os.environ.get(STACK_B_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def decoupled_training_enabled() -> bool:
    raw = os.environ.get(DECOUPLED_TRAINING_ENV, "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _game(record: Any) -> Any:
    return getattr(record, "game", record)


def _is_final(record: Any) -> bool:
    status = str(getattr(_game(record), "status", "") or "").lower()
    status = status.rsplit(".", 1)[-1]
    return status == "final" or (
        getattr(record, "home_score", None) is not None
        and getattr(record, "away_score", None) is not None
    )


def final_game_ids(records: Iterable[Any]) -> frozenset[str]:
    """Game ids whose result is in the schedule (final status or both scores)."""
    out: set[str] = set()
    for record in records:
        game_id = getattr(_game(record), "game_id", None)
        if game_id and _is_final(record):
            out.add(str(game_id))
    return frozenset(out)


def training_input_signature(checkpoint_key: str, records: Iterable[Any]) -> str:
    """Digest of what a train consumes that can change between trains.

    Model code fingerprint, input policy and train window (all in the checkpoint
    key) plus every completed game's final score. Unchanged signature + a current
    artifact => ``model_train_timer`` skips the retrain.
    """
    finals = []
    for record in records:
        game_id = getattr(_game(record), "game_id", None)
        if game_id and _is_final(record):
            finals.append(
                (
                    str(game_id),
                    getattr(record, "home_score", None),
                    getattr(record, "away_score", None),
                )
            )
    payload = json.dumps(
        {"key": checkpoint_key, "finals": sorted(finals, key=lambda f: f[0])},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
