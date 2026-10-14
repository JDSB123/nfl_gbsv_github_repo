"""Blob cache of pre-kickoff quotes for completed games.

Training rebuilds features for every 2026 game on each run. Re-reading the
full JSON rows from Azure SQL was IO-bound (~30 min on GP_S_Gen5_1). Quotes
that matter for a completed game are immutable after kickoff, so they are
cached once per game as gzip JSON lines and read back on later runs.
"""

from __future__ import annotations

import gzip
import logging
from collections.abc import Iterable

from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.storage.blob_sync import BlobContainer, open_container

logger = logging.getLogger(__name__)

CACHE_PREFIX = "cache/obs-by-game/v1/"


def _blob_name(game_id: str) -> str:
    return f"{CACHE_PREFIX}{game_id}.jsonl.gz"


class GameObservationCache:
    def __init__(self, container: BlobContainer | None) -> None:
        self._container = container
        self.hits = 0
        self.writes = 0

    @classmethod
    def from_environment(cls) -> GameObservationCache:
        try:
            return cls(open_container())
        except Exception:
            logger.warning("observation cache disabled: blob container unavailable", exc_info=True)
            return cls(None)

    def get(self, game_id: str) -> list[OddsObservation] | None:
        if self._container is None:
            return None
        try:
            payload = self._container.download_blob(_blob_name(game_id))
        except Exception:
            logger.warning("observation cache read failed for %s", game_id, exc_info=True)
            return None
        if payload is None:
            return None
        lines = gzip.decompress(payload).decode("utf-8").splitlines()
        self.hits += 1
        return [OddsObservation.model_validate_json(line) for line in lines if line]

    def put(self, game_id: str, observations: Iterable[OddsObservation]) -> None:
        if self._container is None:
            return
        body = "\n".join(obs.model_dump_json() for obs in observations)
        if not body:
            return
        try:
            self._container.upload_blob(
                _blob_name(game_id), gzip.compress(body.encode("utf-8"), compresslevel=6)
            )
            self.writes += 1
        except Exception:
            logger.warning("observation cache write failed for %s", game_id, exc_info=True)
