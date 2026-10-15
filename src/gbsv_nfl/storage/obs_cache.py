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
        self._known: set[str] | None = None

    def _cached_names(self) -> set[str] | None:
        """List the cache prefix once so misses cost no per-game GET (404)."""
        if self._known is None and self._container is not None:
            try:
                client = getattr(self._container, "container_client", None)
                if client is not None and hasattr(client, "list_blobs"):
                    names = (b.name for b in client.list_blobs(name_starts_with=CACHE_PREFIX))
                else:
                    names = (n for n in self._container.list_blobs() if n.startswith(CACHE_PREFIX))
                self._known = {n for n in names if n}
            except Exception:
                logger.warning(
                    "observation cache listing failed; falling back to GETs", exc_info=True
                )
                return None
        return self._known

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
        known = self._cached_names()
        if known is not None and _blob_name(game_id) not in known:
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
            if self._known is not None:
                self._known.add(_blob_name(game_id))
        except Exception:
            logger.warning("observation cache write failed for %s", game_id, exc_info=True)
