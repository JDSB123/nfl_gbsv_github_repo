"""Immutable, content-addressed local raw payload persistence."""

import gzip
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast


@dataclass(frozen=True, slots=True)
class RawPayloadRef:
    provider: str
    sha256: str
    relative_path: str
    ingested_at_utc: datetime


class RawObjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def persist(self, provider: str, payload: Any, ingested_at_utc: datetime) -> RawPayloadRef:
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self.persist_bytes(provider, serialized, ingested_at_utc, suffix=".json")

    def persist_bytes(
        self,
        provider: str,
        payload: bytes,
        ingested_at_utc: datetime,
        *,
        suffix: str,
    ) -> RawPayloadRef:
        offset = ingested_at_utc.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("ingestion timestamp must be UTC-aware")
        if not provider or any(character in provider for character in "/\\"):
            raise ValueError("provider must be a non-empty path-safe name")
        if not suffix.startswith(".") or not suffix[1:].isalnum():
            raise ValueError("suffix must be a simple file extension")
        digest = hashlib.sha256(payload).hexdigest()
        relative = Path(
            "raw",
            f"provider={provider}",
            f"date={ingested_at_utc.date().isoformat()}",
            f"sha256={digest}{suffix}.gz",
        )
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix(".tmp")
            with (
                temporary.open("wb") as file_object,
                gzip.GzipFile(fileobj=file_object, mode="wb", mtime=0) as output,
            ):
                output.write(payload)
            temporary.replace(destination)
        return RawPayloadRef(provider, digest, relative.as_posix(), ingested_at_utc)

    def read_bytes(self, reference: RawPayloadRef) -> bytes:
        with gzip.open(self.root / reference.relative_path, "rb") as source:
            payload = source.read()
        if hashlib.sha256(payload).hexdigest() != reference.sha256:
            raise ValueError("raw payload hash mismatch")
        return payload

    def read(self, reference: RawPayloadRef) -> Any:
        return cast(Any, json.loads(self.read_bytes(reference)))
