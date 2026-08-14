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
        offset = ingested_at_utc.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("ingestion timestamp must be UTC-aware")
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(serialized).hexdigest()
        relative = Path(
            "raw",
            f"provider={provider}",
            f"date={ingested_at_utc.date().isoformat()}",
            f"sha256={digest}.json.gz",
        )
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix(".tmp")
            with (
                temporary.open("wb") as file_object,
                gzip.GzipFile(fileobj=file_object, mode="wb", mtime=0) as output,
            ):
                output.write(serialized)
            temporary.replace(destination)
        return RawPayloadRef(provider, digest, relative.as_posix(), ingested_at_utc)

    def read(self, reference: RawPayloadRef) -> Any:
        with gzip.open(self.root / reference.relative_path, "rb") as source:
            serialized = source.read()
        if hashlib.sha256(serialized).hexdigest() != reference.sha256:
            raise ValueError("raw payload hash mismatch")
        return cast(Any, json.loads(serialized))
