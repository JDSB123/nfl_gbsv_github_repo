"""Offline model-dataset replay from explicit immutable raw payload references.

This module deliberately has no HTTP clients. A replay manifest enumerates the exact
raw objects for every provider and season; the loader verifies each content hash before
normalizing it through the normal provider parsers.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gbsv_nfl.models.dataset_sources import DatasetFetchers
from gbsv_nfl.providers.nflverse import (
    NflverseArtifact,
    NflverseScheduleIngestion,
    normalize_schedule_csv,
)
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv
from gbsv_nfl.providers.nflverse_pbp import normalize_pbp_csv
from gbsv_nfl.providers.nflverse_stats import normalize_team_week_csv
from gbsv_nfl.storage.raw import RawPayloadRef

_MANIFEST_VERSION = 1
_SHA_PATH_RE = re.compile(
    r"^raw/provider=([a-z0-9_]+)/date=(\d{4}-\d{2}-\d{2})/"
    r"sha256=([0-9a-f]{64})(?:\.[a-z0-9]+)+\.gz$"
)
_REQUIRED_SOURCES = {
    "schedule": "nflverse",
    "team_stats": "nflverse_stats",
    "injuries": "nflverse_injuries",
    "period_boxes": "nflverse_pbp",
}


@dataclass(frozen=True, slots=True)
class OfflineReplayManifest:
    """A validated, explicit mapping from seasons to immutable local payloads."""

    seasons: Mapping[int, Mapping[str, str]]


@dataclass(frozen=True, slots=True)
class VerifiedRawPayload:
    """Raw bytes and their verified content-addressed reference."""

    payload: bytes
    reference: RawPayloadRef


def load_offline_replay_manifest(path: Path) -> OfflineReplayManifest:
    """Load and validate a replay manifest without probing the filesystem."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != _MANIFEST_VERSION:
        raise ValueError(f"offline replay manifest must declare schema_version={_MANIFEST_VERSION}")
    raw_seasons = document.get("seasons")
    if not isinstance(raw_seasons, dict) or not raw_seasons:
        raise ValueError("offline replay manifest must contain at least one season")

    seasons: dict[int, dict[str, str]] = {}
    for raw_season, raw_sources in raw_seasons.items():
        try:
            season = int(raw_season)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid replay season {raw_season!r}") from error
        if season < 1920 or not isinstance(raw_sources, dict):
            raise ValueError(f"invalid replay sources for season {raw_season!r}")
        sources: dict[str, str] = {}
        for source_key, provider in _REQUIRED_SOURCES.items():
            raw_path = raw_sources.get(source_key)
            if not isinstance(raw_path, str):
                raise ValueError(f"season {season} is missing {source_key!r} raw payload")
            _validate_raw_path(raw_path, provider)
            sources[source_key] = raw_path
        extras = set(raw_sources) - set(_REQUIRED_SOURCES)
        if extras:
            raise ValueError(f"season {season} has unsupported replay sources: {sorted(extras)}")
        seasons[season] = sources
    return OfflineReplayManifest(seasons=seasons)


def build_offline_replay_fetchers(
    data_dir: Path,
    manifest: OfflineReplayManifest,
) -> DatasetFetchers:
    """Return network-free fetchers backed only by manifest-listed raw payloads."""

    def _payload(season: int, source_key: str) -> VerifiedRawPayload:
        try:
            raw_path = manifest.seasons[season][source_key]
        except KeyError as error:
            raise ValueError(
                f"offline replay has no {source_key!r} payload for season {season}"
            ) from error
        return read_verified_raw_payload(data_dir, raw_path, _REQUIRED_SOURCES[source_key])

    def schedule(season: int) -> NflverseScheduleIngestion:
        raw = _payload(season, "schedule")
        artifact = _schedule_artifact(raw)
        return NflverseScheduleIngestion(
            artifact=artifact,
            season=season,
            records=normalize_schedule_csv(raw.payload, season=season, artifact=artifact),
        )

    def team_stats(season: int) -> Any:
        return normalize_team_week_csv(_payload(season, "team_stats").payload, season=season)

    def injuries(season: int) -> Any:
        return normalize_injuries_csv(_payload(season, "injuries").payload, season=season)

    def period_boxes(season: int) -> Any:
        raw = _payload(season, "period_boxes")
        return normalize_pbp_csv(
            raw.payload,
            season=season,
            raw_payload_ref=raw.reference.relative_path,
        )

    return DatasetFetchers(
        schedule=schedule,
        team_stats=team_stats,
        injuries=injuries,
        period_boxes=period_boxes,
    )


def read_verified_raw_payload(
    data_dir: Path,
    relative_path: str,
    expected_provider: str,
) -> VerifiedRawPayload:
    """Read one declared payload, rejecting traversal, provider swaps, and hash drift."""
    provider, date_text, expected_hash = _validate_raw_path(relative_path, expected_provider)
    root = data_dir.resolve()
    candidate = (root / relative_path).resolve()
    raw_root = (root / "raw").resolve()
    if raw_root not in candidate.parents:
        raise ValueError("replay raw payload escapes data/raw")
    try:
        with gzip.open(candidate, "rb") as source:
            payload = source.read()
    except FileNotFoundError as error:
        raise ValueError(f"replay raw payload is missing: {relative_path}") from error
    except OSError as error:
        raise ValueError(f"replay raw payload cannot be decompressed: {relative_path}") from error
    actual_hash = hashlib.sha256(payload).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(
            f"replay raw payload hash mismatch for {relative_path}: "
            f"expected {expected_hash}, found {actual_hash}"
        )
    ingested_at = datetime.fromisoformat(f"{date_text}T00:00:00+00:00").astimezone(UTC)
    return VerifiedRawPayload(
        payload=payload,
        reference=RawPayloadRef(
            provider=provider,
            sha256=actual_hash,
            relative_path=relative_path,
            ingested_at_utc=ingested_at,
        ),
    )


def manifest_references(manifest: OfflineReplayManifest) -> list[dict[str, object]]:
    """Return a stable, machine-readable source list suitable for an audit report."""
    references: list[dict[str, object]] = []
    for season in sorted(manifest.seasons):
        for source_key in sorted(_REQUIRED_SOURCES):
            raw_path = manifest.seasons[season][source_key]
            _provider, _date, payload_hash = _validate_raw_path(
                raw_path, _REQUIRED_SOURCES[source_key]
            )
            references.append(
                {
                    "season": season,
                    "source": source_key,
                    "provider": _REQUIRED_SOURCES[source_key],
                    "raw_payload_ref": raw_path,
                    "sha256": payload_hash,
                }
            )
    return references


def _schedule_artifact(raw: VerifiedRawPayload) -> NflverseArtifact:
    text = raw.payload.decode("utf-8-sig", errors="strict")
    columns = tuple(next(csv.reader(io.StringIO(text, newline="")), ()))
    return NflverseArtifact(
        commit_sha=f"offline-replay-{raw.reference.sha256}",
        source_url="offline_immutable_raw_replay",
        immutable_url=raw.reference.relative_path,
        retrieved_at_utc=raw.reference.ingested_at_utc,
        sha256=raw.reference.sha256,
        commit_metadata_ref=raw.reference,
        csv_ref=raw.reference,
        columns=columns,
    )


def _validate_raw_path(relative_path: str, expected_provider: str) -> tuple[str, str, str]:
    match = _SHA_PATH_RE.fullmatch(relative_path)
    if match is None:
        raise ValueError(f"invalid content-addressed raw payload path: {relative_path!r}")
    provider, date_text, payload_hash = match.groups()
    if provider != expected_provider:
        raise ValueError(
            f"raw payload provider mismatch: expected {expected_provider!r}, found {provider!r}"
        )
    return provider, date_text, payload_hash
