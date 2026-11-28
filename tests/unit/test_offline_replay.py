from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from gbsv_nfl.models.offline_replay import (
    OfflineReplayManifest,
    build_offline_replay_fetchers,
    manifest_references,
    read_verified_raw_payload,
)


def _write_raw_payload(
    data_dir: Path,
    *,
    provider: str,
    payload: bytes,
    date: str = "2026-10-05",
) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    relative_path = f"raw/provider={provider}/date={date}/sha256={digest}.csv.gz"
    destination = data_dir / relative_path
    destination.parent.mkdir(parents=True)
    with destination.open("wb") as target, gzip.GzipFile(
        fileobj=target, mode="wb", mtime=0
    ) as compressed:
        compressed.write(payload)
    return relative_path


def test_read_verified_raw_payload_checks_declared_content_hash(tmp_path: Path) -> None:
    raw_path = _write_raw_payload(tmp_path, provider="nflverse", payload=b"schedule")

    result = read_verified_raw_payload(tmp_path, raw_path, "nflverse")

    assert result.payload == b"schedule"
    assert result.reference.sha256 == hashlib.sha256(b"schedule").hexdigest()
    assert result.reference.relative_path == raw_path


def test_read_verified_raw_payload_rejects_provider_swap(tmp_path: Path) -> None:
    raw_path = _write_raw_payload(tmp_path, provider="nflverse", payload=b"schedule")

    with pytest.raises(ValueError, match="provider mismatch"):
        read_verified_raw_payload(tmp_path, raw_path, "nflverse_stats")


def test_offline_fetchers_use_only_manifest_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {
        "schedule": _write_raw_payload(tmp_path, provider="nflverse", payload=b"schedule"),
        "team_stats": _write_raw_payload(tmp_path, provider="nflverse_stats", payload=b"stats"),
        "injuries": _write_raw_payload(
            tmp_path, provider="nflverse_injuries", payload=b"injuries"
        ),
        "period_boxes": _write_raw_payload(tmp_path, provider="nflverse_pbp", payload=b"pbp"),
    }
    manifest = OfflineReplayManifest(seasons={2026: paths})

    monkeypatch.setattr(
        "gbsv_nfl.models.offline_replay.normalize_schedule_csv",
        lambda payload, *, season, artifact: (payload, season, artifact.csv_ref.relative_path),
    )
    monkeypatch.setattr(
        "gbsv_nfl.models.offline_replay.normalize_team_week_csv",
        lambda payload, *, season: (payload, season),
    )
    monkeypatch.setattr(
        "gbsv_nfl.models.offline_replay.normalize_injuries_csv",
        lambda payload, *, season: (payload, season),
    )
    monkeypatch.setattr(
        "gbsv_nfl.models.offline_replay.normalize_pbp_csv",
        lambda payload, *, season, raw_payload_ref: (payload, season, raw_payload_ref),
    )

    fetchers = build_offline_replay_fetchers(tmp_path, manifest)

    assert fetchers.schedule(2026).records[0:2] == (b"schedule", 2026)
    assert fetchers.team_stats(2026) == (b"stats", 2026)
    assert fetchers.injuries(2026) == (b"injuries", 2026)
    assert fetchers.period_boxes(2026) == (b"pbp", 2026, paths["period_boxes"])
    assert manifest_references(manifest) == [
        {
            "season": 2026,
            "source": source,
            "provider": provider,
            "raw_payload_ref": paths[source],
            "sha256": paths[source].split("sha256=")[1].split(".")[0],
        }
        for source, provider in [
            ("injuries", "nflverse_injuries"),
            ("period_boxes", "nflverse_pbp"),
            ("schedule", "nflverse"),
            ("team_stats", "nflverse_stats"),
        ]
    ]
