"""Historical backfill store isolation: lease, ETag-conditional sync, live store untouched."""

import itertools
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, cast
from unittest.mock import MagicMock, patch

import pytest
from azure.core import MatchConditions
from azure.core.exceptions import (
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)
from pydantic import SecretStr
from typer.testing import CliRunner

from gbsv_nfl.cli_historical import app
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.storage.historical_sync import (
    HISTORICAL_LOCK_BLOB,
    HISTORICAL_STORE_BLOB,
    LIVE_STORE_BLOB,
    HistoricalStoreBlobSync,
    HistoricalStoreConflictError,
    HistoricalStoreSyncError,
)
from gbsv_nfl.storage.observations import HistoricalObservationStore

_etags = itertools.count(1)


class FakeLease:
    def __init__(self) -> None:
        self.id = "lease-0001"
        self.renewals = 0
        self.released = False
        self.fail_renew = False

    def renew(self) -> None:
        if self.fail_renew:
            raise RuntimeError("lease expired")
        self.renewals += 1

    def release(self) -> None:
        self.released = True


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, tuple[bytes, str]] = {}
        self.accessed: set[str] = set()
        self.leases: list[FakeLease] = []
        self.metadata: dict[str, dict[str, str]] = {}
        self.downloads = 0
        self.upload_payload_types: list[type] = []

    def get_blob_client(self, blob_name: str) -> "FakeBlobClient":
        self.accessed.add(blob_name)
        return FakeBlobClient(self, blob_name)


class FakeBlobClient:
    def __init__(self, container: FakeContainer, name: str) -> None:
        self.container = container
        self.blob_name = name

    def get_blob_properties(self) -> SimpleNamespace:
        if self.blob_name not in self.container.blobs:
            raise ResourceNotFoundError("missing")
        return SimpleNamespace(
            etag=self.container.blobs[self.blob_name][1],
            size=len(self.container.blobs[self.blob_name][0]),
            metadata=dict(self.container.metadata.get(self.blob_name, {})),
        )

    def set_blob_metadata(self, metadata: dict[str, str], lease: object = None) -> None:
        # DistributedLock heartbeat (main): metadata only, never touches content/ETag.
        self.container.metadata[self.blob_name] = dict(metadata)

    def download_blob(self, max_concurrency: int = 1) -> SimpleNamespace:
        if self.blob_name not in self.container.blobs:
            raise ResourceNotFoundError("missing")
        self.container.downloads += 1
        data, etag = self.container.blobs[self.blob_name]

        def _readall() -> bytes:
            raise AssertionError("historical store must be streamed, not read into memory")

        def _readinto(stream: BinaryIO) -> int:
            return stream.write(data)

        return SimpleNamespace(
            readall=_readall, readinto=_readinto, properties=SimpleNamespace(etag=etag)
        )

    def upload_blob(
        self,
        data: bytes | BinaryIO,
        *,
        overwrite: bool = False,
        etag: str | None = None,
        match_condition: MatchConditions | None = None,
        metadata: dict[str, str] | None = None,
        length: int | None = None,
        max_concurrency: int = 1,
    ) -> dict[str, Any]:
        if self.blob_name == HISTORICAL_STORE_BLOB:
            self.container.upload_payload_types.append(type(data))
        if not isinstance(data, bytes):
            data = data.read()
        current = self.container.blobs.get(self.blob_name)
        if current is not None and not overwrite:
            raise ResourceExistsError("exists")
        if match_condition is MatchConditions.IfNotModified and (
            current is None or current[1] != etag
        ):
            raise ResourceModifiedError("etag mismatch")
        new_etag = f'"etag-{next(_etags)}"'
        self.container.blobs[self.blob_name] = (bytes(data), new_etag)
        return {"etag": new_etag}

    def acquire_lease(self, duration: int) -> FakeLease:
        assert duration == 60
        lease = FakeLease()
        self.container.leases.append(lease)
        return lease


def _local(tmp_path: Path) -> Path:
    return HistoricalObservationStore(tmp_path).path


def test_open_downloads_with_etag_and_sync_is_conditional(tmp_path: Path) -> None:
    container = FakeContainer()
    container.blobs[HISTORICAL_STORE_BLOB] = (b"remote", '"etag-remote"')
    sync = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert sync.open() is True
    try:
        assert _local(tmp_path).read_bytes() == b"remote"
        assert sync.etag == '"etag-remote"'
        _local(tmp_path).write_bytes(b"local-v2")
        sync.sync()
        assert container.blobs[HISTORICAL_STORE_BLOB][0] == b"local-v2"
        # Someone else writes: our next conditional upload must refuse.
        container.blobs[HISTORICAL_STORE_BLOB] = (b"other", '"etag-other"')
        with pytest.raises(HistoricalStoreConflictError):
            sync.sync()
        assert container.blobs[HISTORICAL_STORE_BLOB][0] == b"other"
    finally:
        sync.close()
    assert container.leases[0].released
    assert LIVE_STORE_BLOB not in container.accessed


def test_transfers_stream_through_files_not_bytes(tmp_path: Path) -> None:
    container = FakeContainer()
    container.blobs[HISTORICAL_STORE_BLOB] = (b"remote-store", '"etag-remote"')
    sync = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert sync.open() is True
    try:
        assert _local(tmp_path).read_bytes() == b"remote-store"
        assert not _local(tmp_path).with_name(_local(tmp_path).name + ".download").exists()
        _local(tmp_path).write_bytes(b"grown-store")
        assert sync.sync() == len(b"grown-store")
        assert container.upload_payload_types and bytes not in container.upload_payload_types
        assert container.blobs[HISTORICAL_STORE_BLOB][0] == b"grown-store"
    finally:
        sync.close()


def test_resume_skips_download_when_local_matches_blob(tmp_path: Path) -> None:
    container = FakeContainer()
    container.blobs[HISTORICAL_STORE_BLOB] = (b"v1", '"etag-v1"')
    first = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    first.open()
    _local(tmp_path).write_bytes(b"v2-local")
    first.sync()
    first.close()
    assert container.downloads == 1
    synced_etag = container.blobs[HISTORICAL_STORE_BLOB][1]

    resumed = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert resumed.open() is True
    resumed.close()
    assert container.downloads == 1  # same size and ETag: no re-download
    assert resumed.etag == synced_etag

    # Unsynced local growth (e.g. a killed run) no longer matches: download again.
    _local(tmp_path).write_bytes(b"v2-local-plus-unsynced")
    again = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert again.open() is True
    again.close()
    assert container.downloads == 2
    assert _local(tmp_path).read_bytes() == b"v2-local"

    # Blob changed elsewhere with the same size: ETag mismatch forces a download.
    container.blobs[HISTORICAL_STORE_BLOB] = (b"v3-other", '"etag-other"')
    other = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert other.open() is True
    other.close()
    assert container.downloads == 3
    assert _local(tmp_path).read_bytes() == b"v3-other"
    assert other.etag == '"etag-other"'


def test_first_sync_creates_only_if_absent(tmp_path: Path) -> None:
    container = FakeContainer()
    sync = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=60)
    assert sync.open() is False
    try:
        _local(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        _local(tmp_path).write_bytes(b"fresh")
        container.blobs[HISTORICAL_STORE_BLOB] = (b"raced", '"etag-raced"')
        with pytest.raises(HistoricalStoreConflictError):
            sync.sync()
        assert container.blobs[HISTORICAL_STORE_BLOB][0] == b"raced"
    finally:
        sync.close()


def test_lease_is_renewed_in_background_and_loss_blocks_sync(tmp_path: Path) -> None:
    container = FakeContainer()
    sync = HistoricalStoreBlobSync(container, _local(tmp_path), renew_interval_seconds=0.02)
    sync.open()
    try:
        lease = container.leases[0]
        deadline = time.monotonic() + 2
        while lease.renewals < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lease.renewals >= 2
        lease.fail_renew = True
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            renewer = cast(Any, sync)._renewer
            if renewer.error is not None:
                break
            time.sleep(0.01)
        _local(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        _local(tmp_path).write_bytes(b"x")
        with pytest.raises(HistoricalStoreSyncError, match="lost historical store lease"):
            sync.sync()
    finally:
        sync.close()


def test_refuses_live_store_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        HistoricalStoreBlobSync(FakeContainer(), tmp_path / "silver" / "odds_observations.sqlite3")


def _record(kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id="game-1",
        season=2025,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2025, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2025, 8, 20, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def test_execute_never_touches_live_store(tmp_path: Path) -> None:
    """End-to-end execute: only the historical blob/lock are used; live store untouched."""
    kickoff = datetime(2025, 9, 14, 17, 0, tzinfo=UTC)
    live_local = tmp_path / "silver" / "odds_observations.sqlite3"
    live_local.parent.mkdir(parents=True)
    live_local.write_bytes(b"LIVE-SENTINEL")
    container = FakeContainer()
    container.blobs[LIVE_STORE_BLOB] = (b"LIVE-BLOB", '"etag-live"')

    event = {
        "id": "event-1",
        "home_team": "Seattle Seahawks",
        "away_team": "New England Patriots",
        "commence_time": "2025-09-14T17:00:00Z",
        "bookmakers": [
            {
                "key": "draftkings",
                "last_update": "2025-09-14T16:40:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2025-09-14T16:40:00Z",
                        "outcomes": [
                            {"name": "Seattle Seahawks", "price": 1.8},
                            {"name": "New England Patriots", "price": 2.1},
                        ],
                    }
                ],
            }
        ],
    }
    adapter = MagicMock()
    adapter.fetch_historical_odds.return_value = ProviderResponse(
        200, {"timestamp": "x", "data": [event]}, {"x-requests-last": "30"}, "raw/x.json"
    )
    settings = SimpleNamespace(the_odds_api_key=SecretStr("k"), gbsv_nfl_data_dir=tmp_path)
    schedules = MagicMock()
    schedules.return_value.fetch.return_value = SimpleNamespace(records=(_record(kickoff),))
    with (
        patch("gbsv_nfl.cli_historical.get_settings", return_value=settings),
        patch("gbsv_nfl.cli_historical.TheOddsApi", return_value=adapter),
        patch("gbsv_nfl.cli_historical.NflverseSchedules", schedules),
        patch("gbsv_nfl.cli_historical.AzureBlobContainer", return_value=container),
    ):
        result = CliRunner().invoke(
            app,
            [
                "execute",
                "--seasons",
                "2025",
                "--regions",
                "us",
                "--cadence",
                "T-10m",
                "--markets-scope",
                "main",
                "--yes",
                "--sync-interval",
                "1",
            ],
        )
    assert result.exit_code == 0, result.output
    assert container.accessed <= {HISTORICAL_STORE_BLOB, HISTORICAL_LOCK_BLOB}
    assert container.blobs[LIVE_STORE_BLOB] == (b"LIVE-BLOB", '"etag-live"')
    assert live_local.read_bytes() == b"LIVE-SENTINEL"
    assert container.leases and all(lease.released for lease in container.leases)
    uploaded = tmp_path / "check.sqlite3"
    uploaded.write_bytes(container.blobs[HISTORICAL_STORE_BLOB][0])
    connection = sqlite3.connect(uploaded)
    try:
        sources = {
            row[0]
            for row in connection.execute(
                "SELECT json_extract(observation_json, '$.source') FROM odds_observations"
            )
        }
        ledger = connection.execute("SELECT COUNT(*) FROM historical_snapshot_ledger").fetchone()
    finally:
        connection.close()
    assert sources == {"odds_api_historical"}
    assert ledger == (1,)
    assert '"credits_spent": 30' in result.output
