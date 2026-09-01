from collections.abc import Iterator
from pathlib import Path

from gbsv_nfl.storage.blob_sync import (
    LATEST_BOARD_BLOB,
    hydrate_data_dir,
    hydrate_latest_board,
    persist_data_dir,
)


class MemoryContainer:
    def __init__(self, blobs: dict[str, bytes] | None = None) -> None:
        self.blobs: dict[str, bytes] = dict(blobs or {})

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def list_blobs(self) -> Iterator[str]:
        return iter(self.blobs)


def test_hydrate_latest_board_noops_without_container(tmp_path: Path) -> None:
    assert hydrate_latest_board(tmp_path, container=None) is False
    assert not (tmp_path / LATEST_BOARD_BLOB).exists()


def test_hydrate_and_persist_roundtrip(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "predictions").mkdir(parents=True)
    (source / "silver").mkdir(parents=True)
    (source / "predictions" / "latest.json").write_text('{"run_id":"x"}', encoding="utf-8")
    (source / "silver" / "odds_observations.sqlite3").write_bytes(b"sqlite")
    (source / "ignore.tmp").write_text("nope", encoding="utf-8")
    container = MemoryContainer()

    assert persist_data_dir(source, container=container) == 2
    assert LATEST_BOARD_BLOB in container.blobs
    assert "ignore.tmp" not in container.blobs

    dest = tmp_path / "dest"
    assert hydrate_data_dir(dest, container=container) == 2
    assert (dest / LATEST_BOARD_BLOB).read_text(encoding="utf-8") == '{"run_id":"x"}'
    assert (dest / "silver" / "odds_observations.sqlite3").read_bytes() == b"sqlite"


def test_hydrate_latest_board_writes_only_that_blob(tmp_path: Path) -> None:
    container = MemoryContainer(
        {
            LATEST_BOARD_BLOB: b'{"run_id":"only"}',
            "raw/other.json.gz": b"nope",
        }
    )
    assert hydrate_latest_board(tmp_path, container=container) is True
    assert (tmp_path / LATEST_BOARD_BLOB).read_bytes() == b'{"run_id":"only"}'
    assert not (tmp_path / "raw" / "other.json.gz").exists()
