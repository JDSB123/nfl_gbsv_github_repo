from collections.abc import Iterator
from pathlib import Path

from gbsv_nfl.storage.blob_sync import (
    LATEST_BOARD_BLOB,
    hydrate_data_dir,
    hydrate_latest_board,
    persist_data_dir,
    publish_artifacts,
    publishable_blob_names,
)


class MemoryContainer:
    def __init__(self, blobs: dict[str, bytes] | None = None) -> None:
        self.blobs: dict[str, bytes] = dict(blobs or {})
        self.etags: dict[str, str] = {}
        self._etag_counter = 0

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)
    
    def download_blob_with_etag(self, name: str) -> tuple[bytes, str] | None:
        data = self.blobs.get(name)
        if data is None:
            return None
        etag = self.etags.get(name, "etag-0")
        return (data, etag)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data
        self._etag_counter += 1
        self.etags[name] = f"etag-{self._etag_counter}"
    
    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None:
        if etag is None:
            # Require blob does not exist
            if name in self.blobs:
                raise RuntimeError("Blob already exists")
            self.upload_blob(name, data)
        else:
            # Require ETag match
            if name not in self.blobs:
                raise RuntimeError("Blob does not exist")
            current_etag = self.etags.get(name)
            if current_etag != etag:
                raise RuntimeError("ETag mismatch")
            self.upload_blob(name, data)

    def list_blobs(self) -> Iterator[str]:
        return iter(self.blobs)

    def get_blob_client(self, blob_name: str) -> object:
        raise NotImplementedError("MemoryContainer.get_blob_client not needed for these tests")

    @property
    def container_client(self) -> object:
        return self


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


def _seed_publishable_tree(root: Path) -> None:
    (root / "predictions").mkdir(parents=True)
    (root / "silver").mkdir(parents=True)
    (root / "predictions" / "latest.json").write_text('{"run_id":"x"}', encoding="utf-8")
    (root / "silver" / "odds_observations.sqlite3").write_bytes(b"sqlite")
    for day in ("2026-09-30", "2026-10-01"):
        day_dir = root / "pipeline" / day
        day_dir.mkdir(parents=True)
        for name in ("features", "model_quality", "predictions", "pipeline_run"):
            (day_dir / f"{name}.json").write_text("{}", encoding="utf-8")
    # Non-allowlisted noise that must never be published.
    (root / "pipeline" / "2026-10-01" / "clv_report.json").write_text("{}", encoding="utf-8")
    (root / "silver").joinpath("models").mkdir()
    (root / "silver" / "models" / "weights.bin").write_bytes(b"secretweights")


def test_publishable_blob_names_latest_only(tmp_path: Path) -> None:
    _seed_publishable_tree(tmp_path)
    names = set(publishable_blob_names(tmp_path, only_latest_pipeline=True))
    assert names == {
        "predictions/latest.json",
        "silver/odds_observations.sqlite3",
        "pipeline/2026-10-01/features.json",
        "pipeline/2026-10-01/model_quality.json",
        "pipeline/2026-10-01/predictions.json",
        "pipeline/2026-10-01/pipeline_run.json",
    }


def test_publishable_blob_names_all_dirs(tmp_path: Path) -> None:
    _seed_publishable_tree(tmp_path)
    names = set(publishable_blob_names(tmp_path, only_latest_pipeline=False))
    assert "pipeline/2026-09-30/pipeline_run.json" in names
    assert "pipeline/2026-10-01/pipeline_run.json" in names
    assert "pipeline/2026-10-01/clv_report.json" not in names
    assert "silver/models/weights.bin" not in names


def test_publish_artifacts_uploads_only_allowlisted(tmp_path: Path) -> None:
    _seed_publishable_tree(tmp_path)
    container = MemoryContainer()
    count = publish_artifacts(tmp_path, container=container, only_latest_pipeline=True)
    assert count == 6
    assert "silver/models/weights.bin" not in container.blobs
    assert "pipeline/2026-09-30/pipeline_run.json" not in container.blobs
    assert container.blobs["predictions/latest.json"] == b'{"run_id":"x"}'


def test_publish_artifacts_noops_without_container(tmp_path: Path) -> None:
    _seed_publishable_tree(tmp_path)
    assert publish_artifacts(tmp_path, container=None, only_latest_pipeline=True) == 0


def test_etag_mismatch_raises_error(tmp_path: Path) -> None:
    """Test that ETag mismatch raises RuntimeError and logs at ERROR."""
    from unittest.mock import patch
    
    from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag
    
    # Create observation store file
    store_path = tmp_path / "silver" / "odds_observations.sqlite3"
    store_path.parent.mkdir(parents=True)
    store_path.write_bytes(b"test data")
    
    # Mock container that rejects ETag
    container = MemoryContainer()
    container.blobs["silver/odds_observations.sqlite3"] = b"original"
    container.etags["silver/odds_observations.sqlite3"] = "etag-1"
    
    # Try to upload with wrong ETag
    with patch("gbsv_nfl.storage.blob_sync.logger") as mock_logger:
        try:
            persist_observation_store_with_etag(
                tmp_path,
                container,
                expected_etag="etag-wrong",
            )
            # Should not reach here
            assert False, "Expected RuntimeError"  # noqa: B011
        except RuntimeError as error:
            # Verify error was raised
            assert "ETag mismatch" in str(error) or "concurrent modification" in str(error)
            
            # Verify ERROR logging occurred
            assert mock_logger.error.called, "Expected ERROR log on ETag mismatch"
            error_calls = [call for call in mock_logger.error.call_args_list]
            assert len(error_calls) > 0, "Expected at least one ERROR log"
            
            # Check that error message mentions concurrent modification
            error_msg = str(error_calls[0])
            assert (
                "concurrent modification" in error_msg.lower()
                or "upload failed" in error_msg.lower()
            )
