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

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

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
