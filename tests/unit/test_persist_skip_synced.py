from pathlib import Path

from gbsv_nfl.storage import blob_sync


class _Fake:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {"raw/a.json": b"a", "raw/b.json": b"b"}
        self.uploads: list[str] = []

    def list_blobs(self):  # type: ignore[no-untyped-def]
        return iter(self.blobs)

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.uploads.append(name)
        self.blobs[name] = data


def test_persist_skips_hydrated_and_unchanged(tmp_path: Path) -> None:
    fake = _Fake()
    assert blob_sync.hydrate_data_dir(tmp_path, fake) == 2  # type: ignore[arg-type]
    assert blob_sync.persist_data_dir(tmp_path, fake) == 0  # type: ignore[arg-type]
    (tmp_path / "raw" / "c.json").write_bytes(b"c")
    assert blob_sync.persist_data_dir(tmp_path, fake) == 1  # type: ignore[arg-type]
    assert blob_sync.persist_data_dir(tmp_path, fake) == 0  # type: ignore[arg-type]
    (tmp_path / "raw" / "a.json").write_bytes(b"changed!")
    assert blob_sync.persist_data_dir(tmp_path, fake) == 1  # type: ignore[arg-type]
    assert fake.uploads == ["raw/c.json", "raw/a.json"]
