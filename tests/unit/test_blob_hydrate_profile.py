import json
from collections.abc import Iterator
from pathlib import Path

from gbsv_nfl.storage import blob_sync
from gbsv_nfl.storage.blob_sync import hydrate_data_dir, picks_blob_filter


class _Fake:
    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = blobs
        self.downloads: list[str] = []

    def list_blobs(self) -> Iterator[str]:
        return iter(self.blobs)

    def download_blob(self, name: str) -> bytes | None:
        self.downloads.append(name)
        return self.blobs.get(name)

    def download_blob_with_etag_streaming(self, name: str, path: Path) -> tuple[str, int] | None:
        self.downloads.append(name)
        path.write_bytes(self.blobs[name])
        return ("etag-" + name, len(self.blobs[name]))


NAMES = [
    "pipeline/2026-10-09/predictions.json",
    "pipeline/2026-10-14/predictions.json",
    "pipeline/2026-10-14/features.json",
    "pipeline/2026-10-15/notes.txt",
    "raw/provider=the_odds_api/date=2026-10-12/sha256=a.json.gz",
    "silver/odds_observations.sqlite3",
    "cache/nflverse_latest_commit.json",
    "cache/obs-by-game/v1/x.jsonl.gz",
    "tracking/bet_ledger.sqlite3",
]


def test_picks_filter_selects_latest_pipeline_and_stores() -> None:
    got = picks_blob_filter(NAMES)
    assert got == {
        "pipeline/2026-10-14/predictions.json",
        "pipeline/2026-10-14/features.json",
        "silver/odds_observations.sqlite3",
        "cache/nflverse_latest_commit.json",
        "tracking/bet_ledger.sqlite3",
    }


def test_picks_profile_downloads_only_needed(tmp_path: Path) -> None:
    fake = _Fake({n: b"x" for n in NAMES})
    hydrate_data_dir(tmp_path, fake, profile="picks")  # type: ignore[arg-type]
    assert not any(d.startswith("raw/") for d in fake.downloads)
    assert "pipeline/2026-10-09/predictions.json" not in fake.downloads


def test_manifest_seeds_etags_after_restart(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_bytes(b"abc")
    (tmp_path / ".hydrate_etags.json").write_text(json.dumps({"a.json": ["E1", 3]}))
    blob_sync._hydrated_etags.clear()
    blob_sync._load_etag_manifest(tmp_path)
    assert blob_sync._hydrated_etags[(str(tmp_path), "a.json")] == "E1"
    (tmp_path / ".hydrate_etags.json").write_text(json.dumps({"a.json": ["E2", 99]}))
    blob_sync._hydrated_etags.clear()
    blob_sync._load_etag_manifest(tmp_path)  # size mismatch -> ignored
    assert (str(tmp_path), "a.json") not in blob_sync._hydrated_etags


def test_sql_backend_skips_local_sqlite(monkeypatch: object) -> None:
    import pytest

    mp = pytest.MonkeyPatch()
    mp.setenv("STORE_BACKEND", "sql")
    try:
        assert "silver/odds_observations.sqlite3" not in picks_blob_filter(NAMES)
    finally:
        mp.undo()
