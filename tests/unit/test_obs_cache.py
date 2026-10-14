from datetime import UTC, datetime

from gbsv_nfl.storage.obs_cache import GameObservationCache


class _Mem:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data


def test_cache_disabled_without_container() -> None:
    cache = GameObservationCache(None)
    assert cache.get("g") is None
    cache.put("g", [])
    assert cache.writes == 0


def test_cache_skips_empty_and_misses() -> None:
    mem = _Mem()
    cache = GameObservationCache(mem)  # type: ignore[arg-type]
    cache.put("g", [])
    assert mem.blobs == {}
    assert cache.get("g") is None
    assert datetime.now(UTC)
