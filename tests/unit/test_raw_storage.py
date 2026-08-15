from datetime import UTC, datetime
from pathlib import Path

import pytest

from gbsv_nfl.storage.raw import RawObjectStore


def test_raw_payload_is_content_addressed_immutable_and_replayable(tmp_path: Path) -> None:
    store = RawObjectStore(tmp_path)
    observed_at = datetime(2026, 8, 14, tzinfo=UTC)
    payload = {"provider_event_id": "event-1", "markets": []}
    first = store.persist("test_provider", payload, observed_at)
    second = store.persist("test_provider", payload, observed_at)
    assert first.sha256 == second.sha256
    assert first.relative_path == second.relative_path
    assert store.read(first) == payload


def test_raw_storage_rejects_naive_ingestion_time(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="UTC-aware"):
        RawObjectStore(tmp_path).persist("provider", {}, datetime(2026, 8, 14))


def test_raw_bytes_preserve_exact_content_and_suffix(tmp_path: Path) -> None:
    store = RawObjectStore(tmp_path)
    observed_at = datetime(2026, 8, 14, tzinfo=UTC)
    reference = store.persist_bytes(
        "nflverse", b"game_id,season\nexample,2026\n", observed_at, suffix=".csv"
    )
    assert reference.relative_path.endswith(".csv.gz")
    assert store.read_bytes(reference) == b"game_id,season\nexample,2026\n"


@pytest.mark.parametrize(
    ("provider", "suffix"), [("", ".csv"), ("bad/name", ".csv"), ("ok", "csv")]
)
def test_raw_bytes_reject_unsafe_paths(provider: str, suffix: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RawObjectStore(tmp_path).persist_bytes(
            provider, b"test", datetime(2026, 8, 14, tzinfo=UTC), suffix=suffix
        )
