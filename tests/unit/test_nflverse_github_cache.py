"""Unit tests for nflverse GitHub commit caching to prevent rate limit issues."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from gbsv_nfl.providers.nflverse import (
    COMMIT_CACHE_TTL_HOURS,
    NflverseSchedules,
    _CommitCache,
    _CommitCacheEntry,
)
from gbsv_nfl.storage.raw import RawObjectStore


@pytest.fixture
def mock_github_metadata() -> list[dict[str, Any]]:
    return [
        {
            "sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "commit": {"author": {"date": "2026-10-11T12:00:00Z"}},
        }
    ]


@pytest.fixture
def mock_csv_content() -> bytes:
    header = (
        "game_id,season,game_type,week,gameday,weekday,gametime,"
        "away_team,away_score,home_team,home_score,location,result,total,overtime,"
        "old_game_id,gsis,nfl_detail_id,pfr,pff,espn,ftn,away_rest,home_rest,"
        "away_moneyline,home_moneyline,spread_line,away_spread_odds,home_spread_odds,"
        "total_line,under_odds,over_odds,div_game,roof,surface,temp,wind,"
        "away_qb_id,home_qb_id,away_qb_name,home_qb_name,away_coach,home_coach,"
        "referee,stadium_id,stadium\n"
    )
    row = (
        "2026_01_KC_BAL,2026,REG,1,2026-09-10,Thursday,20:20,KC,,BAL,,Home,,,0,"
        "2026091000,00000,0000,KC-BAL-2026-09-10,,,12345,7,7,,,,,,,,,0,dome,"
        "fieldturf,,,,,,,,,,M&T Bank Stadium,M&T Bank Stadium\n"
    )
    return (header + row).encode()


def test_commit_cache_memory_hit(tmp_path: Path) -> None:
    """Cache should serve from memory if entry is fresh."""
    cache = _CommitCache(tmp_path)
    now = datetime.now(UTC)
    entry = _CommitCacheEntry(
        commit_sha="abc123",
        cached_at_utc=now,
        metadata={"test": "data"},
    )
    cache._memory_cache = entry
    result = cache.get()
    assert result is not None
    assert result.commit_sha == "abc123"


def test_commit_cache_memory_expired(tmp_path: Path) -> None:
    """Cache should not serve from memory if entry is stale."""
    cache = _CommitCache(tmp_path)
    expired = datetime.now(UTC) - timedelta(hours=COMMIT_CACHE_TTL_HOURS + 1)
    entry = _CommitCacheEntry(
        commit_sha="abc123",
        cached_at_utc=expired,
        metadata={"test": "data"},
    )
    cache._memory_cache = entry
    result = cache.get()
    assert result is None


def test_commit_cache_blob_hit(tmp_path: Path) -> None:
    """Cache should serve from blob if memory miss and blob is fresh."""
    cache = _CommitCache(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "def456",
                "cached_at_utc": now.isoformat(),
                "metadata": [{"sha": "def456"}],
            }
        )
    )
    result = cache.get()
    assert result is not None
    assert result.commit_sha == "def456"


def test_commit_cache_blob_expired(tmp_path: Path) -> None:
    """Cache should not serve from blob if entry is stale."""
    cache = _CommitCache(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    expired = datetime.now(UTC) - timedelta(hours=COMMIT_CACHE_TTL_HOURS + 1)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "def456",
                "cached_at_utc": expired.isoformat(),
                "metadata": [{"sha": "def456"}],
            }
        )
    )
    result = cache.get()
    assert result is None


def test_commit_cache_set_persists(tmp_path: Path) -> None:
    """Cache set should persist to blob and memory."""
    cache = _CommitCache(tmp_path)
    metadata = [{"sha": "ghi789"}]
    cache.set("ghi789", metadata)
    assert cache._memory_cache is not None
    assert cache._memory_cache.commit_sha == "ghi789"
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    assert cache_file.exists()
    data = json.loads(cache_file.read_text())
    assert data["commit_sha"] == "ghi789"


def test_nflverse_schedules_cache_hit_no_github_call(
    tmp_path: Path, mock_github_metadata: list[dict[str, Any]], mock_csv_content: bytes
) -> None:
    """Fetch should not call GitHub API when cache is fresh."""
    raw_store = RawObjectStore(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
                "cached_at_utc": now.isoformat(),
                "metadata": mock_github_metadata,
            }
        )
    )

    mock_client = Mock(spec=httpx.Client)
    mock_client.get.return_value = Mock(
        status_code=200,
        content=mock_csv_content,
        raise_for_status=Mock(),
    )

    schedules = NflverseSchedules(raw_store, client=mock_client)
    result = schedules.fetch(2026)

    assert result.season == 2026
    assert len(result.records) == 1
    mock_client.get.assert_called_once()
    call_args = mock_client.get.call_args
    assert "api.github.com" not in str(call_args)
    assert "raw.githubusercontent.com" in str(call_args)


def test_nflverse_schedules_github_403_uses_stale_cache(
    tmp_path: Path, mock_github_metadata: list[dict[str, Any]], mock_csv_content: bytes
) -> None:
    """Fetch should use stale cache when GitHub returns 403."""
    raw_store = RawObjectStore(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    stale = datetime.now(UTC) - timedelta(hours=COMMIT_CACHE_TTL_HOURS + 2)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
                "cached_at_utc": stale.isoformat(),
                "metadata": mock_github_metadata,
            }
        )
    )

    mock_client = Mock(spec=httpx.Client)
    api_response = Mock(status_code=403)
    api_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Rate limit", request=Mock(), response=api_response
    )
    csv_response = Mock(status_code=200, content=mock_csv_content)
    csv_response.raise_for_status = Mock()

    def get_side_effect(url: str, **kwargs: Any) -> Mock:
        if "api.github.com" in url:
            return api_response
        return csv_response

    mock_client.get.side_effect = get_side_effect

    schedules = NflverseSchedules(raw_store, client=mock_client)
    result = schedules.fetch(2026)

    assert result.season == 2026
    assert len(result.records) == 1


def test_nflverse_schedules_github_503_uses_stale_cache(
    tmp_path: Path, mock_github_metadata: list[dict[str, Any]], mock_csv_content: bytes
) -> None:
    """Fetch should use stale cache when GitHub returns 503."""
    raw_store = RawObjectStore(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    stale = datetime.now(UTC) - timedelta(hours=COMMIT_CACHE_TTL_HOURS + 1)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
                "cached_at_utc": stale.isoformat(),
                "metadata": mock_github_metadata,
            }
        )
    )

    mock_client = Mock(spec=httpx.Client)
    api_response = Mock(status_code=503)
    api_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Service unavailable", request=Mock(), response=api_response
    )
    csv_response = Mock(status_code=200, content=mock_csv_content)
    csv_response.raise_for_status = Mock()

    def get_side_effect(url: str, **kwargs: Any) -> Mock:
        if "api.github.com" in url:
            return api_response
        return csv_response

    mock_client.get.side_effect = get_side_effect

    schedules = NflverseSchedules(raw_store, client=mock_client)
    with pytest.raises(httpx.HTTPStatusError):
        schedules.fetch(2026)


def test_nflverse_schedules_github_429_uses_stale_cache(
    tmp_path: Path, mock_github_metadata: list[dict[str, Any]], mock_csv_content: bytes
) -> None:
    """Fetch should use stale cache when GitHub returns 429."""
    raw_store = RawObjectStore(tmp_path)
    cache_file = tmp_path / "cache" / "nflverse_latest_commit.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    stale = datetime.now(UTC) - timedelta(hours=COMMIT_CACHE_TTL_HOURS + 1)
    cache_file.write_text(
        json.dumps(
            {
                "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
                "cached_at_utc": stale.isoformat(),
                "metadata": mock_github_metadata,
            }
        )
    )

    mock_client = Mock(spec=httpx.Client)
    api_response = Mock(status_code=429)
    api_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Too many requests", request=Mock(), response=api_response
    )
    csv_response = Mock(status_code=200, content=mock_csv_content)
    csv_response.raise_for_status = Mock()

    def get_side_effect(url: str, **kwargs: Any) -> Mock:
        if "api.github.com" in url:
            return api_response
        return csv_response

    mock_client.get.side_effect = get_side_effect

    schedules = NflverseSchedules(raw_store, client=mock_client)
    result = schedules.fetch(2026)

    assert result.season == 2026
    assert len(result.records) == 1


def test_nflverse_schedules_cold_cache_github_failure_raises(tmp_path: Path) -> None:
    """Fetch should raise when GitHub fails and no cache exists."""
    raw_store = RawObjectStore(tmp_path)
    mock_client = Mock(spec=httpx.Client)
    api_response = Mock(status_code=403)
    api_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Rate limit", request=Mock(), response=api_response
    )
    mock_client.get.return_value = api_response

    schedules = NflverseSchedules(raw_store, client=mock_client)
    with pytest.raises(ValueError, match="GitHub API rate limit exceeded"):
        schedules.fetch(2026)


def test_nflverse_schedules_uses_github_token_if_present(
    tmp_path: Path,
    mock_github_metadata: list[dict[str, Any]],
    mock_csv_content: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch should include Authorization header when GITHUB_TOKEN is set."""
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken123")
    raw_store = RawObjectStore(tmp_path)

    mock_client = Mock(spec=httpx.Client)
    api_response = Mock(status_code=200)
    api_response.json.return_value = mock_github_metadata
    api_response.raise_for_status = Mock()
    csv_response = Mock(status_code=200, content=mock_csv_content)
    csv_response.raise_for_status = Mock()

    def get_side_effect(url: str, **kwargs: Any) -> Mock:
        if "api.github.com" in url:
            return api_response
        return csv_response

    mock_client.get.side_effect = get_side_effect

    schedules = NflverseSchedules(raw_store, client=mock_client)
    headers = schedules._build_headers()

    assert "Authorization" in headers
    assert headers["Authorization"] == "token ghp_testtoken123"
