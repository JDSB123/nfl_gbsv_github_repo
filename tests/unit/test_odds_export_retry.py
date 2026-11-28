"""Test odds export retry and backoff logic."""

import contextlib
import io
from unittest.mock import MagicMock, patch

import pytest

from gbsv_nfl.storage.odds_export import MAX_RETRIES, export_season_with_retry


def test_export_with_retry_succeeds_on_first_attempt() -> None:
    """Verify successful export on first attempt doesn't retry."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    
    # Mock successful query execution
    mock_cursor.fetchmany.side_effect = [
        [
            (
                "1",
                "game1",
                "event1",
                "book1",
                "fg",
                "spread",
                "home",
                "-3.0",
                "-110",
                "2026-01-01",
                "false",
            )
        ],
        [],  # End of data
    ]
    
    fh = io.BytesIO()
    rows = export_season_with_retry(lambda: mock_conn, fh, season=2026)
    
    assert rows == 1
    assert mock_conn.cursor.call_count == 1  # Only one attempt


def test_export_with_retry_retries_on_timeout() -> None:
    """Verify retry on timeout error."""
    mock_conn = MagicMock()
    
    # First attempt: timeout error
    # Second attempt: success
    attempts = [0]
    
    def cursor_side_effect() -> MagicMock:
        mock_cursor = MagicMock()
        if attempts[0] == 0:
            attempts[0] += 1
            mock_cursor.execute.side_effect = Exception("Connection timeout occurred")
        else:
            mock_cursor.fetchmany.side_effect = [
                [
                    (
                        "1",
                        "game1",
                        "event1",
                        "book1",
                        "fg",
                        "spread",
                        "home",
                        "-3.0",
                        "-110",
                        "2026-01-01",
                        "false",
                    )
                ],
                [],
            ]
        return mock_cursor
    
    mock_conn.cursor.side_effect = cursor_side_effect
    
    with patch("gbsv_nfl.storage.odds_export.time.sleep"):  # Don't actually sleep in tests
        fh = io.BytesIO()
        rows = export_season_with_retry(lambda: mock_conn, fh, season=2026)
    
    assert rows == 1
    assert mock_conn.cursor.call_count == 2  # First attempt failed, second succeeded


def test_export_with_retry_fails_after_max_retries() -> None:
    """Verify failure after all retries exhausted."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    
    # All attempts fail with timeout
    mock_cursor.execute.side_effect = Exception("Connection timeout occurred")
    
    with patch("gbsv_nfl.storage.odds_export.time.sleep"):  # Don't actually sleep
        fh = io.BytesIO()
        with pytest.raises(Exception, match="timeout"):
            export_season_with_retry(lambda: mock_conn, fh, season=2026)
    
    # Should try MAX_RETRIES times
    assert mock_conn.cursor.call_count == MAX_RETRIES


def test_export_with_retry_no_retry_on_non_transient_error() -> None:
    """Verify non-transient errors are not retried."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    
    # Non-transient error (e.g., SQL syntax error)
    mock_cursor.execute.side_effect = Exception("Invalid object name 'odds_observations'")
    
    fh = io.BytesIO()
    with pytest.raises(Exception, match="Invalid object"):
        export_season_with_retry(lambda: mock_conn, fh, season=2026)
    
    # Should fail immediately (no retries for non-transient)
    assert mock_conn.cursor.call_count == 1


def test_export_retry_uses_exponential_backoff() -> None:
    """Verify exponential backoff timing (via mock)."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    
    # All attempts timeout
    mock_cursor.execute.side_effect = Exception("Connection timeout")
    
    sleep_calls = []
    
    def mock_sleep(duration: float) -> None:
        sleep_calls.append(duration)
    
    with patch("gbsv_nfl.storage.odds_export.time.sleep", side_effect=mock_sleep):
        fh = io.BytesIO()
        with contextlib.suppress(Exception):
            export_season_with_retry(lambda: mock_conn, fh, season=2026)
    
    # Should have slept between retries with exponential backoff
    # First failure (attempt=0): sleep 2^(0+1) = 2s
    # Second failure (attempt=1): sleep 2^(1+1) = 4s
    assert len(sleep_calls) == MAX_RETRIES - 1  # No sleep after last attempt
    assert sleep_calls[0] == 2.0  # 2^1
    assert sleep_calls[1] == 4.0  # 2^2
