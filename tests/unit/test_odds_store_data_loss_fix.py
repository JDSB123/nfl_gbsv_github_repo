"""Tests for odds observation store data-loss prevention fixes (PR fixing 2026-10-11 incident)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest


class TestDownloadFailureAbort:
    """Test that non-404 download failures abort capture without upload."""
    
    def test_download_streaming_returns_none_on_404(self, tmp_path: Path) -> None:
        """download_blob_with_etag_streaming should return None on 404."""
        from azure.core.exceptions import ResourceNotFoundError

        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        # Create mock container client that raises ResourceNotFoundError
        mock_container = MagicMock()
        mock_container.download_blob.side_effect = ResourceNotFoundError("Blob not found")
        
        container = AzureBlobContainer.__new__(AzureBlobContainer)
        container._container = mock_container
        
        local_path = tmp_path / "test.sqlite3"
        
        result = container.download_blob_with_etag_streaming("test.sqlite3", local_path)
        
        # Should return None for 404
        assert result is None
        # File should not be created
        assert not local_path.exists()
    
    def test_download_streaming_raises_on_other_errors(self, tmp_path: Path) -> None:
        """download_blob_with_etag_streaming should raise on non-404 errors."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        # Create mock container client that raises a different error
        mock_container = MagicMock()
        mock_container.download_blob.side_effect = Exception("Memory allocation failed")
        
        container = AzureBlobContainer.__new__(AzureBlobContainer)
        container._container = mock_container
        
        local_path = tmp_path / "test.sqlite3"
        
        with pytest.raises(Exception, match="Memory allocation failed"):
            container.download_blob_with_etag_streaming("test.sqlite3", local_path)
    
    def test_404_creates_new_store_with_if_none_match(self, tmp_path: Path) -> None:
        """When blob truly doesn't exist (404), create new store and upload with if_none_match."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        container = MagicMock(spec=AzureBlobContainer)
        # Simulate blob doesn't exist
        container.download_blob_with_etag_streaming.return_value = None
        container.upload_blob_streaming = MagicMock()
        
        store_path = tmp_path / "silver" / "odds_observations.sqlite3"
        store_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a minimal SQLite store
        import sqlite3
        conn = sqlite3.connect(store_path)
        conn.execute("CREATE TABLE odds_observations (observation_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO odds_observations VALUES ('test-obs-1')")
        conn.commit()
        conn.close()
        
        from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag
        
        # When expected_etag is None (blob doesn't exist), should upload with if_none_match
        persist_observation_store_with_etag(tmp_path, container, expected_etag=None)
        
        # Verify upload was called with None (which triggers if_none_match='*')
        container.upload_blob_streaming.assert_called_once()
        call_args = container.upload_blob_streaming.call_args
        assert call_args[0][0] == "silver/odds_observations.sqlite3"
        assert call_args[0][2] is None  # expected_etag=None


class TestETagPrecondition:
    """Test that uploads always use ETag preconditions."""
    
    def test_etag_mismatch_raises_error(self, tmp_path: Path) -> None:
        """ETag mismatch should raise ResourceModifiedError."""
        from azure.core.exceptions import ResourceModifiedError

        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        container = MagicMock(spec=AzureBlobContainer)
        container.upload_blob_streaming.side_effect = ResourceModifiedError("ETag mismatch")
        
        store_path = tmp_path / "silver" / "odds_observations.sqlite3"
        store_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a valid SQLite store that's larger than baseline
        import sqlite3
        conn = sqlite3.connect(store_path)
        conn.execute("CREATE TABLE odds_observations (observation_id TEXT PRIMARY KEY)")
        for i in range(100):
            conn.execute("INSERT INTO odds_observations VALUES (?)", (f"obs-{i}",))
        conn.commit()
        conn.close()
        
        from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag
        
        # Use a baseline smaller than the store so shrink guard doesn't trigger
        baseline = store_path.stat().st_size // 2
        
        with pytest.raises(ResourceModifiedError):
            persist_observation_store_with_etag(
                tmp_path,
                container,
                expected_etag='"old-etag"',
                baseline_size_bytes=baseline,
            )


class TestShrinkGuard:
    """Test that shrink guard prevents uploading smaller stores."""
    
    def test_shrink_guard_refuses_smaller_size(self, tmp_path: Path) -> None:
        """Store size shrink should raise ValueError and refuse upload."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        container = MagicMock(spec=AzureBlobContainer)
        
        store_path = tmp_path / "silver" / "odds_observations.sqlite3"
        store_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a small store (36KB like the incident)
        import sqlite3
        conn = sqlite3.connect(store_path)
        conn.execute("CREATE TABLE odds_observations (observation_id TEXT PRIMARY KEY)")
        conn.commit()
        conn.close()
        
        baseline_size = 202_698_752  # The size from the incident
        
        from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag
        
        with pytest.raises(ValueError, match="shrink detected"):
            persist_observation_store_with_etag(
                tmp_path,
                container,
                expected_etag='"some-etag"',
                baseline_size_bytes=baseline_size,
            )
        
        # Verify upload was NOT called
        container.upload_blob_streaming.assert_not_called()
    
    def test_shrink_guard_allows_growth(self, tmp_path: Path) -> None:
        """Store growth should pass shrink guard."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        container = MagicMock(spec=AzureBlobContainer)
        container.upload_blob_streaming = MagicMock()
        
        store_path = tmp_path / "silver" / "odds_observations.sqlite3"
        store_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a store larger than baseline
        import sqlite3
        conn = sqlite3.connect(store_path)
        conn.execute("CREATE TABLE odds_observations (observation_id TEXT PRIMARY KEY)")
        for i in range(1000):
            conn.execute("INSERT INTO odds_observations VALUES (?)", (f"obs-{i}",))
        conn.commit()
        conn.close()
        
        baseline_size = 1000  # Smaller than local
        
        from gbsv_nfl.storage.blob_sync import persist_observation_store_with_etag
        
        # Should not raise
        persist_observation_store_with_etag(
            tmp_path,
            container,
            expected_etag='"some-etag"',
            baseline_size_bytes=baseline_size,
        )
        
        # Verify upload was called
        container.upload_blob_streaming.assert_called_once()


class TestPersistDataDirExclusions:
    """Test that persist_data_dir excludes observation stores."""
    
    def test_excludes_observation_stores(self, tmp_path: Path) -> None:
        """persist_data_dir should exclude observation stores."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer, persist_data_dir
        
        container = MagicMock(spec=AzureBlobContainer)
        container.upload_blob = MagicMock()
        
        # Create excluded files
        (tmp_path / "silver").mkdir(parents=True)
        (tmp_path / "silver" / "odds_observations.sqlite3").write_bytes(b"live store")
        (tmp_path / "silver" / "historical_odds_observations.sqlite3").write_bytes(b"historical")
        
        # Create lock and idempotency files
        (tmp_path / "locks").mkdir()
        (tmp_path / "locks" / "some.lock").write_bytes(b"lock")
        (tmp_path / "idempotency").mkdir()
        (tmp_path / "idempotency" / "key.txt").write_bytes(b"idempotency")
        
        # Create included file
        (tmp_path / "predictions").mkdir()
        (tmp_path / "predictions" / "latest.json").write_bytes(b"predictions")
        
        count = persist_data_dir(tmp_path, container)
        
        # Only predictions/latest.json should be uploaded
        assert count == 1
        container.upload_blob.assert_called_once()
        call_args = container.upload_blob.call_args[0]
        assert call_args[0] == "predictions/latest.json"


class TestStreamingDownloadUpload:
    """Test that streaming is used for download and upload."""
    
    def test_download_blob_with_etag_streaming_writes_to_file(self, tmp_path: Path) -> None:
        """download_blob_with_etag_streaming should stream to file, not memory."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        # Create mock container client
        mock_blob_downloader = MagicMock()
        mock_blob_downloader.chunks.return_value = [b"chunk1", b"chunk2", b"chunk3"]
        mock_blob_downloader.properties.etag = '"test-etag"'
        
        mock_container = MagicMock()
        mock_container.download_blob.return_value = mock_blob_downloader
        
        container = AzureBlobContainer.__new__(AzureBlobContainer)
        container._container = mock_container
        
        local_path = tmp_path / "silver" / "odds_observations.sqlite3"
        
        result = container.download_blob_with_etag_streaming(
            "silver/odds_observations.sqlite3",
            local_path,
        )
        
        assert result is not None
        etag, size = result
        assert etag == '"test-etag"'
        assert size == 18  # len(b"chunk1chunk2chunk3")
        assert local_path.read_bytes() == b"chunk1chunk2chunk3"
    
    def test_upload_blob_streaming_reads_from_file(self, tmp_path: Path) -> None:
        """upload_blob_streaming should stream from file, not load into memory."""
        from gbsv_nfl.storage.blob_sync import AzureBlobContainer
        
        # Create mock container
        mock_container = MagicMock()
        mock_container.upload_blob = MagicMock()
        
        container = AzureBlobContainer.__new__(AzureBlobContainer)
        container._container = mock_container
        
        local_path = tmp_path / "test.sqlite3"
        local_path.write_bytes(b"test data content")
        
        container.upload_blob_streaming("silver/test.sqlite3", local_path, '"etag"')
        
        # Verify upload was called
        mock_container.upload_blob.assert_called_once()
        call_args = mock_container.upload_blob.call_args
        
        # First arg should be blob name
        assert call_args[0][0] == "silver/test.sqlite3"
        
        # Second arg should be a file-like object (not bytes)
        uploaded_obj = call_args[0][1]
        assert hasattr(uploaded_obj, "read")


class TestLoggingRedaction:
    """Test that API keys are redacted from logs."""
    
    def test_redact_apikey_from_url(self) -> None:
        """API keys in URLs should be redacted."""
        from gbsv_nfl.logging_redact import redact_text
        
        url = "https://api.the-odds-api.com/v4/sports?apiKey=secret123&param=value"
        redacted = redact_text(url)
        
        assert "secret123" not in redacted
        assert "apiKey=REDACTED" in redacted
        assert "param=value" in redacted
    
    def test_logging_filter_redacts_apikey(self) -> None:
        """Logging filter should redact API keys from log records."""
        import logging
        
        from gbsv_nfl.logging_redact import RedactSecretsFilter
        
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Request to %s",
            args=("https://api.example.com?apiKey=secret123",),
            exc_info=None,
        )
        
        filt = RedactSecretsFilter()
        filt.filter(record)
        
        # Redaction renders interpolation before clearing args so split secrets and
        # apiKey=%s templates cannot leak through logging's formatting error path.
        assert logging.Formatter().format(record) == (
            "Request to https://api.example.com?apiKey=REDACTED"
        )
        assert record.args == ()
        assert "secret123" not in str(record.__dict__)
    
    def test_httpx_event_hooks_redact_request_url(self) -> None:
        """httpx event hooks should redact secrets from request URLs."""
        from gbsv_nfl.logging_redact import create_redacting_httpx_event_hooks
        
        hooks = create_redacting_httpx_event_hooks()
        assert "request" in hooks
        assert "response" in hooks
        
        # Create mock request with API key
        request = MagicMock()
        request.url = "https://api.example.com?apiKey=secret123"
        
        # Apply request hook
        for hook in hooks["request"]:
            hook(request)
        
        # Verify redaction
        assert hasattr(request, "_url_for_logging")
        assert "secret123" not in request._url_for_logging
        assert "apiKey=REDACTED" in request._url_for_logging


class TestScheduledOddsIngestionEnabledDefault:
    """Test that Bicep re-enables SCHEDULED_ODDS_INGESTION_ENABLED after the PR 592 guards."""
    
    def test_bicep_sets_scheduled_ingestion_to_true(self) -> None:
        """infra/resources.bicep should set SCHEDULED_ODDS_INGESTION_ENABLED=true."""
        bicep_path = Path("infra/resources.bicep")
        assert bicep_path.exists(), "resources.bicep not found"
        
        content = bicep_path.read_text()
        
        # Should contain the setting set to 'true'
        assert "SCHEDULED_ODDS_INGESTION_ENABLED: 'true'" in content
        
        # Should NOT contain it set to 'false'
        assert "SCHEDULED_ODDS_INGESTION_ENABLED: 'false'" not in content
