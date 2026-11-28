"""Shared pytest fixtures and global safety guards for the test suite."""

from __future__ import annotations

import pytest

# Environment variables that cause blob_sync to construct a *real* Azure client.
# When these are set, ``publish_artifacts(container=None)`` and ``open_container``/
# ``open_publish_container`` fall back to a live ``AzureBlobContainer`` and can write
# to the production hydration container. Clearing them for every test keeps the suite
# hermetic and makes "no container configured" code paths deterministic regardless of
# the developer/CI environment.
_BLOB_ENV_VARS = (
    "GBSV_NFL_BLOB_ACCOUNT",
    "GBSV_NFL_BLOB_CONTAINER",
    "AzureWebJobsStorage__accountName",
    "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
    "AzureWebJobsStorage__clientId",
    "AZUREWEBJOBSSTORAGE__CLIENTID",
)


@pytest.fixture(autouse=True)
def _isolate_blob_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from touching real Azure blob storage.

    A test that calls ``publish_artifacts`` / ``persist_data_dir`` / ``hydrate_*``
    without an explicit in-memory container must never reach the live container just
    because the ambient shell happens to have blob persistence configured. Tests that
    deliberately exercise the "configured" branch can re-set these with
    ``monkeypatch.setenv`` inside the test body.
    """
    for name in _BLOB_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_function_app_caches() -> None:
    import sys

    fa = sys.modules.get("function_app")
    if fa is not None:
        fa._picks_cache.clear()
        setattr(fa, "_last_hydrate_monotonic", None)  # noqa: B010


@pytest.fixture(autouse=True)
def _reset_function_app_snapshot_caches() -> None:
    import sys

    fa = sys.modules.get("function_app")
    if fa is not None:
        setattr(fa, "_board_cache", None)  # noqa: B010
        setattr(  # noqa: B010
            fa,
            "_snapshot_cache",
            {key: (float("inf"), None, False) for key in fa._PICKS_SNAPSHOT_KEYS},
        )
