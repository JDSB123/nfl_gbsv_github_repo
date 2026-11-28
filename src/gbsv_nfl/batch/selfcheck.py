"""Read-only readiness check for the NFL batch container (dark test).

Proves the image and job wiring without publishing or training: dependencies import,
Key Vault-backed settings resolve, the identity reads blobs, takes and releases a
*dedicated* lease (never the production model locks), counts SQL rows, and hydrates
the current prediction artifact into a temporary directory. Secret values are never
logged; only presence is reported.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SELFCHECK_LOCK_SCOPE = "aca-selfcheck"
SECRET_ENV_NAMES = (
    "THE_ODDS_API_KEY",
    "VIRTUAL_CROSSING_API_KEY",
    "BETSAPI_TOKEN",
    "SQL_SERVER_NAME",
    "SQL_DATABASE_NAME",
)
MODEL_MODULES = (
    "function_app",
    "gbsv_nfl.pipeline.timers",
    "gbsv_nfl.pipeline.model_pipeline",
    "gbsv_nfl.pipeline.board",
)
TRAIN_MODULES = (
    "sklearn",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "pandas",
    "numpy",
    "gbsv_nfl.pipeline.training_schedule",
    "gbsv_nfl.storage.train_checkpoint",
    "gbsv_nfl.models.baseline",
)


def _check(results: dict[str, Any], name: str, fn: Callable[[], Any]) -> None:
    started = time.monotonic()
    try:
        detail = fn()
        results[name] = {"ok": True, "detail": detail}
    except Exception as error:
        from gbsv_nfl.logging_redact import safe_error_text

        results[name] = {
            "ok": False,
            "error": f"{type(error).__name__}: {safe_error_text(error)}"[:300],
        }
    results[name]["elapsed_s"] = round(time.monotonic() - started, 2)
    logger.info(
        "SELFCHECK %s ok=%s elapsed_s=%s", name, results[name]["ok"], results[name]["elapsed_s"]
    )


def _imports(modules: tuple[str, ...]) -> list[str]:
    for module in modules:
        importlib.import_module(module)
    return list(modules)


def _odbc_driver() -> str:
    import pyodbc

    drivers = list(pyodbc.drivers())
    if "ODBC Driver 18 for SQL Server" not in drivers:
        raise RuntimeError(f"ODBC Driver 18 missing (found {drivers})")
    return "ODBC Driver 18 for SQL Server"


def _secrets_present() -> dict[str, bool]:
    present = {name: bool(os.environ.get(name, "").strip()) for name in SECRET_ENV_NAMES}
    if not all(present.values()):
        raise RuntimeError(f"missing secret settings: {[k for k, v in present.items() if not v]}")
    return present


def _release() -> dict[str, Any]:
    from gbsv_nfl.release_metadata import load_release_metadata

    meta = load_release_metadata()
    if meta.get("status") != "VERIFIED":
        raise RuntimeError(f"release metadata {meta.get('status')}: {meta.get('reason')}")
    return {"status": meta["status"], "source_revision": meta.get("source_revision")}


def _blob_read() -> dict[str, Any]:
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.model_artifacts import latest_blob_manifest
    from gbsv_nfl.storage.blob_sync import open_container

    container = open_container()
    if container is None:
        raise RuntimeError("blob persistence not configured")
    season = get_current_nfl_season()
    manifest = latest_blob_manifest(container, season)
    if manifest is None:
        raise RuntimeError(f"no model manifest for season {season}")
    return {"season": season, "trained_at_utc": manifest.get("trained_at_utc")}


def _lease() -> str:
    import function_app
    from gbsv_nfl.settings import Settings

    lock = function_app._acquire_model_lock(Settings(), SELFCHECK_LOCK_SCOPE, "Selfcheck")
    if lock is None:
        raise RuntimeError("could not acquire the selfcheck lease")
    lock.release()
    return SELFCHECK_LOCK_SCOPE


def _sql_count() -> dict[str, Any]:
    from gbsv_nfl.settings import Settings
    from gbsv_nfl.storage.observation_store import create_observation_store

    settings = Settings()
    store: Any = create_observation_store(
        settings.gbsv_nfl_data_dir, settings=settings, read_only=True
    )
    now = datetime.now(UTC)
    count = int(store.count_between_utc(now - timedelta(hours=6), now))
    return {"backend": settings.store_backend, "quotes_last_6h": count}


def _artifact() -> dict[str, Any]:
    from gbsv_nfl.pipeline.kickoff_windows import get_current_nfl_season
    from gbsv_nfl.pipeline.model_artifacts import _hydrate_from_blob
    from gbsv_nfl.storage.blob_sync import open_container

    season = get_current_nfl_season()
    with tempfile.TemporaryDirectory(prefix="nfl-selfcheck-") as tmp:
        loaded = _hydrate_from_blob(Path(tmp), season, open_container())
        if loaded is None:
            raise RuntimeError("prediction artifact not loadable from blob")
        artifact, predictions = loaded
        return {"predictions": len(predictions), "expected": artifact.prediction_count}


def run_selfcheck(kind: str = "model") -> dict[str, Any]:
    """Run every check; ``kind=train`` adds the training dependency imports."""
    results: dict[str, Any] = {}
    _check(results, "python", lambda: sys.version.split()[0])
    _check(results, "release", _release)
    _check(results, "imports_model", lambda: _imports(MODEL_MODULES))
    if kind == "train":
        _check(results, "imports_train", lambda: _imports(TRAIN_MODULES))
    _check(results, "odbc_driver", _odbc_driver)
    _check(results, "key_vault_secrets", _secrets_present)
    _check(results, "blob_read", _blob_read)
    _check(results, "blob_lease", _lease)
    _check(results, "sql_count", _sql_count)
    _check(results, "prediction_artifact", _artifact)
    return results
