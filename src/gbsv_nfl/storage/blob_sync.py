"""Blob persistence for Flex Consumption. Local CLI stays on the filesystem."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

LATEST_BOARD_BLOB = "predictions/latest.json"

# Artifacts the operator/CI may publish to the hydration blob. Mirrors the host's
# ``_DATA_UPLOAD_BLOB_PATTERN``: latest board, odds store, and the per-run
# pipeline JSON set. Never model weights, raw provider payloads, or secrets.
_PUBLISHABLE_BLOB_PATTERN = re.compile(
    r"^(predictions/latest\.json"
    r"|silver/odds_observations\.sqlite3"
    r"|pipeline/\d{4}-\d{2}-\d{2}/(features|model_quality|predictions|pipeline_run|weather_forecast)\.json)$"
)


class BlobContainer(Protocol):
    def download_blob(self, name: str) -> bytes | None: ...

    def download_blob_with_etag(self, name: str) -> tuple[bytes, str] | None: ...

    def download_blob_with_etag_streaming(
        self, name: str, local_path: Path | None = None
    ) -> tuple[str, int] | None: ...

    def upload_blob(self, name: str, data: bytes) -> None: ...

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None: ...

    def upload_blob_streaming(self, name: str, local_path: Path, etag: str | None) -> None: ...

    def list_blobs(self) -> Iterator[str]: ...

    def get_blob_client(self, blob_name: str) -> object: ...

    @property
    def container_client(self) -> object: ...


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def blob_persistence_configured() -> bool:
    account = _first_env(
        "AzureWebJobsStorage__accountName",
        "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
    )
    container = _first_env("GBSV_NFL_BLOB_CONTAINER")
    return bool(account and container)


_container_cache: dict[tuple[str | None, ...], AzureBlobContainer] = {}
_container_cache_lock = threading.Lock()


def open_container() -> BlobContainer | None:
    """Return a per-process client so the MI token is reused across requests.

    Building DefaultAzureCredential per call re-probes the credential chain and
    re-acquires a token, which dominated /api/nfl latency (~5 s server-side).
    Azure SDK clients are thread-safe.
    """
    if not blob_persistence_configured():
        return None
    key = (
        _first_env(
            "GBSV_NFL_BLOB_ACCOUNT",
            "AzureWebJobsStorage__accountName",
            "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
        ),
        _first_env("GBSV_NFL_BLOB_CONTAINER"),
        _first_env("AzureWebJobsStorage__clientId", "AZUREWEBJOBSSTORAGE__CLIENTID"),
    )
    with _container_cache_lock:
        client = _container_cache.get(key)
        if client is None:
            client = AzureBlobContainer()
            _container_cache[key] = client
        return client


def publish_persistence_configured() -> bool:
    account = _first_env(
        "GBSV_NFL_BLOB_ACCOUNT",
        "AzureWebJobsStorage__accountName",
        "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
    )
    container = _first_env("GBSV_NFL_BLOB_CONTAINER")
    return bool(account and container)


def open_publish_container() -> BlobContainer | None:
    """Open the hydration container for operator/CI publishing.

    Unlike :func:`open_container` (host managed-identity only, mandatory MI client
    id), this uses ``DefaultAzureCredential`` so an operator ``az login`` or a CI
    federated identity can authenticate, and managed identity still works on the
    host. Returns ``None`` when blob env is not configured.
    """
    if not publish_persistence_configured():
        return None
    return AzureBlobContainer(require_managed_identity=False)


class AzureBlobContainer:
    """User-assigned managed-identity client for the GBSV data container."""

    def __init__(self, *, require_managed_identity: bool = True) -> None:
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        account = _first_env(
            "GBSV_NFL_BLOB_ACCOUNT",
            "AzureWebJobsStorage__accountName",
            "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
        )
        container_name = _first_env("GBSV_NFL_BLOB_CONTAINER")
        client_id = _first_env(
            "AzureWebJobsStorage__clientId",
            "AZUREWEBJOBSSTORAGE__CLIENTID",
        )
        if not account or not container_name:
            raise RuntimeError("blob persistence is not configured")
        if require_managed_identity:
            if not client_id:
                raise RuntimeError("AzureWebJobsStorage__clientId is required for blob persistence")
            credential = DefaultAzureCredential(managed_identity_client_id=client_id)
        elif client_id:
            credential = DefaultAzureCredential(managed_identity_client_id=client_id)
        else:
            credential = DefaultAzureCredential()
        service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net",
            credential=credential,
        )
        self._container = service.get_container_client(container_name)

    def download_blob(self, name: str) -> bytes | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return bytes(self._container.download_blob(name).readall())
        except ResourceNotFoundError:
            return None

    def download_blob_with_etag(self, name: str) -> tuple[bytes, str] | None:
        """Download blob with its ETag for later conditional upload.

        WARNING: Loads entire blob into memory. Use download_blob_with_etag_streaming
        for large blobs.

        Returns:
            (data, etag) tuple, or None if blob does not exist
        """
        from azure.core.exceptions import ResourceNotFoundError

        try:
            blob = self._container.download_blob(name)
            data = bytes(blob.readall())
            etag = blob.properties.etag
            return (data, etag)
        except ResourceNotFoundError:
            return None

    def download_blob_with_etag_streaming(
        self, name: str, local_path: Path | None = None
    ) -> tuple[str, int] | None:
        """Download blob to file with its ETag for later conditional upload.

        Streams blob to disk to avoid loading entire blob into memory.

        Args:
            name: Blob name
            local_path: Local file path. If None, infers from name in gbsv_nfl_data_dir

        Returns:
            (etag, size_bytes) tuple, or None if blob does not exist
        """
        from azure.core.exceptions import ResourceNotFoundError

        if local_path is None:
            from gbsv_nfl.settings import Settings

            settings = Settings()
            local_path = settings.gbsv_nfl_data_dir / name

        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            blob = self._container.download_blob(name)
            size_bytes = 0
            with open(local_path, "wb") as f:
                for chunk in blob.chunks():
                    f.write(chunk)
                    size_bytes += len(chunk)
            etag = blob.properties.etag
            return (etag, size_bytes)
        except ResourceNotFoundError:
            return None

    def upload_blob(self, name: str, data: bytes) -> None:
        self._container.upload_blob(name, data, overwrite=True)

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None:
        """Upload blob with ETag-based conditional write.

        Args:
            name: Blob name
            data: Blob data
            etag: Expected ETag, or None to require blob does not exist

        Raises:
            ResourceModifiedError: If blob ETag does not match (concurrent write detected)
            ResourceExistsError: If etag is None and blob already exists
        """
        from azure.core import MatchConditions

        if etag is None:
            # Require blob does not exist
            self._container.upload_blob(
                name,
                data,
                overwrite=False,
            )
        else:
            # Require ETag match
            self._container.upload_blob(
                name,
                data,
                overwrite=True,
                etag=etag,
                match_condition=MatchConditions.IfNotModified,
            )

    def upload_blob_streaming(self, name: str, local_path: Path, etag: str | None) -> None:
        """Upload blob from file with ETag-based conditional write.

        Streams file to blob to avoid loading entire file into memory.

        Args:
            name: Blob name
            local_path: Local file path
            etag: Expected ETag, or None to require blob does not exist

        Raises:
            ResourceModifiedError: If blob ETag does not match (concurrent write detected)
            ResourceExistsError: If etag is None and blob already exists
        """
        from azure.core import MatchConditions

        with open(local_path, "rb") as f:
            if etag is None:
                # Require blob does not exist
                self._container.upload_blob(
                    name,
                    f,
                    overwrite=False,
                )
            else:
                # Require ETag match
                self._container.upload_blob(
                    name,
                    f,
                    overwrite=True,
                    etag=etag,
                    match_condition=MatchConditions.IfNotModified,
                )

    def list_blobs(self) -> Iterator[str]:
        for blob in self._container.list_blobs():
            name = blob.name
            if name:
                yield name

    def get_blob_client(self, blob_name: str) -> object:
        """Get a BlobClient for a specific blob (for lock operations)."""
        return self._container.get_blob_client(blob_name)

    @property
    def container_client(self) -> object:
        """Access the underlying Azure SDK ContainerClient."""
        return self._container


LIVE_ODDS_STORE_BLOB = "silver/odds_observations.sqlite3"


def hydrate_live_observation_store(data_dir: Path, container: BlobContainer | None = None) -> bool:
    """Download the live odds sqlite from blob into ``data_dir``.

    Flex Consumption uses ephemeral local disk (``/tmp``). Odds ingestion uploads
    the store to blob after each capture, but the model pipeline previously read
    only the local path — cold starts saw an empty store, false StaleOddsWarning,
    and missing market lines on upcoming games. Always hydrate before freshness
    checks or dataset builds that need current quotes.
    """
    client = container if container is not None else open_container()
    if client is None:
        return False
    local_path = data_dir / LIVE_ODDS_STORE_BLOB
    local_path.parent.mkdir(parents=True, exist_ok=True)
    result = client.download_blob_with_etag_streaming(LIVE_ODDS_STORE_BLOB, local_path)
    if result is None:
        logger.warning("live observation store blob missing: %s", LIVE_ODDS_STORE_BLOB)
        return False
    etag, size_bytes = result
    logger.info(
        "hydrated %s from blob (%d bytes, etag=%s)",
        LIVE_ODDS_STORE_BLOB,
        size_bytes,
        (etag or "")[:16],
    )
    return True


def hydrate_latest_board(data_dir: Path, container: BlobContainer | None = None) -> bool:
    client = container if container is not None else open_container()
    if client is None:
        return False
    payload = client.download_blob(LATEST_BOARD_BLOB)
    if payload is None:
        return False
    path = data_dir / LATEST_BOARD_BLOB
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    logger.info("hydrated %s from blob (%d bytes)", LATEST_BOARD_BLOB, len(payload))
    return True


# Never hydrated into the request-serving data dir: backups and the ~9 GB
# historical store (multi-GB) plus coordination blobs. Pulling these into memory
# per request OOM'd the 2 GB Flex worker (api/nfl/fetch, exit 137).
_HYDRATE_SKIP_PREFIXES = (
    "backups/",
    "silver/backups/",
    "locks/",
    "idempotency/",
    "archive/",  # odds retention archive: cold storage, never read by the app
)
_HYDRATE_SKIP_NAMES = frozenset({"silver/historical_odds_observations.sqlite3"})
_STREAM_SUFFIXES = (".sqlite3", ".sqlite", ".db", ".parquet")
_hydrated_etags: dict[tuple[str, str], str] = {}
# (size, mtime_ns) of local files known to equal their blob (hydrated or already persisted).
# persist_data_dir skips these so a cold hydrate is not re-uploaded wholesale (~10k blobs).
_synced_stats: dict[str, tuple[int, int]] = {}


def _mark_synced(path: Path) -> None:
    try:
        st = path.stat()
    except OSError:
        return
    _synced_stats[str(path)] = (st.st_size, st.st_mtime_ns)


def _is_synced(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    return _synced_stats.get(str(path)) == (st.st_size, st.st_mtime_ns)


_HYDRATE_WORKERS = 16
_STREAM_MIN_BYTES = 4 * 1024 * 1024


def _hydrate_wanted(name: str) -> bool:
    return name not in _HYDRATE_SKIP_NAMES and not name.startswith(_HYDRATE_SKIP_PREFIXES)


def _list_blob_etags(
    client: BlobContainer, prefixes: tuple[str, ...] | None = None
) -> list[tuple[str, str | None, int]]:
    """(name, etag, size); etag None/size 0 when the client cannot list properties.

    ``prefixes`` lists only those name prefixes (server-side ``name_starts_with``)
    instead of the whole container: the container holds ~84k blobs (77k raw odds
    payloads), and a full listing is ~17 pages / 25-30 s per call.
    """
    container_client = getattr(client, "container_client", None)
    list_fn = getattr(container_client, "list_blobs", None)
    if callable(list_fn):
        try:
            blobs: list[Any] = []
            if prefixes is None:
                blobs.extend(list_fn())
            else:
                for prefix in prefixes:
                    blobs.extend(list_fn(name_starts_with=prefix))
            return [(str(b.name), str(b.etag) if b.etag else None, int(b.size or 0)) for b in blobs]
        except Exception:  # pragma: no cover - fall back to names only
            logger.warning("blob property listing failed; hydrating by name", exc_info=True)
    names = client.list_blobs()
    if prefixes is not None:
        names = (n for n in names if n.startswith(prefixes))
    return [(name, None, 0) for name in names]


_ETAG_MANIFEST = ".hydrate_etags.json"


def _load_etag_manifest(data_dir: Path) -> None:
    """Seed the in-memory ETag map from the on-disk manifest (survives worker restarts)."""
    try:
        raw = json.loads((data_dir / _ETAG_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(raw, dict):
        return
    for name, entry in raw.items():
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        etag, size = entry
        path = data_dir / name
        try:
            if path.stat().st_size != size:
                continue
        except OSError:
            continue
        _hydrated_etags.setdefault((str(data_dir), name), str(etag))


def _save_etag_manifest(data_dir: Path) -> None:
    out: dict[str, list[Any]] = {}
    key_dir = str(data_dir)
    for (root, name), etag in list(_hydrated_etags.items()):
        if root != key_dir or not etag:
            continue
        try:
            out[name] = [etag, (data_dir / name).stat().st_size]
        except OSError:
            continue
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        tmp = data_dir / f"{_ETAG_MANIFEST}.tmp"
        tmp.write_text(json.dumps(out), encoding="utf-8")
        tmp.replace(data_dir / _ETAG_MANIFEST)
    except OSError:
        logger.warning("could not write hydrate ETag manifest", exc_info=True)


# Pick-card / readiness reads: latest pipeline/<date>/ artifacts, the local live odds
# store, the bet ledger (tracking/), the nflverse commit cache and the board. Raw provider payloads
# (~9.5k blobs), older pipeline dates, per-game observation caches and props are not read.
PICKS_SMALL_PREFIXES: tuple[str, ...] = (
    "cache/nflverse",
    "predictions/latest.json",
    "tracking/",
)
# The pick card reads odds from the configured store (Azure SQL in production);
# the frozen SQLite copy is no longer hydrated for it.
PICKS_NAMES: frozenset[str] = frozenset()
# Server-side listing prefixes for the picks profile: everything picks_blob_filter can
# select (its small prefixes, PICKS_NAMES and the pipeline/<date>/ artifacts).
PICKS_LIST_PREFIXES: tuple[str, ...] = (*PICKS_SMALL_PREFIXES, *sorted(PICKS_NAMES), "pipeline/")


def picks_blob_filter(names: list[str]) -> set[str]:
    """Blob names the pick-card path needs (latest pipeline date that has predictions)."""
    dates = sorted(
        {
            n.split("/")[1]
            for n in names
            if n.startswith("pipeline/") and n.endswith("/predictions.json") and n.count("/") == 2
        }
    )
    latest = f"pipeline/{dates[-1]}/" if dates else None
    return {
        n
        for n in names
        if n in PICKS_NAMES
        or n.startswith(PICKS_SMALL_PREFIXES)
        or (latest is not None and n.startswith(latest))
    }


def hydrate_data_dir(
    data_dir: Path,
    container: BlobContainer | None = None,
    *,
    profile: str = "full",
) -> int:
    """Mirror request-relevant blobs into ``data_dir``.

    Skips backups/historical/coordination blobs, skips blobs whose ETag matches
    the copy already on local disk (tracked in memory and in an on-disk manifest so
    a restarted worker on the same instance does not re-download), and streams
    database files to disk instead of holding them in memory. ``profile="picks"``
    limits hydration to what the dashboard pick card reads (``picks_blob_filter``).
    Returns the number of blobs present locally.
    """
    client = container if container is not None else open_container()
    if client is None:
        return 0
    _load_etag_manifest(data_dir)
    count = 0
    small: list[tuple[str, str | None]] = []
    downloaded = 0
    listing = _list_blob_etags(client, PICKS_LIST_PREFIXES if profile == "picks" else None)
    allowed: set[str] | None = None
    if profile == "picks":
        allowed = picks_blob_filter([name for name, _, _ in listing])
    for name, etag, size in listing:
        if not _hydrate_wanted(name):
            continue
        if allowed is not None and name not in allowed:
            continue
        path = data_dir / name
        cache_key = (str(data_dir), name)
        if etag is not None and path.exists() and _hydrated_etags.get(cache_key) == etag:
            count += 1
            continue
        if not name.endswith(_STREAM_SUFFIXES) and size < _STREAM_MIN_BYTES:
            small.append((name, etag))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        result = client.download_blob_with_etag_streaming(name, path)
        if result is None:
            continue
        _hydrated_etags[cache_key] = etag or result[0] or ""
        _mark_synced(path)
        count += 1
        downloaded += 1

    def _fetch_small(item: tuple[str, str | None]) -> bool:
        name, etag = item
        payload = client.download_blob(name)
        if payload is None:
            return False
        path = data_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        _mark_synced(path)
        if etag is not None:
            _hydrated_etags[(str(data_dir), name)] = etag
        return True

    # Thousands of small JSON blobs: parallel I/O, each held in memory only briefly.
    with ThreadPoolExecutor(max_workers=_HYDRATE_WORKERS) as pool:
        for ok in pool.map(_fetch_small, small):
            if ok:
                count += 1
                downloaded += 1
    if downloaded:
        _save_etag_manifest(data_dir)
    logger.info(
        "hydrated %d blobs into %s (%d downloaded, profile=%s)",
        count,
        data_dir,
        downloaded,
        profile,
    )
    return count


def persist_data_dir(data_dir: Path, container: BlobContainer | None = None) -> int:
    """Persist data directory to blob storage, excluding observation stores and lock files.

    Excludes:
    - silver/odds_observations.sqlite3 (live store, managed separately with ETag guards)
    - silver/historical_odds_observations.sqlite3 (historical store, managed separately)
    - locks/ (distributed lock blobs)
    - idempotency/ (idempotency tracking)
    """
    client = container if container is not None else open_container()
    if client is None:
        return 0
    if not data_dir.exists():
        return 0
    count = 0
    skipped = 0
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp") or path.name == _ETAG_MANIFEST:
            continue
        relative = path.relative_to(data_dir).as_posix()

        # Exclude observation stores - these are managed separately with ETag guards
        if relative in (
            "silver/odds_observations.sqlite3",
            "silver/historical_odds_observations.sqlite3",
        ):
            continue

        # Exclude lock and idempotency directories
        if relative.startswith("locks/") or relative.startswith("idempotency/"):
            continue

        if _is_synced(path):
            skipped += 1
            continue
        body = path.read_bytes()
        client.upload_blob(relative, body)
        if relative == LATEST_BOARD_BLOB:
            # Capture evidence only after the board has actually been published.
            # A separate compact archive survives normal full-board retention.
            try:
                from gbsv_nfl.tracking.stats_accuracy import archive_published_board

                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    captured = archive_published_board(
                        parsed, client.upload_blob, published_at=datetime.now(UTC)
                    )
                    logger.info("STATS_ACCURACY_CAPTURE: games=%d", captured)
            except Exception as error:
                logger.warning("STATS_ACCURACY_CAPTURE_FAILED: %s", type(error).__name__)
        _mark_synced(path)
        count += 1
    logger.info(
        "persisted %d files from %s to blob (%d unchanged skipped)", count, data_dir, skipped
    )
    return count


def persist_observation_store_with_etag(
    data_dir: Path,
    container: BlobContainer | None = None,
    *,
    expected_etag: str | None = None,
    baseline_size_bytes: int = 0,
) -> None:
    """Persist observation store with ETag-based conditional upload.

    Args:
        data_dir: Data directory root
        container: Blob container, or None to use default
        expected_etag: Expected ETag for conditional upload. None means blob must not
            exist (new store).
        baseline_size_bytes: Size of downloaded blob in bytes. Used for shrink guard.

    Raises:
        azure.core.exceptions.ResourceModifiedError: If blob ETag does not match
        azure.core.exceptions.ResourceExistsError: If expected_etag is None and blob already exists
        ValueError: If store would shrink (data loss guard)
    """
    import sqlite3

    client = container if container is not None else open_container()
    if client is None:
        logger.warning("Blob persistence not configured; skipping upload")
        return

    store_path = data_dir / "silver" / "odds_observations.sqlite3"
    if not store_path.exists():
        logger.warning("Observation store does not exist locally; skipping upload")
        return

    # Shrink guard: refuse to upload a store that is smaller than baseline
    local_size = store_path.stat().st_size
    if baseline_size_bytes > 0 and local_size < baseline_size_bytes:
        # Count rows to verify the store actually shrunk
        try:
            conn = sqlite3.connect(store_path)
            cursor = conn.execute("SELECT COUNT(*) FROM odds_observations")
            local_row_count = cursor.fetchone()[0]
            conn.close()

            error_msg = (
                f"Observation store shrink detected: local size {local_size} bytes "
                f"< baseline {baseline_size_bytes} bytes "
                f"({local_row_count} rows locally); refusing upload to prevent data loss"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        except sqlite3.Error as error:
            error_msg = (
                f"Observation store shrink detected: local size {local_size} bytes "
                f"< baseline {baseline_size_bytes} bytes (could not verify row count: {error}); "
                f"refusing upload to prevent data loss"
            )
            logger.error(error_msg)
            raise ValueError(error_msg) from error

    blob_name = "silver/odds_observations.sqlite3"

    try:
        client.upload_blob_streaming(blob_name, store_path, expected_etag)
        logger.info(
            "Uploaded observation store with ETag check: %d bytes, etag=%s",
            local_size,
            expected_etag[:16] if expected_etag else "none (new blob)",
        )
    except Exception as error:
        logger.error(
            "Observation store upload failed: %s",
            error,
        )
        raise


def _latest_pipeline_date_dir(data_dir: Path) -> str | None:
    root = data_dir / "pipeline"
    if not root.is_dir():
        return None
    dirs = sorted(
        p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name)
    )
    return dirs[-1] if dirs else None


def publishable_blob_names(data_dir: Path, *, only_latest_pipeline: bool = True) -> list[str]:
    """Return allowlisted artifact blob names present under ``data_dir``.

    When ``only_latest_pipeline`` is true, restricts ``pipeline/<date>/`` files to
    the newest date directory so publishing does not re-upload the entire history.
    """
    if not data_dir.exists():
        return []
    latest = _latest_pipeline_date_dir(data_dir) if only_latest_pipeline else None
    names: list[str] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(data_dir).as_posix()
        if not _PUBLISHABLE_BLOB_PATTERN.fullmatch(relative):
            continue
        if (
            only_latest_pipeline
            and relative.startswith("pipeline/")
            and (latest is None or not relative.startswith(f"pipeline/{latest}/"))
        ):
            continue
        names.append(relative)
    return names


def publish_artifacts(
    data_dir: Path,
    container: BlobContainer | None = None,
    *,
    only_latest_pipeline: bool = True,
) -> int:
    """Upload genuine latest-retrain artifacts to the hydration blob.

    Uploads only the allowlisted set (see :data:`_PUBLISHABLE_BLOB_PATTERN`).
    Returns the number of blobs uploaded; ``0`` when blob env is unconfigured.
    """
    client = container if container is not None else open_publish_container()
    if client is None:
        return 0
    names = publishable_blob_names(data_dir, only_latest_pipeline=only_latest_pipeline)
    count = 0
    for relative in names:
        client.upload_blob(relative, (data_dir / relative).read_bytes())
        count += 1
    logger.info("published %d artifacts from %s to blob", count, data_dir)
    return count
