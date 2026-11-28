"""Prediction artifact storage for train/predict separation.

DESIGN: Instead of serializing sklearn models (complex with walk-forward cross-validation),
we serialize the complete predictions DataFrame from daily training runs. Kickoff windows
load and filter these predictions for current games only, avoiding expensive retraining.

This achieves the operational goal (avoid training on kickoff windows) while being
compatible with the existing walk-forward training architecture.
"""

import gzip
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_VERSION = "2.0"
# Daily runs are Mon/Thu/Sat/Sun 03:00 UTC; the widest gap (Mon -> Thu night
# kickoffs) is ~94h. Anything older means a daily run was missed: retrain.
MAX_ARTIFACT_AGE = timedelta(hours=96)
BLOB_CACHE_PREFIX = "predictions-cache/v2"
# Source that determines the *trained* artifact. Any edit here invalidates cached
# artifacts and forces a full retrain (~35-45 min on Flex).
#
# Only the import closure of the training entry points under ``models/`` and
# ``features/`` is hashed. Until 2026-11-02 every file under ``models/`` was hashed,
# so a board-time-only edit (PR 1146: ``models/stats_ensemble.py``, which runs in
# ``pipeline/board.py`` and never touches the trained predictions) rejected the
# cached artifact and made the 15-minute scoring timer retrain inline.
_TRAINING_ROOTS = (
    "models/baseline.py",
    "models/bakeoff.py",
    "models/quality.py",
    "models/feature_policy.py",
    "models/__init__.py",
    "features/__init__.py",
)
_TRAINING_SCOPES = ("models", "features")
_ALWAYS_FINGERPRINTED = (
    "pipeline/model_pipeline.py",
    "pipeline/model_artifacts.py",
)
_fingerprint_cache: str | None = None


def _module_file(root: Path, module: str) -> Path | None:
    parts = module.split(".")
    if not parts or parts[0] != root.name:
        return None
    base = root.joinpath(*parts[1:])
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def training_fingerprint_files(root: Path | None = None) -> list[Path]:
    """Sorted source files whose content determines the trained artifact.

    Static (AST) import closure of ``_TRAINING_ROOTS`` restricted to
    ``_TRAINING_SCOPES``, including imports made inside functions.
    """
    import ast

    package = root or Path(__file__).resolve().parent.parent
    seen: set[Path] = set()
    pending = [package / rel for rel in _TRAINING_ROOTS]
    while pending:
        path = pending.pop()
        if path in seen or not path.is_file():
            continue
        rel_top = path.relative_to(package).parts[0]
        if rel_top not in _TRAINING_SCOPES:
            continue
        seen.add(path)
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            for module in modules:
                target = _module_file(package, module)
                if target is not None and target not in seen:
                    pending.append(target)
    for rel in _ALWAYS_FINGERPRINTED:
        seen.add(package / rel)
    return sorted(seen)


def model_code_fingerprint() -> str:
    """Hash of the training source shipped in this deployment."""
    global _fingerprint_cache
    if _fingerprint_cache is None:
        root = Path(__file__).resolve().parent.parent
        digest = hashlib.sha256()
        for path in training_fingerprint_files(root):
            if not path.is_file():
                continue
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
        _fingerprint_cache = digest.hexdigest()[:32]
    return _fingerprint_cache


def _blob_dir(season: int) -> str:
    return f"{BLOB_CACHE_PREFIX}/season-{season}"


def _open_blob_container() -> Any:
    try:
        from gbsv_nfl.storage.blob_sync import open_container

        return open_container()
    except Exception:
        logger.warning("model cache: blob container unavailable", exc_info=True)
        return None


@dataclass(frozen=True)
class PredictionArtifact:
    """Metadata for serialized predictions from a training run."""
    
    manifest_version: str
    trained_at_utc: datetime
    season: int
    train_min_season: int
    training_data_hash: str
    dataset_row_count: int
    model_input_policy_version: str
    prediction_count: int
    target_count: int
    artifact_path: str
    model_code_fingerprint: str = ""
    features_path: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "trained_at_utc": self.trained_at_utc.isoformat(),
            "season": self.season,
            "train_min_season": self.train_min_season,
            "training_data_hash": self.training_data_hash,
            "dataset_row_count": self.dataset_row_count,
            "model_input_policy_version": self.model_input_policy_version,
            "prediction_count": self.prediction_count,
            "target_count": self.target_count,
            "artifact_path": self.artifact_path,
            "model_code_fingerprint": self.model_code_fingerprint,
            "features_path": self.features_path,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionArtifact":
        return cls(
            manifest_version=data["manifest_version"],
            trained_at_utc=datetime.fromisoformat(data["trained_at_utc"]),
            season=data["season"],
            train_min_season=data["train_min_season"],
            training_data_hash=data["training_data_hash"],
            dataset_row_count=data["dataset_row_count"],
            model_input_policy_version=data["model_input_policy_version"],
            prediction_count=data["prediction_count"],
            target_count=data["target_count"],
            artifact_path=data["artifact_path"],
            model_code_fingerprint=str(data.get("model_code_fingerprint", "")),
            features_path=str(data.get("features_path", "")),
        )


def compute_training_data_hash(df: Any) -> str:
    """Compute stable hash of training dataset for cache invalidation.
    
    Uses: shape, column names, and sample of row hashes.
    """
    parts = [
        f"shape={df.shape}",
        f"columns={sorted(df.columns.tolist())}",
        f"seasons={sorted(df['season'].unique().tolist())}",
    ]
    
    # Sample row hashes (first/last 10 rows for reproducibility)
    sample_indices = list(range(min(10, len(df)))) + \
                    list(range(max(0, len(df) - 10), len(df)))
    for idx in sorted(set(sample_indices)):
        row_str = df.iloc[idx].to_json()
        parts.append(hashlib.sha256(row_str.encode()).hexdigest()[:16])
    
    combined = "|".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:32]


def save_prediction_artifact(
    data_dir: Path,
    season: int,
    train_min_season: int,
    dataset_row_count: int,
    training_data_hash: str,
    model_input_policy_version: str,
    predictions: list[dict[str, Any]],
    target_count: int,
    now_utc: datetime,
    *,
    features_path: Path | None = None,
    container: Any = None,
) -> PredictionArtifact:
    """Save trained predictions locally and to the blob model cache.

    /tmp is ephemeral on Flex, so kickoff windows on a fresh instance used to find
    no artifact and retrain from scratch. The blob copy lets them reuse the daily
    run. Blob writes are best effort and the manifest is written last, so a reader
    never sees a manifest whose payload is missing.
    """
    artifacts_dir = data_dir / "predictions-cache" / f"season-{season}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    timestamp_str = now_utc.strftime("%Y%m%dT%H%M%SZ")
    artifact_path = artifacts_dir / f"predictions-{timestamp_str}.json"
    payload = json.dumps(predictions, allow_nan=False).encode("utf-8")
    artifact_path.write_bytes(payload)

    cached_features = ""
    if features_path is not None and features_path.exists():
        features_copy = artifacts_dir / f"features-{timestamp_str}.json"
        if features_copy != features_path:
            features_copy.write_bytes(features_path.read_bytes())
        cached_features = str(features_copy.relative_to(data_dir))

    artifact = PredictionArtifact(
        manifest_version=MANIFEST_VERSION,
        trained_at_utc=now_utc,
        season=season,
        train_min_season=train_min_season,
        training_data_hash=training_data_hash,
        dataset_row_count=dataset_row_count,
        model_input_policy_version=model_input_policy_version,
        prediction_count=len(predictions),
        target_count=target_count,
        artifact_path=str(artifact_path.relative_to(data_dir)),
        model_code_fingerprint=model_code_fingerprint(),
        features_path=cached_features,
    )
    manifest = json.dumps(artifact.to_dict(), indent=2)
    (artifacts_dir / f"manifest-{timestamp_str}.json").write_text(manifest, encoding="utf-8")
    (artifacts_dir / "manifest-latest.json").write_text(manifest, encoding="utf-8")

    blob = container if container is not None else _open_blob_container()
    if blob is not None:
        try:
            blob_dir = _blob_dir(season)
            blob.upload_blob(
                f"{blob_dir}/predictions-{timestamp_str}.json.gz", gzip.compress(payload, 6)
            )
            if cached_features:
                blob.upload_blob(
                    f"{blob_dir}/features-{timestamp_str}.json.gz",
                    gzip.compress((data_dir / cached_features).read_bytes(), 6),
                )
            blob.upload_blob(f"{blob_dir}/manifest-latest.json", manifest.encode("utf-8"))
            logger.info("model cache: published %s to blob", timestamp_str)
        except Exception:
            logger.warning("model cache: blob publish failed; local only", exc_info=True)

    logger.info(
        "Saved prediction artifact: predictions=%d, targets=%d, hash=%s, fingerprint=%s",
        len(predictions),
        target_count,
        training_data_hash[:16],
        artifact.model_code_fingerprint[:12],
    )
    return artifact


def artifact_rejection_reason(
    artifact: PredictionArtifact,
    *,
    season: int,
    now_utc: datetime,
    model_input_policy_version: str | None = None,
    train_min_season: int | None = None,
) -> str | None:
    """Why a cached artifact must not be served (None when it is current)."""
    if artifact.manifest_version != MANIFEST_VERSION:
        return f"manifest_version {artifact.manifest_version} != {MANIFEST_VERSION}"
    if artifact.season != season:
        return f"season {artifact.season} != {season}"
    if (
        model_input_policy_version is not None
        and artifact.model_input_policy_version != model_input_policy_version
    ):
        return "model_input_policy_version mismatch"
    if train_min_season is not None and artifact.train_min_season != train_min_season:
        return "train_min_season mismatch"
    if artifact.model_code_fingerprint != model_code_fingerprint():
        return "model code fingerprint mismatch (new deployment)"
    trained = artifact.trained_at_utc
    if trained.tzinfo is None:
        return "trained_at_utc is not timezone-aware"
    age = now_utc - trained
    if age > MAX_ARTIFACT_AGE:
        return f"artifact age {age} exceeds {MAX_ARTIFACT_AGE}"
    if age < -timedelta(minutes=5):
        return "artifact trained in the future"
    return None


def _read_local(
    data_dir: Path, season: int
) -> tuple[PredictionArtifact, list[dict[str, Any]]] | None:
    manifest_path = data_dir / "predictions-cache" / f"season-{season}" / "manifest-latest.json"
    if not manifest_path.exists():
        logger.info("No local prediction artifact manifest: %s", manifest_path)
        return None
    try:
        artifact = PredictionArtifact.from_dict(json.loads(manifest_path.read_text("utf-8")))
        artifact_path = data_dir / artifact.artifact_path
        if not artifact_path.exists():
            logger.error("Prediction artifact file missing: %s", artifact_path)
            return None
        predictions = json.loads(artifact_path.read_text("utf-8"))
        return artifact, predictions
    except Exception:
        logger.exception("Failed to load local prediction artifact %s", manifest_path)
        return None


def _hydrate_from_blob(
    data_dir: Path, season: int, container: Any
) -> tuple[PredictionArtifact, list[dict[str, Any]]] | None:
    blob = container if container is not None else _open_blob_container()
    if blob is None:
        return None
    blob_dir = _blob_dir(season)
    try:
        raw_manifest = blob.download_blob(f"{blob_dir}/manifest-latest.json")
        if raw_manifest is None:
            logger.info("model cache: no blob manifest for season %d", season)
            return None
        artifact = PredictionArtifact.from_dict(json.loads(raw_manifest))
        stamp = artifact.trained_at_utc.strftime("%Y%m%dT%H%M%SZ")
        raw_preds = blob.download_blob(f"{blob_dir}/predictions-{stamp}.json.gz")
        if raw_preds is None:
            logger.warning("model cache: blob predictions missing for %s", stamp)
            return None
        preds_bytes = gzip.decompress(raw_preds)
        local_dir = data_dir / "predictions-cache" / f"season-{season}"
        local_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / artifact.artifact_path).parent.mkdir(parents=True, exist_ok=True)
        (data_dir / artifact.artifact_path).write_bytes(preds_bytes)
        if artifact.features_path:
            raw_features = blob.download_blob(f"{blob_dir}/features-{stamp}.json.gz")
            if raw_features is not None:
                (data_dir / artifact.features_path).parent.mkdir(parents=True, exist_ok=True)
                (data_dir / artifact.features_path).write_bytes(gzip.decompress(raw_features))
        (local_dir / "manifest-latest.json").write_text(
            json.dumps(artifact.to_dict(), indent=2), encoding="utf-8"
        )
        logger.info("model cache: hydrated %s from blob", stamp)
        return artifact, json.loads(preds_bytes)
    except Exception:
        logger.warning("model cache: blob hydrate failed", exc_info=True)
        return None


def latest_blob_manifest(container: Any, season: int) -> dict[str, Any] | None:
    """The blob model cache manifest (metadata only), or None when unreadable."""
    blob = container if container is not None else _open_blob_container()
    if blob is None:
        return None
    try:
        raw = blob.download_blob(f"{_blob_dir(season)}/manifest-latest.json")
        if raw is None:
            return None
        data: dict[str, Any] = json.loads(raw)
        return data
    except Exception:
        logger.warning("model cache: manifest read failed", exc_info=True)
        return None


def load_latest_prediction_artifact(
    data_dir: Path,
    season: int,
    *,
    now_utc: datetime | None = None,
    model_input_policy_version: str | None = None,
    train_min_season: int | None = None,
    container: Any = None,
) -> tuple[PredictionArtifact, list[dict[str, Any]]] | None:
    """Load the latest current prediction artifact (local first, then blob).

    Returns None (caller retrains) when nothing is found or the artifact is stale
    or was produced by different model code/policy.
    """
    now = now_utc or datetime.now(UTC)
    for source in ("local", "blob"):
        loaded = (
            _read_local(data_dir, season)
            if source == "local"
            else _hydrate_from_blob(data_dir, season, container)
        )
        if loaded is None:
            continue
        artifact, predictions = loaded
        reason = artifact_rejection_reason(
            artifact,
            season=season,
            now_utc=now,
            model_input_policy_version=model_input_policy_version,
            train_min_season=train_min_season,
        )
        if reason is None and len(predictions) != artifact.prediction_count:
            reason = "prediction_count mismatch"
        if reason is not None:
            logger.warning("model cache: rejecting %s artifact: %s", source, reason)
            continue
        logger.info(
            "Loaded prediction artifact (%s): season=%d, trained_at=%s, predictions=%d, hash=%s",
            source,
            artifact.season,
            artifact.trained_at_utc.isoformat(),
            len(predictions),
            artifact.training_data_hash[:16],
        )
        return artifact, predictions
    return None


# Reasons a cached artifact may still be *served* (flagged stale) by the scoring
# timer while ``model_train_timer`` retrains. Policy, season, train window and
# manifest-version mismatches are never served.
STALE_SERVE_MAX_AGE = timedelta(days=14)


def _stale_servable(reason: str) -> bool:
    return reason.startswith("model code fingerprint mismatch") or reason.startswith(
        "artifact age "
    )


def load_stale_prediction_artifact(
    data_dir: Path,
    season: int,
    *,
    now_utc: datetime | None = None,
    model_input_policy_version: str | None = None,
    train_min_season: int | None = None,
    container: Any = None,
) -> tuple[PredictionArtifact, list[dict[str, Any]], str] | None:
    """Last-good artifact rejected only for code fingerprint or age.

    Used when training is decoupled from scoring: the 15-minute timer keeps
    serving the last trained predictions (and says why they are stale) instead of
    retraining inline for 35-45 minutes. Returns ``(artifact, predictions, reason)``.
    """
    now = now_utc or datetime.now(UTC)
    for source in ("local", "blob"):
        loaded = (
            _read_local(data_dir, season)
            if source == "local"
            else _hydrate_from_blob(data_dir, season, container)
        )
        if loaded is None:
            continue
        artifact, predictions = loaded
        reason = artifact_rejection_reason(
            artifact,
            season=season,
            now_utc=now,
            model_input_policy_version=model_input_policy_version,
            train_min_season=train_min_season,
        )
        if reason is None or len(predictions) != artifact.prediction_count:
            continue
        if not _stale_servable(reason):
            continue
        trained = artifact.trained_at_utc
        if trained.tzinfo is None or now - trained > STALE_SERVE_MAX_AGE:
            continue
        logger.warning(
            "MODEL_ARTIFACT_STALE_SERVED: source=%s trained_at=%s reason=%s",
            source,
            trained.isoformat(),
            reason,
        )
        return artifact, predictions, reason
    return None
