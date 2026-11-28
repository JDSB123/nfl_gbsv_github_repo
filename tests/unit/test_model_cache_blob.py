"""Prediction/model cache persisted to blob so kickoff windows reuse the daily run."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gbsv_nfl.pipeline import model_artifacts as ma


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)


NOW = datetime(2026, 10, 18, 3, 0, tzinfo=UTC)
PREDS = [{"game_id": "g1", "target": "home_win", "prob": 0.6}]


def _save(data_dir: Path, container: FakeContainer, now: datetime = NOW) -> ma.PredictionArtifact:
    features = data_dir / "pipeline" / "2026-10-18" / "features.json"
    features.parent.mkdir(parents=True, exist_ok=True)
    features.write_text('[{"game_id": "g1"}]', encoding="utf-8")
    return ma.save_prediction_artifact(
        data_dir=data_dir,
        season=2026,
        train_min_season=2018,
        dataset_row_count=1,
        training_data_hash="h" * 32,
        model_input_policy_version="policy-1",
        predictions=PREDS,
        target_count=1,
        now_utc=now,
        features_path=features,
        container=container,
    )


def _load(
    data_dir: Path, container: FakeContainer, **kw: object
) -> tuple[ma.PredictionArtifact, list[dict[str, object]]] | None:
    args: dict[str, object] = {
        "now_utc": NOW + timedelta(hours=9),
        "model_input_policy_version": "policy-1",
        "train_min_season": 2018,
        "container": container,
    }
    args.update(kw)
    return ma.load_latest_prediction_artifact(data_dir, 2026, **args)  # type: ignore[arg-type]


def test_fresh_instance_hydrates_from_blob(tmp_path: Path) -> None:
    container = FakeContainer()
    _save(tmp_path / "daily", container)
    assert set(container.blobs) == {
        "predictions-cache/v2/season-2026/predictions-20261018T030000Z.json.gz",
        "predictions-cache/v2/season-2026/features-20261018T030000Z.json.gz",
        "predictions-cache/v2/season-2026/manifest-latest.json",
    }
    cold = tmp_path / "kickoff"  # empty /tmp on a new Flex instance
    loaded = _load(cold, container)
    assert loaded is not None
    artifact, preds = loaded
    assert preds == PREDS
    assert (cold / artifact.features_path).read_text(encoding="utf-8") == '[{"game_id": "g1"}]'


@pytest.mark.parametrize(
    ("kw", "mutate"),
    [
        ({"now_utc": NOW + ma.MAX_ARTIFACT_AGE + timedelta(minutes=1)}, None),
        ({"model_input_policy_version": "policy-2"}, None),
        ({"train_min_season": 2020}, None),
        ({}, {"model_code_fingerprint": "different-deploy"}),
        ({}, {"manifest_version": "1.0"}),
        ({}, {"prediction_count": 99}),
    ],
)
def test_stale_or_mismatched_artifact_is_rejected(
    tmp_path: Path, kw: dict[str, object], mutate: dict[str, object] | None
) -> None:
    container = FakeContainer()
    _save(tmp_path / "daily", container)
    if mutate:
        name = "predictions-cache/v2/season-2026/manifest-latest.json"
        manifest = json.loads(container.blobs[name])
        manifest.update(mutate)
        container.blobs[name] = json.dumps(manifest).encode()
    assert _load(tmp_path / "kickoff", container, **kw) is None


def test_stale_local_falls_back_to_current_blob(tmp_path: Path) -> None:
    container = FakeContainer()
    data_dir = tmp_path / "warm"
    _save(data_dir, FakeContainer(), now=NOW - timedelta(days=6))  # old local only
    _save(tmp_path / "daily", container)  # current daily run in blob
    loaded = _load(data_dir, container)
    assert loaded is not None
    assert loaded[0].trained_at_utc == NOW


def test_missing_payload_never_served(tmp_path: Path) -> None:
    container = FakeContainer()
    _save(tmp_path / "daily", container)
    del container.blobs["predictions-cache/v2/season-2026/predictions-20261018T030000Z.json.gz"]
    assert _load(tmp_path / "kickoff", container) is None


def test_blob_failure_keeps_local_save(tmp_path: Path) -> None:
    class Broken(FakeContainer):
        def upload_blob(self, name: str, data: bytes) -> None:
            raise OSError("blob down")

    artifact = _save(tmp_path, Broken())
    assert (tmp_path / artifact.artifact_path).exists()
    assert _load(tmp_path, FakeContainer()) is not None


def test_fingerprint_is_stable() -> None:
    assert ma.model_code_fingerprint() == ma.model_code_fingerprint()
    assert len(ma.model_code_fingerprint()) == 32
