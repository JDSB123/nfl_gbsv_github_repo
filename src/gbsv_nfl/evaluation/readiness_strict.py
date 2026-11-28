"""Strict fail-closed readiness gates for the hosted NFL serving surface.

This module supersedes the older compatibility gate in ``readiness.py``. It validates
fresh odds, a clean/fresh pipeline manifest, artifact structure, model promotion state,
and complete 15-target coverage before serving predictions.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.evaluation.readiness_observations import collect_readiness_observations
from gbsv_nfl.evaluation.stats_card_source import STATS_DERIVED_TARGETS
from gbsv_nfl.storage.observation_store import create_observation_store

TARGETS_BY_SEGMENT: dict[str, tuple[str, ...]] = {
    "FG": ("home_win", "home_cover", "over", "away_team_total", "home_team_total"),
    "1H": (
        "home_win_1h",
        "home_cover_1h",
        "over_1h",
        "away_team_total_1h",
        "home_team_total_1h",
    ),
    "1Q": (
        "home_win_1q",
        "home_cover_1q",
        "over_1q",
        "away_team_total_1q",
        "home_team_total_1q",
    ),
}
DEFAULT_REQUIRED_FG_TARGETS = TARGETS_BY_SEGMENT["FG"]
DEFAULT_REQUIRED_1H_TARGETS = TARGETS_BY_SEGMENT["1H"]
DEFAULT_REQUIRED_1Q_TARGETS = TARGETS_BY_SEGMENT["1Q"]
DEFAULT_REQUIRED_PREDICTION_TARGETS = tuple(
    target for segment in ("FG", "1H", "1Q") for target in TARGETS_BY_SEGMENT[segment]
)
ALLOWED_PREDICTION_TARGETS = frozenset(
    (*DEFAULT_REQUIRED_PREDICTION_TARGETS, "home_win_fg")
)
TARGET_SEGMENT = {
    target: segment for segment, targets in TARGETS_BY_SEGMENT.items() for target in targets
}
TARGET_SEGMENT["home_win_fg"] = "FG"
# Readiness tiers (2026-11-20, docs/audits/OPTIONAL_UNVALIDATED_TARGETS_2026-11-20.md).
# FG and 1H are core: a stub-quality target there blocks readiness. 1Q is optional: a
# 1Q target whose rows are still stub quality (not yet validated) is excluded from the
# required set, so it cannot hold up FG/1H. Its rows stay stub quality, so
# ``picks._build_pick_row`` keeps them DATA_QUALITY_BLOCK (research only: never a lean,
# bet or stake). Once the target validates, its rows lose the stub label and it counts
# as required again.
OPTIONAL_TARGET_SEGMENTS: frozenset[str] = frozenset({"1Q"})


@dataclass(frozen=True, slots=True)
class ReadinessThresholds:
    min_games_covered_today: int = 4
    min_full_15_groups_today: int = 1
    max_observation_age_hours: int = 8
    max_prediction_age_hours: int = 168
    required_prediction_targets: tuple[str, ...] = DEFAULT_REQUIRED_PREDICTION_TARGETS
    required_fg_targets: tuple[str, ...] = DEFAULT_REQUIRED_FG_TARGETS
    required_1h_targets: tuple[str, ...] = DEFAULT_REQUIRED_1H_TARGETS
    required_1q_targets: tuple[str, ...] = DEFAULT_REQUIRED_1Q_TARGETS
    optional_target_segments: frozenset[str] = OPTIONAL_TARGET_SEGMENTS
    min_rows_per_required_target: int = 1
    min_distinct_games_per_required_target: int = 1
    allow_source_gaps: bool = False


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    ready: bool
    generated_at_utc: str
    quote_date_utc: str
    blockers: tuple[str, ...]
    evidence: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ArtifactBundle:
    directory: Path | None
    predictions: list[dict[str, Any]]
    model_quality: dict[str, Any]
    pipeline_run: dict[str, Any]
    errors: tuple[str, ...]


def evaluate_readiness(
    data_dir: Path,
    *,
    now_utc: datetime | None = None,
    thresholds: ReadinessThresholds | None = None,
) -> ReadinessReport:
    ts = thresholds or ReadinessThresholds()
    _validate_thresholds(ts)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    window_start = now - timedelta(hours=ts.max_observation_age_hours)
    quote_date = now.date().isoformat()
    store = create_observation_store(data_dir)
    try:
        freshness, coverage = collect_readiness_observations(
            store, window_start, now, provider="the_odds_api", date_str=quote_date
        )
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    bundle = _load_artifacts(data_dir)
    blockers: list[str] = [f"pipeline artifact error: {error}" for error in bundle.errors]

    if freshness.observation_count == 0:
        blockers.append(
            "no observations within serving window "
            f"[{window_start.isoformat()}, {now.isoformat()}]"
        )
    if freshness.games_covered < ts.min_games_covered_today:
        blockers.append(
            "insufficient games covered in serving window: "
            f"{freshness.games_covered} < {ts.min_games_covered_today}"
        )
    full_15_count = sum(row.quoted_cell_count == 15 for row in coverage)
    if full_15_count < ts.min_full_15_groups_today:
        blockers.append(
            "insufficient bookmaker/event groups with full 15-cell coverage: "
            f"{full_15_count} < {ts.min_full_15_groups_today}"
        )
    last_observation = _parse_utc(freshness.last_observation_utc)
    if last_observation is None:
        blockers.append("observations are stale for serving window: none observed")
    elif now - last_observation > timedelta(hours=ts.max_observation_age_hours):
        blockers.append("observations are stale for serving window")

    run_completed = _parse_utc(bundle.pipeline_run.get("run_completed_utc"))
    if run_completed is None:
        blockers.append("pipeline manifest has no valid run_completed_utc")
    elif run_completed > now:
        blockers.append("pipeline manifest run_completed_utc is in the future")
    elif now - run_completed > timedelta(hours=ts.max_prediction_age_hours):
        blockers.append(
            f"prediction artifacts are older than {ts.max_prediction_age_hours} hours"
        )

    ingestion_errors = bundle.pipeline_run.get("ingestion_errors", [])
    source_gaps = bundle.pipeline_run.get("source_gaps", [])
    if not isinstance(ingestion_errors, list):
        blockers.append("pipeline manifest ingestion_errors must be a list")
        ingestion_errors = []
    if not isinstance(source_gaps, list):
        blockers.append("pipeline manifest source_gaps must be a list")
        source_gaps = []
    if ingestion_errors:
        blockers.append(f"pipeline manifest records {len(ingestion_errors)} ingestion errors")
    if source_gaps and not ts.allow_source_gaps:
        blockers.append(f"pipeline manifest records {len(source_gaps)} source gaps")

    prediction_evidence, prediction_blockers = _validate_predictions(bundle.predictions, ts)
    blockers.extend(prediction_blockers)
    quality_targets = bundle.model_quality.get("target_quality")
    if not isinstance(quality_targets, dict):
        blockers.append("model_quality.json target_quality must be an object")
    else:
        required = set(_required_targets(ts))
        missing_quality = sorted(required - set(quality_targets))
        if missing_quality:
            blockers.append(
                "model quality artifact missing required targets: " + ", ".join(missing_quality)
            )

    evidence = {
        "freshness": asdict(freshness),
        "coverage": {"report_count": len(coverage), "full_15_count": full_15_count},
        "serving_window": {
            "start_utc": window_start.isoformat(),
            "end_utc": now.isoformat(),
            "max_observation_age_hours": ts.max_observation_age_hours,
            "observation_count": freshness.observation_count,
        },
        "pipeline": {
            "directory": str(bundle.directory) if bundle.directory else None,
            "errors": list(bundle.errors),
            "run_completed_utc": run_completed.isoformat() if run_completed else None,
            "max_prediction_age_hours": ts.max_prediction_age_hours,
            "ingestion_error_count": len(ingestion_errors),
            "source_gap_count": len(source_gaps),
            "manifest": bundle.pipeline_run,
            "model_quality": bundle.model_quality,
        },
        "predictions": prediction_evidence,
    }
    return ReadinessReport(
        ready=not blockers,
        generated_at_utc=now.isoformat(),
        quote_date_utc=quote_date,
        blockers=tuple(dict.fromkeys(blockers)),
        evidence=evidence,
    )


def _validate_thresholds(thresholds: ReadinessThresholds) -> None:
    if thresholds.max_observation_age_hours <= 0:
        raise ValueError("max_observation_age_hours must be positive")
    if thresholds.max_prediction_age_hours <= 0:
        raise ValueError("max_prediction_age_hours must be positive")
    if thresholds.min_rows_per_required_target <= 0:
        raise ValueError("min_rows_per_required_target must be positive")
    if thresholds.min_distinct_games_per_required_target <= 0:
        raise ValueError("min_distinct_games_per_required_target must be positive")


def _required_targets(thresholds: ReadinessThresholds) -> tuple[str, ...]:
    targets = (
        *thresholds.required_prediction_targets,
        *thresholds.required_fg_targets,
        *thresholds.required_1h_targets,
        *thresholds.required_1q_targets,
    )
    return tuple(dict.fromkeys(targets))


def _validate_predictions(
    rows: list[dict[str, Any]], thresholds: ReadinessThresholds
) -> tuple[dict[str, Any], list[str]]:
    blockers: list[str] = []
    counts: Counter[str] = Counter()
    games_by_target: dict[str, set[str]] = {}
    duplicates = 0
    missing_identity = 0
    missing_quality = 0
    seen: set[tuple[str, str]] = set()
    stub_targets: set[str] = set()
    clv_values: list[Any] = []
    for row in rows:
        game_id = row.get("game_id")
        target = row.get("target")
        quality = row.get("model_quality")
        if not isinstance(game_id, str) or not isinstance(target, str):
            missing_identity += 1
            continue
        counts[target] += 1
        games_by_target.setdefault(target, set()).add(game_id)
        key = (game_id, target)
        if key in seen:
            duplicates += 1
        seen.add(key)
        if not isinstance(quality, str) or not quality:
            missing_quality += 1
        elif quality.endswith("_stub") and target not in STATS_DERIVED_TARGETS:
            # STATS_DERIVED_TARGETS are served from the validated stats derivation
            # (``stats_derived_validated_v1``), not the stub artifact; their artifact
            # quality label is stale and must not be reported as a stub blocker.
            stub_targets.add(target)
        if "clv" in row:
            clv_values.append(row.get("clv"))

    unknown = sorted(set(counts) - ALLOWED_PREDICTION_TARGETS)
    required = _required_targets(thresholds)
    invalid_requirements = sorted(set(required) - ALLOWED_PREDICTION_TARGETS)
    if missing_identity:
        blockers.append(f"prediction artifacts have {missing_identity} rows without game_id/target")
    if missing_quality:
        blockers.append(f"prediction artifacts have {missing_quality} rows without model_quality")
    if duplicates:
        blockers.append(f"prediction artifacts contain {duplicates} duplicate game/target rows")
    if unknown:
        blockers.append("prediction artifacts contain unknown targets: " + ", ".join(unknown))
    if invalid_requirements:
        blockers.append("readiness requires unknown targets: " + ", ".join(invalid_requirements))
    # Unvalidated optional targets are research-only and do not block other markets.
    excluded_optional = sorted(
        target
        for target in set(required) & stub_targets
        if TARGET_SEGMENT.get(target) in thresholds.optional_target_segments
    )
    required_stubs = sorted(set(required) & stub_targets - set(excluded_optional))
    if required_stubs:
        blockers.append(
            "model quality is still stub for required targets: "
            + ", ".join(required_stubs)
        )
    low_rows = [
        target
        for target in required
        if counts.get(target, 0) < thresholds.min_rows_per_required_target
    ]
    if low_rows:
        blockers.append(
            "prediction artifacts missing required target row counts: "
            + ", ".join(low_rows)
        )
    distinct_counts = {target: len(games) for target, games in games_by_target.items()}
    low_games = [
        target
        for target in required
        if distinct_counts.get(target, 0) < thresholds.min_distinct_games_per_required_target
    ]
    if low_games:
        blockers.append(
            "prediction artifacts missing required target game coverage: "
            + ", ".join(low_games)
        )
    segment_requirements = {
        "FG": list(thresholds.required_fg_targets),
        "1H": list(thresholds.required_1h_targets),
        "1Q": list(thresholds.required_1q_targets),
    }
    segment_errors: list[str] = []
    for segment, targets in segment_requirements.items():
        for target in targets:
            if TARGET_SEGMENT.get(target) != segment:
                segment_errors.append(f"{segment}:{target}")
    if segment_errors:
        blockers.append("invalid segment target requirements: " + ", ".join(segment_errors))

    return (
        {
            "latest_count": len(rows),
            "target_counts": dict(counts),
            "target_distinct_game_counts": distinct_counts,
            "required_targets": list(required),
            "required_targets_by_segment": segment_requirements,
            "unknown_targets": unknown,
            "duplicate_game_target_rows": duplicates,
            "rows_missing_identity": missing_identity,
            "rows_missing_model_quality": missing_quality,
            "stub_targets": sorted(stub_targets),
            "stub_required_targets": required_stubs,
            "optional_target_segments": sorted(thresholds.optional_target_segments),
            "excluded_unvalidated_optional_targets": excluded_optional,
            "has_non_null_clv": any(value is not None for value in clv_values),
            "min_rows_per_required_target": thresholds.min_rows_per_required_target,
            "min_distinct_games_per_required_target": (
                thresholds.min_distinct_games_per_required_target
            ),
        },
        blockers,
    )


def _load_artifacts(data_dir: Path) -> ArtifactBundle:
    root = data_dir / "pipeline"
    if not root.is_dir():
        return ArtifactBundle(None, [], {}, {}, (f"pipeline artifact root missing: {root}",))
    directories = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "predictions.json").is_file()
    )
    if not directories:
        directories = sorted(path for path in root.iterdir() if path.is_dir())
    if not directories:
        return ArtifactBundle(None, [], {}, {}, ("no pipeline artifact directories found",))
    directory = directories[-1]
    errors: list[str] = []
    predictions = _load_list(directory / "predictions.json", errors)
    quality = _load_object(directory / "model_quality.json", errors)
    run = _load_object(directory / "pipeline_run.json", errors)
    return ArtifactBundle(directory, predictions, quality, run, tuple(errors))


def _load_list(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    payload = _load_json(path, errors)
    if payload is None:
        return []
    if not isinstance(payload, list):
        errors.append(f"artifact is not a JSON list: {path}")
        return []
    rows: list[dict[str, Any]] = []
    non_objects = 0
    for item in payload:
        if isinstance(item, dict):
            rows.append(item)
        else:
            non_objects += 1
    if non_objects:
        errors.append(f"artifact has {non_objects} non-object rows: {path}")
    return rows


def _load_object(path: Path, errors: list[str]) -> dict[str, Any]:
    payload = _load_json(path, errors)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        errors.append(f"artifact is not a JSON object: {path}")
        return {}
    return payload


def _load_json(path: Path, errors: list[str]) -> Any:
    if not path.is_file():
        errors.append(f"artifact missing: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        errors.append(f"artifact is not valid JSON ({path}): {error}")
        return None


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def parse_required_targets_csv(
    value: str | None, *, default: tuple[str, ...]
) -> tuple[str, ...]:
    if value is None:
        return default
    parsed = tuple(
        dict.fromkeys(
            token.strip().lower() for token in value.split(",") if token.strip()
        )
    )
    if not parsed:
        raise ValueError("required target list was provided but contains no targets")
    unknown = sorted(set(parsed) - ALLOWED_PREDICTION_TARGETS)
    if unknown:
        raise ValueError("required target list contains unknown targets: " + ", ".join(unknown))
    return parsed
