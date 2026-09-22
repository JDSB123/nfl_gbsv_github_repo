"""Local readiness gates for fail-closed serving behavior."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date, generate_freshness_report

ALLOWED_PREDICTION_TARGETS = frozenset(
    {
        "home_win",
        "home_cover",
        "over",
        "home_win_1h",
        "home_cover_1h",
        "over_1h",
        "home_win_1q",
        "home_cover_1q",
        "over_1q",
        "home_win_fg",
    }
)

TARGET_SEGMENT = {
    "home_win": "FG",
    "home_cover": "FG",
    "over": "FG",
    "home_win_fg": "FG",
    "home_win_1h": "1H",
    "home_cover_1h": "1H",
    "over_1h": "1H",
    "home_win_1q": "1Q",
    "home_cover_1q": "1Q",
    "over_1q": "1Q",
}

DEFAULT_REQUIRED_PREDICTION_TARGETS = (
    "home_win",
    "home_cover",
    "over",
    "home_win_1h",
    "home_win_1q",
)

DEFAULT_REQUIRED_FG_TARGETS = ("home_win",)
DEFAULT_REQUIRED_1H_TARGETS = ("home_win_1h",)
DEFAULT_REQUIRED_1Q_TARGETS = ("home_win_1q",)


@dataclass(frozen=True, slots=True)
class ReadinessThresholds:
    min_games_covered_today: int = 4
    min_full_15_groups_today: int = 1
    max_observation_age_hours: int = 8
    required_prediction_targets: tuple[str, ...] = DEFAULT_REQUIRED_PREDICTION_TARGETS
    required_fg_targets: tuple[str, ...] = DEFAULT_REQUIRED_FG_TARGETS
    required_1h_targets: tuple[str, ...] = DEFAULT_REQUIRED_1H_TARGETS
    required_1q_targets: tuple[str, ...] = DEFAULT_REQUIRED_1Q_TARGETS
    min_rows_per_required_target: int = 1
    min_distinct_games_per_required_target: int = 1


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    ready: bool
    generated_at_utc: str
    quote_date_utc: str
    blockers: tuple[str, ...]
    evidence: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PredictionArtifactLoad:
    rows: list[dict[str, Any]]
    path: str | None
    errors: tuple[str, ...]


def evaluate_readiness(
    data_dir: Path,
    *,
    now_utc: datetime | None = None,
    thresholds: ReadinessThresholds | None = None,
) -> ReadinessReport:
    ts = thresholds or ReadinessThresholds()
    if ts.max_observation_age_hours <= 0:
        raise ValueError("max_observation_age_hours must be positive")
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    quote_date = now.date().isoformat()

    # Explicit serving window: only observations stamped inside
    # [now - max_observation_age_hours, now] are eligible. No quote date is inferred
    # from whatever happens to be latest in the store.
    window_start = now - timedelta(hours=ts.max_observation_age_hours)
    observations = _load_observations_in_window(data_dir, window_start, now)
    freshness = generate_freshness_report(
        observations,
        provider="the_odds_api",
        date_str=quote_date,
    )
    coverage = coverage_by_event_book_date(observations)
    prediction_load = _load_latest_predictions(data_dir)
    latest_predictions = prediction_load.rows

    blockers: list[str] = []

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

    full_15_count = sum(1 for row in coverage if row.quoted_cell_count == 15)
    if full_15_count < ts.min_full_15_groups_today:
        blockers.append(
            "no bookmaker/event group reached full 15-cell coverage"
        )

    last_observation = _parse_optional_utc(freshness.last_observation_utc)
    if freshness.last_observation_utc is not None and last_observation is None:
        blockers.append(
            f"last observation timestamp is unparseable: {freshness.last_observation_utc!r}"
        )
    elif last_observation is None:
        blockers.append("observations are stale for serving window: none observed")
    elif now - last_observation > timedelta(hours=ts.max_observation_age_hours):
        blockers.append("observations are stale for serving window")

    for error in prediction_load.errors:
        blockers.append(f"prediction artifact error: {error}")

    model_quality_values = {
        str(item.get("model_quality"))
        for item in latest_predictions
        if item.get("model_quality") is not None
    }
    rows_missing_model_quality = sum(
        1 for item in latest_predictions if item.get("model_quality") is None
    )
    if rows_missing_model_quality:
        blockers.append(
            f"prediction artifacts have {rows_missing_model_quality} rows without model_quality"
        )
    if not model_quality_values:
        blockers.append("model quality is still stub")
    # Stub quality blocks readiness only for targets the serving surface *requires*. Other
    # stub targets are surfaced in evidence and their cells are blocked by the pick card.
    stub_targets_by_name: dict[str, set[str]] = {}
    stub_rows_without_target = 0
    for item in latest_predictions:
        quality = item.get("model_quality")
        target_name = item.get("target")
        if not (isinstance(quality, str) and quality.endswith("_stub")):
            continue
        if target_name is None:
            stub_rows_without_target += 1
            continue
        stub_targets_by_name.setdefault(str(target_name), set()).add(quality)
    stub_targets = sorted(stub_targets_by_name)
    if stub_rows_without_target:
        blockers.append(
            f"model quality is still stub on {stub_rows_without_target} rows without a target"
        )
    required_for_stub_gate = set(ts.required_prediction_targets) | {
        *ts.required_fg_targets,
        *ts.required_1h_targets,
        *ts.required_1q_targets,
    }
    stub_required_targets = sorted(t for t in stub_targets if t in required_for_stub_gate)
    if stub_required_targets:
        blockers.append(
            "model quality is still stub for required targets: "
            + ", ".join(stub_required_targets)
        )

    clv_values = [item.get("clv") for item in latest_predictions if "clv" in item]
    if not clv_values or all(value is None for value in clv_values):
        blockers.append("clv is unavailable in latest predictions")

    target_values = [
        str(item.get("target"))
        for item in latest_predictions
        if item.get("target") is not None
    ]
    target_counts = Counter(target_values)
    unknown_targets = sorted(
        {target for target in target_counts if target not in ALLOWED_PREDICTION_TARGETS}
    )
    target_distinct_games: dict[str, set[str]] = {}
    duplicate_game_target_rows = 0
    rows_missing_identity = 0
    seen_game_target: set[tuple[str, str]] = set()
    for item in latest_predictions:
        game_id = item.get("game_id")
        target = item.get("target")
        if not isinstance(game_id, str) or not isinstance(target, str):
            rows_missing_identity += 1
            continue
        key = (game_id, target)
        if key in seen_game_target:
            duplicate_game_target_rows += 1
        else:
            seen_game_target.add(key)
            target_distinct_games.setdefault(target, set()).add(game_id)

    distinct_game_counts = {
        target: len(game_ids) for target, game_ids in target_distinct_games.items()
    }

    if rows_missing_identity:
        blockers.append(
            f"prediction artifacts have {rows_missing_identity} rows without game_id/target"
        )
    if latest_predictions and not target_values:
        blockers.append("prediction artifacts missing target labels")
    if unknown_targets:
        blockers.append("prediction artifacts contain unknown target labels")
    if duplicate_game_target_rows > 0:
        blockers.append("prediction artifacts contain duplicate game/target rows")

    required_targets = tuple(dict.fromkeys(ts.required_prediction_targets))
    missing_required_targets = [
        target
        for target in required_targets
        if target_counts.get(target, 0) < ts.min_rows_per_required_target
    ]
    if missing_required_targets:
        blockers.append(
            "prediction artifacts missing required target row counts: "
            + ", ".join(
                f"{target}<{ts.min_rows_per_required_target}"
                for target in missing_required_targets
            )
        )

    low_game_coverage_targets = [
        target
        for target in required_targets
        if distinct_game_counts.get(target, 0) < ts.min_distinct_games_per_required_target
    ]
    if low_game_coverage_targets:
        blockers.append(
            "prediction artifacts missing required target game coverage: "
            + ", ".join(
                f"{target}<{ts.min_distinct_games_per_required_target} games"
                for target in low_game_coverage_targets
            )
        )

    segment_requirements = _resolve_segment_requirements(ts)
    segment_requirement_errors: list[str] = []
    segment_missing_rows: dict[str, list[str]] = {"FG": [], "1H": [], "1Q": []}
    segment_low_games: dict[str, list[str]] = {"FG": [], "1H": [], "1Q": []}
    for segment, required in segment_requirements.items():
        for target in required:
            mapped = TARGET_SEGMENT.get(target)
            if mapped is None:
                segment_requirement_errors.append(
                    f"{segment}:{target} is not an allowed prediction target"
                )
                continue
            if mapped != segment:
                segment_requirement_errors.append(
                    f"{segment}:{target} does not belong to segment {segment}"
                )
                continue
            if target_counts.get(target, 0) < ts.min_rows_per_required_target:
                segment_missing_rows[segment].append(target)
            if distinct_game_counts.get(target, 0) < ts.min_distinct_games_per_required_target:
                segment_low_games[segment].append(target)

    if segment_requirement_errors:
        blockers.append(
            "invalid segment target requirements: " + ", ".join(segment_requirement_errors)
        )
    for segment, missing_targets in segment_missing_rows.items():
        if missing_targets:
            blockers.append(
                f"prediction artifacts missing {segment} target row counts: "
                + ", ".join(
                    f"{target}<{ts.min_rows_per_required_target}"
                    for target in missing_targets
                )
            )
    for segment, low_targets in segment_low_games.items():
        if low_targets:
            blockers.append(
                f"prediction artifacts missing {segment} target game coverage: "
                + ", ".join(
                    f"{target}<{ts.min_distinct_games_per_required_target} games"
                    for target in low_targets
                )
            )

    evidence = {
        "freshness": asdict(freshness),
        "coverage": {
            "report_count": len(coverage),
            "full_15_count": full_15_count,
        },
        "predictions": {
            "artifact_path": prediction_load.path,
            "artifact_errors": list(prediction_load.errors),
            "latest_count": len(latest_predictions),
            "model_quality_values": sorted(model_quality_values),
            "stub_targets": stub_targets,
            "stub_required_targets": stub_required_targets,
            "rows_missing_model_quality": rows_missing_model_quality,
            "rows_missing_identity": rows_missing_identity,
            "has_non_null_clv": any(value is not None for value in clv_values),
            "target_counts": dict(target_counts),
            "target_distinct_game_counts": dict(distinct_game_counts),
            "unknown_targets": unknown_targets,
            "duplicate_game_target_rows": duplicate_game_target_rows,
            "required_targets": list(required_targets),
            "required_targets_by_segment": {
                segment: list(targets)
                for segment, targets in segment_requirements.items()
            },
            "min_rows_per_required_target": ts.min_rows_per_required_target,
            "min_distinct_games_per_required_target": (
                ts.min_distinct_games_per_required_target
            ),
            "missing_required_targets": missing_required_targets,
            "low_game_coverage_targets": low_game_coverage_targets,
            "segment_requirement_errors": segment_requirement_errors,
            "segment_missing_rows": segment_missing_rows,
            "segment_low_games": segment_low_games,
        },
        "serving_window": {
            "start_utc": window_start.isoformat(),
            "end_utc": now.isoformat(),
            "max_observation_age_hours": ts.max_observation_age_hours,
            "observation_count": len(observations),
        },
    }
    return ReadinessReport(
        ready=not blockers,
        generated_at_utc=now.isoformat(),
        quote_date_utc=quote_date,
        blockers=tuple(blockers),
        evidence=evidence,
    )


def _load_observations_in_window(
    data_dir: Path,
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[OddsObservation, ...]:
    from gbsv_nfl.storage.observations import ObservationStore

    return ObservationStore(data_dir).between_utc(start_utc, end_utc)


def _load_latest_predictions(data_dir: Path) -> PredictionArtifactLoad:
    """Load the latest predictions artifact, reporting every structural problem."""
    pipeline_root = data_dir / "pipeline"
    if not pipeline_root.is_dir():
        return PredictionArtifactLoad(
            rows=[], path=None, errors=(f"pipeline artifact root missing: {pipeline_root}",)
        )
    date_dirs = sorted(path for path in pipeline_root.iterdir() if path.is_dir())
    if not date_dirs:
        return PredictionArtifactLoad(
            rows=[], path=None, errors=("no pipeline artifact directories found",)
        )
    latest_predictions_path = date_dirs[-1] / "predictions.json"
    path_text = str(latest_predictions_path)
    if not latest_predictions_path.is_file():
        return PredictionArtifactLoad(
            rows=[], path=path_text, errors=(f"predictions artifact missing: {path_text}",)
        )
    try:
        payload = json.loads(latest_predictions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return PredictionArtifactLoad(
            rows=[], path=path_text, errors=(f"predictions artifact is not valid JSON: {error}",)
        )
    if not isinstance(payload, list):
        return PredictionArtifactLoad(
            rows=[],
            path=path_text,
            errors=(f"predictions artifact is not a JSON list: {type(payload).__name__}",),
        )
    rows: list[dict[str, Any]] = []
    non_object_rows = 0
    for item in payload:
        if isinstance(item, dict):
            rows.append(item)
        else:
            non_object_rows += 1
    errors: tuple[str, ...] = ()
    if non_object_rows:
        errors = (f"predictions artifact has {non_object_rows} non-object rows",)
    return PredictionArtifactLoad(rows=rows, path=path_text, errors=errors)


def _parse_optional_utc(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def parse_required_targets_csv(value: str | None, *, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated target list.

    ``None`` (setting not provided) yields ``default``. A provided-but-empty value is a
    configuration error and raises rather than silently reverting to the default.
    """
    if value is None:
        return default
    parsed: list[str] = []
    for token in value.split(","):
        normalized = token.strip().lower()
        if not normalized:
            continue
        parsed.append(normalized)
    if not parsed:
        raise ValueError("required target list was provided but contains no targets")
    unknown = sorted({target for target in parsed if target not in ALLOWED_PREDICTION_TARGETS})
    if unknown:
        raise ValueError(f"required target list contains unknown targets: {', '.join(unknown)}")
    # Preserve order while removing duplicates.
    return tuple(dict.fromkeys(parsed))


def _resolve_segment_requirements(thresholds: ReadinessThresholds) -> dict[str, tuple[str, ...]]:
    fg = tuple(dict.fromkeys(thresholds.required_fg_targets))
    h1 = tuple(dict.fromkeys(thresholds.required_1h_targets))
    q1 = tuple(dict.fromkeys(thresholds.required_1q_targets))

    global_targets = tuple(dict.fromkeys(thresholds.required_prediction_targets))
    global_override = global_targets != DEFAULT_REQUIRED_PREDICTION_TARGETS
    segment_defaults_unchanged = (
        fg == DEFAULT_REQUIRED_FG_TARGETS
        and h1 == DEFAULT_REQUIRED_1H_TARGETS
        and q1 == DEFAULT_REQUIRED_1Q_TARGETS
    )

    # Backward compatibility: if caller sets only required_prediction_targets,
    # derive segment requirements from that explicit global set.
    if global_override and segment_defaults_unchanged:
        derived: dict[str, list[str]] = {"FG": [], "1H": [], "1Q": []}
        for target in global_targets:
            segment = TARGET_SEGMENT.get(target)
            if segment is not None:
                derived[segment].append(target)
        return {
            "FG": tuple(dict.fromkeys(derived["FG"])),
            "1H": tuple(dict.fromkeys(derived["1H"])),
            "1Q": tuple(dict.fromkeys(derived["1Q"])),
        }

    return {"FG": fg, "1H": h1, "1Q": q1}
