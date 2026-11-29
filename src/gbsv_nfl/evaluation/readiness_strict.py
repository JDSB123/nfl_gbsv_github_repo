"""Strict fail-closed readiness gates for the hosted NFL serving surface.

This module supersedes the older compatibility gate in ``readiness.py``. It validates
fresh odds and the published prediction board (fresh, stats-only, and covering every
required target with a validated derivation) before serving predictions. Every served
projection comes from that board; retained Stack B pipeline artifacts are not read.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.evaluation.readiness_observations import collect_readiness_observations
from gbsv_nfl.evaluation.stats_card_source import (
    STATS_DERIVED_TARGETS,
    BoardSnapshot,
    board_servable_game_count,
    board_target_rows,
    board_validity_problem,
    load_board_snapshot,
)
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




def evaluate_readiness(
    data_dir: Path,
    *,
    now_utc: datetime | None = None,
    thresholds: ReadinessThresholds | None = None,
    board: BoardSnapshot | None = None,
) -> ReadinessReport:
    """Evaluate the serving gates.

    ``board`` is the board snapshot the caller will also build the card from; pass it so
    readiness certifies exactly the board that is served. Without it the published board
    is loaded here (one read). ``evidence.board.identity`` names the board evaluated.
    """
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
    snapshot = board if board is not None else load_board_snapshot(data_dir)
    published, board_load_error = snapshot.board, snapshot.load_error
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

    board_generated = _parse_utc(published.get("generated_at_utc"))
    primary_output = published.get("primary_output")
    board_problem = board_validity_problem(published, now, ts.max_prediction_age_hours)
    if board_problem is not None:
        blockers.append(board_problem)

    board_rows = board_target_rows(published, ALLOWED_PREDICTION_TARGETS)
    # The coverage thresholds were sized for Stack B artifacts, which held predictions for
    # hundreds of games; the board holds only upcoming games. Require each target to cover
    # every servable board game, up to the configured threshold.
    servable_games = board_servable_game_count(published)
    coverage_ts = replace(
        ts,
        min_rows_per_required_target=max(1, min(ts.min_rows_per_required_target, servable_games)),
        min_distinct_games_per_required_target=max(
            1, min(ts.min_distinct_games_per_required_target, servable_games)
        ),
    )
    prediction_evidence, prediction_blockers = _validate_predictions(board_rows, coverage_ts)
    prediction_evidence["servable_board_games"] = servable_games
    prediction_evidence["configured_min_rows_per_required_target"] = (
        ts.min_rows_per_required_target
    )
    prediction_evidence["configured_min_distinct_games_per_required_target"] = (
        ts.min_distinct_games_per_required_target
    )
    blockers.extend(prediction_blockers)

    evidence = {
        "freshness": asdict(freshness),
        "coverage": {"report_count": len(coverage), "full_15_count": full_15_count},
        "serving_window": {
            "start_utc": window_start.isoformat(),
            "end_utc": now.isoformat(),
            "max_observation_age_hours": ts.max_observation_age_hours,
            "observation_count": freshness.observation_count,
        },
        "board": {
            "available": bool(published),
            "load_error": board_load_error,
            "validity_problem": board_problem,
            "run_id": published.get("run_id"),
            "identity": snapshot.identity,
            "generated_at_utc": board_generated.isoformat() if board_generated else None,
            "primary_output": primary_output,
            "game_count": published.get("game_count"),
            "max_prediction_age_hours": ts.max_prediction_age_hours,
            # Which coefficient set built this board (registry version or in-code baseline).
            "coefficient_version": published.get("coefficient_version"),
            "coefficient_source": published.get("coefficient_source"),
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
        blockers.append(f"board predictions have {missing_identity} rows without game_id/target")
    if missing_quality:
        blockers.append(f"board predictions have {missing_quality} rows without model_quality")
    if duplicates:
        blockers.append(f"board predictions contain {duplicates} duplicate game/target rows")
    if unknown:
        blockers.append("board predictions contain unknown targets: " + ", ".join(unknown))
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
    def optional(target: str) -> bool:
        return TARGET_SEGMENT.get(target) in thresholds.optional_target_segments

    # Optional segments (1Q) never hold up FG/1H: short coverage there is reported, not
    # blocking (the card blocks those cells individually).
    short_optional = sorted(
        target
        for target in required
        if optional(target)
        and (
            counts.get(target, 0) < thresholds.min_rows_per_required_target
            or len(games_by_target.get(target, ()))
            < thresholds.min_distinct_games_per_required_target
        )
    )
    low_rows = [
        target
        for target in required
        if counts.get(target, 0) < thresholds.min_rows_per_required_target
        and not optional(target)
    ]
    if low_rows:
        blockers.append(
            "board predictions missing required target row counts: "
            + ", ".join(low_rows)
        )
    distinct_counts = {target: len(games) for target, games in games_by_target.items()}
    low_games = [
        target
        for target in required
        if distinct_counts.get(target, 0) < thresholds.min_distinct_games_per_required_target
        and not optional(target)
    ]
    if low_games:
        blockers.append(
            "board predictions missing required target game coverage: "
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
            "short_coverage_optional_targets": short_optional,
            "has_non_null_clv": any(value is not None for value in clv_values),
            "min_rows_per_required_target": thresholds.min_rows_per_required_target,
            "min_distinct_games_per_required_target": (
                thresholds.min_distinct_games_per_required_target
            ),
        },
        blockers,
    )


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
