"""Research pick-card generation from validated local artifacts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.raw import RawObjectStore

MIN_TRACKING_EDGE = 0.03
MIN_PICK_PROBABILITY = 0.52
DEFAULT_LOOKAHEAD_HOURS = 120
MIN_FALLBACK_LOOKAHEAD_HOURS = 72
MAX_CANDIDATE_GAMES = 16


@dataclass(frozen=True, slots=True)
class PickCardResult:
    payload: dict[str, Any]
    artifact_path: Path | None = None


def build_today_pick_card(
    data_dir: Path,
    *,
    season: int,
    now_utc: datetime | None = None,
    lookahead_hours: int = DEFAULT_LOOKAHEAD_HOURS,
) -> PickCardResult:
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    features, predictions, artifact_dir = _load_latest_pipeline_artifacts(data_dir)
    feature_by_id = {
        str(row["game_id"]): row
        for row in features
        if isinstance(row, dict) and row.get("game_id") is not None
    }
    prediction_by_id = {
        str(row["game_id"]): row
        for row in predictions
        if isinstance(row, dict)
        and row.get("game_id") is not None
        and row.get("target") == "home_win"
    }
    schedule = NflverseSchedules(RawObjectStore(data_dir)).fetch(season)
    candidate_records = _candidate_records(schedule.records, now, lookahead_hours)
    game_rows, tracking_leans, blocked_rows = _evaluate_candidates(
        candidate_records,
        feature_by_id,
        prediction_by_id,
        now,
    )

    effective_lookahead_hours = lookahead_hours
    fallback_applied = False
    if not tracking_leans and lookahead_hours < MIN_FALLBACK_LOOKAHEAD_HOURS:
        fallback_lookahead = MIN_FALLBACK_LOOKAHEAD_HOURS
        fallback_candidates = _candidate_records(schedule.records, now, fallback_lookahead)
        fallback_rows, fallback_leans, fallback_blocked = _evaluate_candidates(
            fallback_candidates,
            feature_by_id,
            prediction_by_id,
            now,
        )
        if fallback_leans:
            candidate_records = fallback_candidates
            game_rows = fallback_rows
            tracking_leans = fallback_leans
            blocked_rows = fallback_blocked
            effective_lookahead_hours = fallback_lookahead
            fallback_applied = True

    tracking_leans.sort(key=lambda row: float(row.get("edge") or 0.0), reverse=True)
    picks = tracking_leans[:10]
    payload = _json_safe(
        {
            "generated_at_utc": now.isoformat(),
            "season": season,
            "lookahead_hours": lookahead_hours,
            "effective_lookahead_hours": effective_lookahead_hours,
            "lookahead_fallback_applied": fallback_applied,
            "staking_policy": "PASS",
            "official_bet_count": 0,
            "official_bets": [],
            "tracking_lean_count": len(tracking_leans),
            "tracking_leans": picks,
            "pick_count": len(picks),
            "picks": picks,
            "blocked_count": len(blocked_rows),
            "games": game_rows,
            "source_artifacts": {
                "pipeline_dir": str(artifact_dir),
                "features": str(artifact_dir / "features.json"),
                "predictions": str(artifact_dir / "predictions.json"),
            },
            "policy_notes": (
                "Research card only. Production staking remains PASS until a separate "
                "operator-approved betting policy is enabled."
            ),
        }
    )
    return PickCardResult(payload=payload)


def _candidate_records(
    records: tuple[NflverseScheduleRecord, ...],
    now: datetime,
    lookahead_hours: int,
) -> list[NflverseScheduleRecord]:
    cutoff = now + timedelta(hours=lookahead_hours)
    candidate_records = [
        record
        for record in records
        if record.game.status is GameStatus.SCHEDULED
        and now <= record.game.scheduled_start_utc <= cutoff
    ]
    if candidate_records:
        return candidate_records[:MAX_CANDIDATE_GAMES]

    return [
        record
        for record in records
        if record.game.status is GameStatus.SCHEDULED and record.game.scheduled_start_utc >= now
    ][:MAX_CANDIDATE_GAMES]


def _evaluate_candidates(
    records: list[NflverseScheduleRecord],
    feature_by_id: dict[str, dict[str, Any]],
    prediction_by_id: dict[str, dict[str, Any]],
    now: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    game_rows: list[dict[str, Any]] = []
    tracking_leans: list[dict[str, Any]] = []
    blocked_rows: list[dict[str, Any]] = []
    for record in records:
        game = record.game
        feature = feature_by_id.get(game.game_id)
        prediction = prediction_by_id.get(game.game_id)
        row = _build_pick_row(record, feature, prediction, now)
        game_rows.append(row)
        if row["decision"] == "LEAN":
            tracking_leans.append(row)
        elif row["decision"] == "DATA_QUALITY_BLOCK":
            blocked_rows.append(row)
    return game_rows, tracking_leans, blocked_rows


def write_today_pick_card(
    data_dir: Path,
    *,
    season: int,
    now_utc: datetime | None = None,
    lookahead_hours: int = DEFAULT_LOOKAHEAD_HOURS,
) -> PickCardResult:
    result = build_today_pick_card(
        data_dir,
        season=season,
        now_utc=now_utc,
        lookahead_hours=lookahead_hours,
    )
    generated = str(result.payload["generated_at_utc"]).replace(":", "").replace("+0000", "Z")
    out_dir = data_dir / "picks" / datetime.now(UTC).date().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / f"today_card_{generated}.json"
    artifact.write_text(json.dumps(result.payload, indent=2, allow_nan=False), encoding="utf-8")
    return PickCardResult(payload=result.payload, artifact_path=artifact)


def _build_pick_row(
    record: NflverseScheduleRecord,
    feature: dict[str, Any] | None,
    prediction: dict[str, Any] | None,
    now: datetime,
) -> dict[str, Any]:
    game = record.game
    base: dict[str, Any] = {
        "game_id": game.game_id,
        "week": game.week,
        "kickoff_utc": game.scheduled_start_utc.isoformat(),
        "away_team_id": game.away_team_id,
        "home_team_id": game.home_team_id,
        "market": "moneyline",
        "generated_at_utc": now.isoformat(),
    }
    if feature is None or prediction is None:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "missing feature or prediction row for game",
        }

    p_home = _as_float(prediction.get("p_calibrated"))
    consensus_home = _as_float(feature.get("consensus_home_ml"))
    consensus_away = _as_float(feature.get("consensus_away_ml"))
    model_quality = str(prediction.get("model_quality") or "")
    if p_home is None or consensus_home is None or consensus_away is None:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "missing calibrated probability or consensus market probability",
            "model_quality": model_quality or None,
        }

    side = "home" if p_home >= 0.5 else "away"
    pick_team = game.home_team_id if side == "home" else game.away_team_id
    p_pick = p_home if side == "home" else 1.0 - p_home
    market_pick = consensus_home if side == "home" else consensus_away
    edge = p_pick - market_pick
    decision = "PASS"
    reason = "edge below tracking threshold or model probability too low"
    if model_quality.endswith("_stub") or model_quality == "":
        decision = "DATA_QUALITY_BLOCK"
        reason = "model quality is not promotable"
    elif edge >= MIN_TRACKING_EDGE and p_pick >= MIN_PICK_PROBABILITY:
        decision = "LEAN"
        reason = "positive model-vs-market edge; staking policy remains PASS"

    return {
        **base,
        "decision": decision,
        "reason": reason,
        "pick_team_id": pick_team,
        "side": side,
        "p_model_pick": round(p_pick, 6),
        "p_model_home": round(p_home, 6),
        "p_market_pick_no_vig": round(market_pick, 6),
        "edge": round(edge, 6),
        "home_moneyline": _json_safe(feature.get("home_moneyline")),
        "away_moneyline": _json_safe(feature.get("away_moneyline")),
        "model_quality": model_quality,
        "model_feature_family": _json_safe(prediction.get("model_feature_family")),
        "model_feature_count": _json_safe(prediction.get("model_feature_count")),
        "clv": _json_safe(prediction.get("clv")),
        "staking_policy": "PASS",
    }


def _load_latest_pipeline_artifacts(
    data_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    pipeline_root = data_dir / "pipeline"
    date_dirs = sorted(path for path in pipeline_root.iterdir() if path.is_dir())
    if not date_dirs:
        raise FileNotFoundError("no pipeline artifact directories found")
    latest = date_dirs[-1]
    features = _load_list_json(latest / "features.json")
    predictions = _load_list_json(latest / "predictions.json")
    return features, predictions, latest


def _load_list_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"artifact must be a JSON list: {path}")
    return [row for row in payload if isinstance(row, dict)]


def _as_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_json_safe(inner) for inner in value]
    if isinstance(value, tuple):
        return [_json_safe(inner) for inner in value]
    return value
