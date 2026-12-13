"""Production 15-cell board. Capture is optional. Decision stays PASS by default."""

import contextlib
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from gbsv_nfl.canonical.clock import parse_utc
from gbsv_nfl.canonical.venues import pregame_roof_value
from gbsv_nfl.dashboard.render import write_cells_csv, write_cells_html
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.domain.models import (
    CanonicalGame,
    GameStatus,
    OddsObservation,
    is_pre_event_available,
)
from gbsv_nfl.evaluation.cells import build_game_cells
from gbsv_nfl.evaluation.coverage_matrix import build_coverage_matrix, matrix_dict
from gbsv_nfl.evaluation.grading import CellGrade, grade_board
from gbsv_nfl.evaluation.policy import MODEL_VERSION
from gbsv_nfl.evaluation.predictions import PredictionCell, build_prediction_cells
from gbsv_nfl.ingestion.odds_snapshot import capture_next_odds_snapshots
from gbsv_nfl.logging_redact import safe_error_text
from gbsv_nfl.models.coefficient_registry import ensure_active_coefficients
from gbsv_nfl.models.stats_ensemble import JOINT_PUBLIC_ID as STATS_MODEL_ID
from gbsv_nfl.models.stats_ensemble import GameRow, attach_market_comparison
from gbsv_nfl.models.stats_ensemble import predict as stats_predict
from gbsv_nfl.models.stats_joint import JointInputs, nflverse_qb_out
from gbsv_nfl.models.stats_joint import _t as stats_joint_team
from gbsv_nfl.pipeline.board_fire import publish_canonical_fire
from gbsv_nfl.pipeline.board_preview import build_game_preview
from gbsv_nfl.pipeline.board_preview_segments import (
    attach_dashboard_preview,
    build_preview_segments,
)
from gbsv_nfl.pipeline.board_sides import publish_projection_sides
from gbsv_nfl.pipeline.board_stale import suppress_stale_edges
from gbsv_nfl.pipeline.feature_health import safe_feature_health
from gbsv_nfl.pipeline.forecast_weather import MAX_LEAD, ForecastPick, load_snapshot, pick_forecast
from gbsv_nfl.pipeline.recent_form import recent_team_form
from gbsv_nfl.pipeline.source_coverage import (
    build_coverage_index,
    completed_stat_rows,
    completed_team_keys,
    game_source_coverage,
    injury_team_coverage,
    publish_prediction_confidence,
    retrieval_provenance,
    source_coverage_summary,
    weather_freshness,
)
from gbsv_nfl.providers.aggregate_cache import aggregate_built_at
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.providers.nflverse_injuries import NflverseInjuries
from gbsv_nfl.providers.nflverse_pbp_efficiency import NflversePbpEfficiency
from gbsv_nfl.providers.nflverse_qb_context import NflverseQbContext
from gbsv_nfl.providers.nflverse_snap_counts import (
    NflverseSnapCounts,
    snap_counts_retrieved_at,
    team_availability,
)
from gbsv_nfl.providers.the_odds_api import TheOddsApi
from gbsv_nfl.release_metadata import load_release_metadata
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.tracking.fire_status import apply_to_preview as apply_fire_status
from gbsv_nfl.tracking.fire_status import board_block as fire_status_block
from gbsv_nfl.tracking.fire_status import default_statuses as default_fire_statuses
from gbsv_nfl.tracking.fire_status import load_statuses as load_fire_statuses

BOARD_OBSERVATION_LOOKBACK_DAYS = 45



def _write_atomic(path: Path, text: str) -> None:
    """Write via a unique temp file in the same directory, then rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def _payload_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _apply_qb_integrity(entry: dict[str, Any]) -> None:
    """Suppress unsupported edges rather than publishing an unavailable QB as a lean."""
    prediction = entry.get("prediction") or {}
    joint = (prediction.get("components") or {}).get("joint") or {}
    if not isinstance(joint, dict):
        return
    blockers = joint.get("qb_blockers") or []
    if not isinstance(blockers, list):
        blockers = []
    week = (entry.get("game") or {}).get("week")
    source_week = joint.get("qb_source_week")
    status = (
        "BLOCKED"
        if blockers
        else "FUTURE_STARTER_NOT_CONFIRMED"
        if isinstance(source_week, int) and isinstance(week, int) and week > source_week
        else "STARTER_NOT_EXTERNALLY_CONFIRMED"
    )
    resolution = joint.get("qb_resolution_method")
    resolution = resolution if isinstance(resolution, dict) else {}
    discarded = joint.get("qb_sources_discarded")
    discarded = [row for row in discarded if isinstance(row, dict)] if isinstance(
        discarded, list
    ) else []
    prediction["qb_integrity"] = {
        "status": status,
        "reasons": blockers,
        "resolution_method": resolution,
        "sources_discarded": discarded,
    }
    preview = entry.get("preview") or {}
    preview["qb_integrity_status"] = status
    preview["qb_resolution_method"] = resolution
    preview["qb_sources_discarded"] = discarded
    if not blockers:
        return
    preview["qb_integrity_reasons"] = blockers
    rows = [preview, *((preview.get("segments") or {}).values())]
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in list(row):
            if (
                key.endswith("_edge_prob")
                or key.endswith("_edge_pts")
                or key.endswith("_fire_rating")
                or key.endswith("_best_edge_side")
                or key in {"best_edge_side", "best_edge_prob", "fire_rating", "edge_vs_fair"}
            ):
                row[key] = None
        row["edge_status"] = "QB_DATA_QUALITY_BLOCK"
        row["qb_integrity_status"] = "BLOCKED"
        row["qb_integrity_reasons"] = blockers
    for cell in entry.get("cells") or []:
        if not isinstance(cell, dict):
            continue
        cell["edge"] = None
        cell["expected_value"] = None
        warnings = cell.get("warnings")
        if isinstance(warnings, list) and "QB_DATA_QUALITY_BLOCK" not in warnings:
            warnings.append("QB_DATA_QUALITY_BLOCK")


def _apply_weather_integrity(
    entry: dict[str, Any], roof: str | None, now_utc: datetime
) -> None:
    """Keep projected scores, but hide ungrounded research edges without weather.

    An outdoor game inside the seven-day forecast horizon requires non-null
    temperature and wind from a named source. Never substitute zero wind or
    benign temperature and present the resulting discrepancy as a signal.
    """
    prediction = entry.get("prediction")
    if not isinstance(prediction, dict):
        return
    weather = prediction.get("weather_input") or {}
    game = entry.get("game") or {}
    kickoff_raw = game.get("kickoff_utc")
    try:
        kickoff = parse_utc(str(kickoff_raw))
    except (ValueError, TypeError):
        kickoff = None
    in_window = (
        kickoff is not None and now_utc < kickoff <= now_utc + MAX_LEAD
    )
    reasons: list[str] = []
    if (roof or "").strip().lower() in {"dome", "closed"}:
        status, reasons = "NOT_APPLICABLE_INDOOR", []
    elif not in_window:
        status, reasons = "OUTSIDE_FORECAST_WINDOW", []
    elif (
        isinstance(weather, dict)
        and weather.get("source")
        and all(
            isinstance(weather.get(field), (int, float))
            and not isinstance(weather.get(field), bool)
            and math.isfinite(float(weather[field]))
            for field in ("temp", "wind")
        )
    ):
        status, reasons = "AVAILABLE", []
    else:
        status = "BLOCKED"
        reasons = ["WEATHER_DATA_QUALITY_BLOCK: outdoor kickoff weather unavailable or incomplete"]
    prediction["weather_integrity"] = {"status": status, "reasons": reasons}
    if status in {"NOT_APPLICABLE_INDOOR", "OUTSIDE_FORECAST_WINDOW"}:
        freshness = prediction.get("weather_freshness")
        if isinstance(freshness, dict):
            freshness["status"] = status
    preview = entry.get("preview")
    if not isinstance(preview, dict):
        return
    preview["weather_integrity_status"] = status
    if status != "BLOCKED":
        return
    preview["weather_integrity_reasons"] = reasons
    rows = [preview, *((preview.get("segments") or {}).values())]
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in list(row):
            if (
                key.endswith("_edge_prob")
                or key.endswith("_edge_pts")
                or key.endswith("_fire_rating")
                or key.endswith("_best_edge_side")
                or key in {"best_edge_side", "best_edge_prob", "fire_rating", "edge_vs_fair"}
            ):
                row[key] = None
        if row.get("qb_integrity_status") != "BLOCKED":
            row["edge_status"] = "WEATHER_DATA_QUALITY_BLOCK"
        row["weather_integrity_status"] = status
        row["weather_integrity_reasons"] = reasons
    for cell in entry.get("cells") or []:
        if not isinstance(cell, dict):
            continue
        cell["edge"] = None
        cell["expected_value"] = None
        warnings = cell.get("warnings")
        if isinstance(warnings, list) and "WEATHER_DATA_QUALITY_BLOCK" not in warnings:
            warnings.append("WEATHER_DATA_QUALITY_BLOCK")


def _injury_report_week(
    records: Iterable[NflverseScheduleRecord],
    targets: Iterable[GameRow],
    season: int,
    now: datetime,
) -> int:
    """Identify this week's report by kickoff chronology, not the next future game.

    A Sunday-evening or Monday refresh can have no remaining games this week.
    The first *future* game is then next week, but the current injury report
    still belongs to the week whose games have already kicked off.
    """
    started = [
        rec.game.week
        for rec in records
        if rec.game.season == season
        and isinstance(rec.game.week, int)
        and rec.game.scheduled_start_utc <= now
    ]
    if started:
        return max(started)
    return min((t.week for t in targets if t.season == season), default=0)


def _select_games(
    records: tuple[NflverseScheduleRecord, ...],
    now: datetime,
) -> tuple[NflverseScheduleRecord, ...]:
    upcoming = tuple(
        record
        for record in records
        if record.game.status is GameStatus.SCHEDULED and record.game.scheduled_start_utc >= now
    )
    return upcoming[:32]


_EASTERN = ZoneInfo("America/New_York")

_KEEP_TIMESTAMPS_PER_KEY = 2


def _board_observations(
    stream: Iterable[OddsObservation],
    kickoffs: dict[str, datetime],
    now: datetime,
) -> tuple[OddsObservation, ...]:
    """Reduce a quote stream to what the board reads, without materializing it.

    Board cells, sharp/square analysis and display all take the latest
    pre-event-available quote per (game, book, segment, market, side); the
    coverage matrix only needs >=2 distinct timestamps per book/cell. Keeping
    every row at the two latest available timestamps per key is therefore
    output-equivalent while bounding memory (hourly polling yields ~340k rows
    for the upcoming slate, which OOMs the 2 GB Flex worker).
    """
    kept: dict[tuple[str, str, Any, Any, str], dict[datetime, list[OddsObservation]]] = {}
    for obs in stream:
        kickoff = kickoffs.get(obs.game_id)
        if kickoff is None or not is_pre_event_available(obs, as_of_utc=now, kickoff_utc=kickoff):
            continue
        key = (obs.game_id, obs.bookmaker, obs.segment, obs.market, obs.side)
        by_ts = kept.setdefault(key, {})
        ts = obs.provider_timestamp_utc
        if ts in by_ts:
            by_ts[ts].append(obs)
            continue
        if len(by_ts) < _KEEP_TIMESTAMPS_PER_KEY:
            by_ts[ts] = [obs]
            continue
        oldest = min(by_ts)
        if ts > oldest:
            del by_ts[oldest]
            by_ts[ts] = [obs]
    rows = [obs for by_ts in kept.values() for group in by_ts.values() for obs in group]
    # Preserve the store's (date, observation_id) order: downstream max() keeps
    # the first of equal-timestamp quotes, so order decides provenance ties.
    rows.sort(key=lambda o: (o.provider_timestamp_utc.date().isoformat(), o.observation_id))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class BoardRunResult:
    run_id: str
    model_version: str
    season: int
    game_count: int
    cell_count: int
    quoted_cell_games: int
    full_15_union_count: int
    full_15_book_game_count: int
    capture: dict[str, Any] | None
    output_dir: str
    board_sha256: str


def run_prediction_board(
    settings: Settings,
    season: int,
    *,
    capture_limit: int = 0,
    now_utc: datetime | None = None,
    unlock_staking: bool = False,
) -> BoardRunResult:
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    # Active coefficient set (registry, TTL cached) or the in-code baseline; never raises.
    coefficients = ensure_active_coefficients().as_payload()
    # Evidence-driven fire status per segment x market (models/health/fire_status.json);
    # FIRE_RESEARCH everywhere when no health report exists. Never changes staking.
    fire_statuses = _load_fire_statuses()
    raw_store = RawObjectStore(settings.gbsv_nfl_data_dir)
    observation_store = create_observation_store(
        settings.gbsv_nfl_data_dir, settings=settings, read_only=capture_limit <= 0
    )
    schedule = NflverseSchedules(raw_store).fetch(season)
    capture: dict[str, Any] | None = None
    if (
        capture_limit > 0
        and settings.the_odds_api_key
        and settings.the_odds_api_key.get_secret_value()
    ):
        adapter = TheOddsApi(settings.the_odds_api_key.get_secret_value(), raw_store)
        try:
            result = capture_next_odds_snapshots(
                adapter,
                schedule.records,
                observation_store,
                region=settings.the_odds_api_regions,
                max_events=capture_limit,
                now_utc=now,
            )
            capture = result.as_dict()
        except ValueError as error:
            capture = {
                "skipped": True,
                "reason": safe_error_text(error),
                "requested_event_limit": capture_limit,
                "captured_event_count": 0,
                "game_ids": [],
            }

    # Memory bound: the full store is >500k rows (multi-season history); the
    # board only needs recent quotes for upcoming games.
    # The window alone is not enough (live polling puts ~570k rows in 45 days),
    # so also filter to the board's games in SQL before JSON parsing.
    selected = _select_games(schedule.records, now)
    observations = _board_observations(
        observation_store.iter_between_utc(
            now - timedelta(days=BOARD_OBSERVATION_LOOKBACK_DAYS),
            now,
            game_ids=[record.game.game_id for record in selected],
            latest_timestamps_per_key=_KEEP_TIMESTAMPS_PER_KEY,
        ),
        {record.game.game_id: record.game.scheduled_start_utc for record in selected},
        now,
    )
    stats_predictions = _stats_ensemble_predictions(
        raw_store,
        schedule.records,
        selected,
        season,
        now,
        forecasts=_forecast_picks(settings.gbsv_nfl_data_dir, selected, now),
    )
    segment_scores = _segment_stats_scores(raw_store, selected, season)
    games: list[CanonicalGame] = []
    prediction_rows: list[tuple[CanonicalGame, tuple[PredictionCell, ...]]] = []
    state_rows = []
    for record in selected:
        cells = build_prediction_cells(record.game, observations, as_of_utc=now)
        if len(cells) != EXPECTED_CELLS_PER_GAME:
            raise RuntimeError("board lost the 15-cell invariant")
        prediction_rows.append((record.game, cells))
        state_rows.append((record.game, build_game_cells(record.game, observations, as_of_utc=now)))
        games.append(record.game)

    matrix = build_coverage_matrix(observations, games)
    out_dir = (
        settings.gbsv_nfl_data_dir / "predictions" / f"model={MODEL_VERSION}" / f"run={run_id}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    games_payload = []
    obs_by_game: dict[str, list[Any]] = {}
    roof_by_game = {record.game.game_id: _roof(record) for record in selected}
    for obs in observations:
        obs_by_game.setdefault(obs.game_id, []).append(obs)
    for game, cells in prediction_rows:
        entry: dict[str, Any] = {
            "game": {
                "game_id": game.game_id,
                "season": game.season,
                "week": game.week,
                "kickoff_utc": game.scheduled_start_utc.isoformat(),
                "home_team_id": game.home_team_id,
                "away_team_id": game.away_team_id,
                "status": game.status.value,
            },
            "cells": [cell.model_dump(mode="json") for cell in cells],
            "quoted_cell_count": sum(cell.availability.value == "AVAILABLE" for cell in cells),
            # Primary output: stats-only ensemble. Market cells above are comparison only.
            "prediction": stats_predictions.get(game.game_id),
        }
        # Flat preview row: always present, even when staking is gated.
        _align_market_comparison(entry["prediction"], entry["cells"])
        entry["preview"] = build_game_preview(entry["game"], entry["cells"], entry["prediction"])
        try:  # additive 1H/1Q/FG-extra blocks; must never break the board
            segments = build_preview_segments(
                entry["game"],
                entry["cells"],
                entry["prediction"],
                obs_by_game.get(game.game_id, []),
                now,
                game.scheduled_start_utc,
                segment_scores.get(game.game_id),
            )
            attach_dashboard_preview(entry["preview"], segments)
        except Exception as error:
            entry["preview"]["segments_error"] = type(error).__name__
        suppress_stale_edges(entry["preview"], entry["cells"], now)
        publish_projection_sides(entry["preview"])
        _apply_qb_integrity(entry)
        _apply_weather_integrity(entry, roof_by_game.get(game.game_id), now)
        publish_canonical_fire(entry["preview"])
        apply_fire_status(entry["preview"], fire_statuses)
        publish_prediction_confidence(entry["preview"], entry["prediction"])
        games_payload.append(entry)
    payload = {
        "release": load_release_metadata(),
        "primary_output": STATS_MODEL_ID,
        "market_role": "COMPARISON_ONLY",
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "season": season,
        "generated_at_utc": now.isoformat(),
        "staking_policy": "PASS",
        "coefficient_version": coefficients["coefficient_version"],
        "coefficient_source": coefficients["coefficient_source"],
        "coefficients": coefficients,
        "fire_status": fire_status_block(fire_statuses),
        "staking_override_requested": unlock_staking,
        "staking_override_status": (
            "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE" if unlock_staking else "NOT_REQUESTED"
        ),
        "game_count": len(prediction_rows),
        "games": games_payload,
        "capture": capture,
        "coverage_matrix": matrix_dict(matrix),
    }
    # Production guard: live stats-model feature coverage. Diagnostic only; never blocks.
    payload["feature_health"] = safe_feature_health(
        games_payload,
        roof_by_game,
        board_family=STATS_MODEL_ID,
        run_id=run_id,
        generated_at_utc=now,
    )
    source_summary = source_coverage_summary(games_payload)
    payload["feature_health"]["source_coverage"] = source_summary
    logging.getLogger(__name__).info(
        "SOURCE_COVERAGE: run_id=%s summary=%s", run_id, source_summary
    )
    digest = _payload_hash(payload)
    payload["board_sha256"] = digest
    _write_atomic(out_dir / "board.json", json.dumps(payload, indent=2))
    write_cells_csv(out_dir / "live_cells.csv", state_rows)
    write_cells_html(
        out_dir / "dashboard.html",
        state_rows,
        title=f"GBSV NFL prediction board {season} {MODEL_VERSION}",
        generated_at_utc=now.isoformat(),
    )
    latest = settings.gbsv_nfl_data_dir / "predictions" / "latest.json"
    # Readers (pick card, readiness) load this file directly: publish it atomically so a
    # concurrent read never sees a truncated board.
    _write_atomic(latest, json.dumps(payload, indent=2))

    from gbsv_nfl.tracking.publisher import publish_board_to_ledger

    try:
        inserted, duplicate = publish_board_to_ledger(
            payload, settings.gbsv_nfl_data_dir, now_utc=now
        )
        logging.getLogger(__name__).info(
            "Published board to ledger: inserted=%d, duplicate=%d", inserted, duplicate
        )
    except Exception as error:
        logging.getLogger(__name__).warning("Failed to publish board to ledger: %s", error)

    full_15_union = sum(
        sum(cell.availability.value == "AVAILABLE" for cell in cells) == 15
        for _, cells in prediction_rows
    )
    quoted_games = sum(
        any(cell.availability.value == "AVAILABLE" for cell in cells)
        for _, cells in prediction_rows
    )
    return BoardRunResult(
        run_id=run_id,
        model_version=MODEL_VERSION,
        season=season,
        game_count=len(prediction_rows),
        cell_count=len(prediction_rows) * EXPECTED_CELLS_PER_GAME,
        quoted_cell_games=quoted_games,
        full_15_union_count=full_15_union,
        full_15_book_game_count=matrix.full_15_book_game_count,
        capture=capture,
        output_dir=str(out_dir),
        board_sha256=digest,
    )


def _load_fire_statuses() -> dict[str, Any]:
    from gbsv_nfl.storage.blob_sync import open_container

    try:
        store = open_container()
    except Exception as error:  # the board must never fail on the health report
        return default_fire_statuses(f"blob unavailable: {type(error).__name__}")
    return load_fire_statuses(store)


def _forecast_picks(data_dir: Path, selected: Any, now: datetime) -> dict[str, ForecastPick]:
    """Forecast weather per upcoming game, as of ``now``. Never raises."""
    try:
        from gbsv_nfl.storage.blob_sync import open_container

        try:
            container = open_container()
        except Exception:  # blob is optional; local snapshot may still exist
            container = None
        snapshot = load_snapshot(data_dir, now, container)
        picks: dict[str, ForecastPick] = {}
        for rec in selected:
            venue = getattr(rec.venue_observation, "venue_id", None)
            pick = pick_forecast(snapshot, venue, rec.game.scheduled_start_utc, now)
            if pick is not None:
                picks[rec.game.game_id] = pick
        return picks
    except Exception as error:
        logging.getLogger(__name__).warning("forecast weather unavailable: %s", error)
        return {}


def _roof(record: Any) -> str | None:
    """Live roof (blank retractable roof -> ``closed``; see ``pregame_roof_value``)."""
    venue = record.venue_observation
    return pregame_roof_value(
        getattr(venue, "roof", None), getattr(venue, "source_venue_id", None)
    )


def _to_rows(records: Any, forecasts: dict[str, ForecastPick] | None = None) -> list[GameRow]:
    """Schedule rows; upcoming games take forecast temp/wind when nflverse has none."""
    rows = []
    for r in records:
        g = r.game
        pick = (forecasts or {}).get(g.game_id)
        weather = _weather_input(r, pick)
        temp, wind = weather["temp"], weather["wind"]
        rows.append(
            GameRow(
                game_id=g.game_id,
                season=g.season,
                week=g.week or 0,
                home=g.home_team_id,
                away=g.away_team_id,
                home_score=r.home_score,
                away_score=r.away_score,
                home_rest=r.home_rest,
                away_rest=r.away_rest,
                neutral=r.is_neutral_site,
                roof=_roof(r),
                temp=temp,
                wind=wind,
                home_qb=getattr(r, "home_qb_name", None),
                away_qb=getattr(r, "away_qb_name", None),
                home_qb_id=getattr(r, "home_qb_id", None),
                away_qb_id=getattr(r, "away_qb_id", None),
                div_game=bool(getattr(r, "div_game", False)),
                gameday=g.scheduled_start_utc.astimezone(_EASTERN).date().isoformat(),
                venue=getattr(r.venue_observation, "source_venue_id", None) or None,
            )
        )
    return rows


def _weather_input(rec: Any, pick: ForecastPick | None) -> dict[str, Any]:
    # Upcoming games use a complete kickoff forecast instead of schedule placeholders.
    if pick is not None and pick.temp is not None and pick.wind is not None:
        return pick.as_dict()
    if rec.temp is not None or rec.wind is not None:
        return {"source": "nflverse_schedule", "temp": rec.temp, "wind": rec.wind}
    if pick is not None:
        return pick.as_dict()
    return {"source": None, "temp": None, "wind": None}


def _espn_injury_fallback(
    ctx: NflverseQbContext,
    injuries: list[Any],
    targets: list[GameRow],
    season: int,
    *,
    current_week: int,
) -> tuple[Any, ...]:
    """Supplement missing current-week teams, never relabel reports as future weeks."""
    target_teams = {
        stats_joint_team(team)
        for t in targets
        if t.season == season and t.week == current_week
        for team in (t.home, t.away)
    }
    published = {
        stats_joint_team(str(getattr(r, "team_id", None) or getattr(r, "team", "")))
        for r in injuries
        if r.season == season and r.week == current_week
    }
    missing_teams = target_teams - published
    if not missing_teams:
        return ()
    try:
        return tuple(
            row
            for row in ctx.espn_injury_report(season=season, week=current_week)
            if stats_joint_team(row.team) in missing_teams
        )
    except Exception as error:
        logging.getLogger(__name__).warning("espn injury fallback failed: %s", error)
        return ()


def _load_availability_snaps(
    raw_store: RawObjectStore, season: int, missing: list[str]
) -> list[Any]:
    """Keep each successful season of snap data even if the other download fails."""
    snaps: list[Any] = []
    for year in (season - 1, season):
        try:
            snaps.extend(NflverseSnapCounts(raw_store).fetch(year))
        except Exception:
            missing.append(f"snap_counts_{year}")
    return snaps


def _segment_stats_scores(
    raw_store: RawObjectStore, selected: Any, season: int
) -> dict[str, dict[str, Any]]:
    """Direct stats-only 1H/1Q scores keyed by game_id (display-only). Never raises."""
    try:
        from zoneinfo import ZoneInfo

        from gbsv_nfl.models.segment_scores import predict_segment_scores

        pbp = NflversePbpEfficiency(raw_store)
        rows: list[Any] = []
        for yr in (season - 2, season - 1, season):
            rows.extend(pbp.segment_rows(yr))
        eastern = ZoneInfo("America/New_York")
        out: dict[str, dict[str, Any]] = {}
        for record in selected:
            g = record.game
            day = g.scheduled_start_utc.astimezone(eastern).date().isoformat()
            scores = predict_segment_scores(rows, g.home_team_id, g.away_team_id, day)
            if scores:
                out[g.game_id] = scores
        return out
    except Exception as error:  # display-only; the FG-share fallback remains
        logging.getLogger(__name__).warning(
            "segment stats scores unavailable: %s", type(error).__name__
        )
        return {}


def _stats_ensemble_predictions(
    raw_store: RawObjectStore,
    records: Any,
    selected: Any,
    season: int,
    now: datetime,
    forecasts: dict[str, ForecastPick] | None = None,
) -> dict[str, dict[str, Any]]:
    """Stats-only predictions keyed by game_id. Never raises; market lines are not inputs."""
    try:
        current = _to_rows(records)
        prior: list[GameRow] = []
        for yr in (season - 2, season - 1):
            with contextlib.suppress(Exception):  # prior seasons are priors, not required
                prior.extend(_to_rows(NflverseSchedules(raw_store).fetch(yr).records))
        played = [
            row
            for row, rec in zip(current, records, strict=True)
            if row.completed and rec.game.scheduled_start_utc < now
        ]
        forecasts = forecasts or {}
        targets = _to_rows(selected, forecasts)
        team_eff: list[Any] = []
        qb_eff: list[Any] = []
        units: list[Any] = []
        missing: list[str] = []
        timings: dict[str, float] = {}
        t0 = time.monotonic()
        for yr in (season - 2, season - 1, season):
            try:
                t_rows, q_rows, u_rows = NflversePbpEfficiency(raw_store).fetch_all(yr)
                team_eff.extend(t_rows)
                qb_eff.extend(q_rows)
                units.extend(u_rows)
            except Exception:  # pbp is optional; ensemble falls back to v2 stack
                missing.append(f"pbp_{yr}")
        # Future-week projections must not include PBP from games still in progress.
        completed = completed_team_keys(played, season)
        team_eff = completed_stat_rows(
            team_eff, season, completed, team_field="offense", opponent_field="defense"
        )
        units = completed_stat_rows(
            units, season, completed, team_field="offense", opponent_field="defense"
        )
        qb_eff = completed_stat_rows(qb_eff, season, completed)
        timings["pbp"] = time.monotonic() - t0
        ctx = NflverseQbContext(raw_store)
        qbr: tuple[Any, ...] = ()
        ngs: tuple[Any, ...] = ()
        depth: tuple[Any, ...] = ()
        t0 = time.monotonic()
        try:
            qbr = tuple(completed_stat_rows(ctx.qbr(season - 2), season, completed))
        except Exception:
            missing.append("qbr")
        try:
            ngs = ctx.ngs(season - 2)
        except Exception:
            missing.append("ngs")
        try:
            depth = ctx.depth(season)
        except Exception:
            missing.append("depth_charts")
        timings["qb_context"] = time.monotonic() - t0
        depth_qbs: dict[str, tuple[str, ...]] = {}
        try:
            depth_qbs = ctx.depth_qbs(season)
        except Exception:
            missing.append("depth_qbs")
        game_weeks = sorted({t.week for t in targets if t.season == season})
        current_week = _injury_report_week(records, targets, season, now)
        current_out: dict[str, set[str]] = {}
        # Team -> QB name key -> unavailability evidence ("source:status"), for audit.
        qb_status_sources: dict[str, dict[str, list[str]]] = {}

        def _note(team: str, key: str, label: str) -> None:
            labels = qb_status_sources.setdefault(team, {}).setdefault(key, [])
            if label not in labels:
                labels.append(label)

        espn_available = False
        try:
            for team, names in ctx.espn_qb_out().items():
                current_out.setdefault(team, set()).update(names)
                for key in names:
                    _note(team, key, "espn_injuries:out/doubtful/ir")
            espn_available = True
        except Exception:
            missing.append("espn_injuries")
        reserve: dict[str, set[str]] = {}
        try:
            for team, names in ctx.espn_qb_ir().items():
                reserve.setdefault(team, set()).update(names)
                for key in names:
                    _note(team, key, "espn_injuries:injured reserve")
        except Exception:
            missing.append("espn_qb_ir")
        # Team rosters list long-term designations (IR, PUP, suspended) that the league
        # injury report can omit (2026-11-15: BAL Tyler Huntley on IR, absent from it).
        board_teams = {team for t in targets for team in (t.home, t.away)}
        try:
            for board_team, statuses in ctx.espn_roster_qb_status(board_teams).items():
                team = stats_joint_team(board_team)
                for key, info in statuses.items():
                    bucket = reserve if info.get("scope") == "long" else current_out
                    bucket.setdefault(team, set()).add(key)
                    _note(team, key, f"espn_roster:{str(info.get('status', '')).lower()}")
        except Exception:
            missing.append("espn_roster")
        weekly_available = False
        injury_retrieved: datetime | None = None
        injuries: list[Any] = []
        try:
            nfl_inj = NflverseInjuries(raw_store).fetch(season)
            injury_retrieved = datetime.now(UTC)
            injuries.extend(nfl_inj)
            weekly_available = any(
                r.season == season and r.week == current_week for r in nfl_inj
            )
            for team, names in nflverse_qb_out(
                nfl_inj, season=season, week=current_week, require_exact_week=True
            ).items():
                current_out.setdefault(team, set()).update(names)
                for key in names:
                    _note(team, key, "nflverse_injuries:out/doubtful/ir")
        except Exception:
            missing.append("nflverse_injuries")
        # Current-week Out/Doubtful must not be carried into future weeks.
        # Explicit IR can persist; future weekly starters remain unconfirmed.
        by_week: dict[int, dict[str, frozenset[str]]] = {}
        for week in game_weeks:
            combined = {t: set(names) for t, names in reserve.items()}
            if week == current_week:
                for team, out_names in current_out.items():
                    combined.setdefault(team, set()).update(out_names)
            by_week[week] = {t: frozenset(names) for t, names in combined.items()}
        joint = JointInputs(
            units=units,
            qbr=qbr,
            ngs=ngs,
            depth=depth,
            missing=tuple(missing),
            qb_out=by_week.get(current_week, {}),
            qb_out_by_week=by_week,
            qb_source_week=current_week or None,
            qb_status_available=espn_available or weekly_available,
            depth_qbs=depth_qbs,
            qb_status_sources={
                team: {key: tuple(labels) for key, labels in keys.items()}
                for team, keys in qb_status_sources.items()
            },
        )
        availability: dict[tuple[str, str], tuple[float, float]] = {}
        t0 = time.monotonic()
        # (season, week) pairs with an injury report loaded (nflverse or ESPN fallback);
        # None when the feed failed. Lets feature_health ignore weeks with no report yet.
        snaps = completed_stat_rows(
            _load_availability_snaps(raw_store, season, missing), season, completed
        )
        # Reuse the same injury snapshot as the QB resolver. An nflverse failure must
        # not prevent the independent ESPN current-week fallback or snap continuity.
        fallback = _espn_injury_fallback(
            ctx, injuries, targets, season, current_week=current_week
        )
        espn_report_used = bool(fallback)
        injuries.extend(fallback)
        report_weeks: set[tuple[int, int]] | None = (
            {(int(r.season), int(r.week)) for r in injuries}
            if injury_retrieved is not None or espn_report_used
            else None
        )
        try:
            if snaps:
                for tgt in targets:
                    for team in (tgt.home, tgt.away):
                        availability[(tgt.game_id, team)] = team_availability(
                            snaps, injuries, team=team, season=tgt.season, week=tgt.week
                        )
        except Exception:
            availability = {}
            missing.append("team_availability")
        joint = replace(joint, missing=tuple(missing))
        timings["availability"] = time.monotonic() - t0
        rosters = _espn_roster_status(ctx, targets)
        coverage_index = build_coverage_index(played, team_eff, snaps, season)
        recent_form = recent_team_form(targets, played, team_eff)
        target_by_id = {target.game_id: target for target in targets}
        record_by_id = {record.game.game_id: record for record in selected}
        # Capture actual cache timestamps, not the board timestamp. Failed feeds are unknown.
        source_stamps = {
            "pbp": aggregate_built_at("pbp_units_v4_rzdrives", season)
            if f"pbp_{season}" not in missing else None,
            "snap_counts": (
                snap_counts_retrieved_at(season) if f"snap_counts_{season}" not in missing else None
            ),
            "qbr": aggregate_built_at("qbr_week_v2_full_names", season - 2)
            if "qbr" not in missing else None,
            "ngs": aggregate_built_at("ngs_passing_v1", season - 2)
            if "ngs" not in missing else None,
            "depth_charts": aggregate_built_at("depth_v2", season)
            if "depth_charts" not in missing else None,
            "nflverse_injuries": injury_retrieved,
            "espn_injury_fallback": aggregate_built_at("espn_injury_report_v1", None)
            if espn_report_used else None,
            "espn_qb_injuries": aggregate_built_at("espn_qb_injuries_v1", None)
            if espn_available else None,
        }
        # Retrieval may finish after the board's as-of timestamp; use actual observation time.
        observed_at = datetime.now(UTC)
        provenance = {
            name: retrieval_provenance(stamp, observed_at)
            for name, stamp in source_stamps.items()
        }
        t0 = time.monotonic()
        out: dict[str, dict[str, Any]] = {}
        for pred in stats_predict(
                targets,
                prior + played,
                team_eff=team_eff,
                qb_eff=qb_eff,
                availability=availability,
                joint=joint,
        ):
            rec = record_by_id.get(pred["game_id"])
            if rec is None:
                continue
            _apply_qb_injury_residual(pred, targets, qb_eff, snaps, injuries, rosters)
            _apply_rz_total_residual(pred, targets, units)
            from gbsv_nfl.pipeline.board_projection import publish_public_projection

            publish_public_projection(pred)
            home_spread = -rec.spread_line if rec.spread_line is not None else None
            pred = attach_market_comparison(pred, home_spread, rec.total_line)
            pred["weather_input"] = _weather_input(rec, forecasts.get(pred["game_id"]))
            pred["weather_freshness"] = weather_freshness(pred["weather_input"], now)
            pred["source_retrieval"] = provenance
            g = rec.game
            pred["availability_input"] = {
                "injury_report": (
                    None if report_weeks is None else (g.season, g.week or 0) in report_weeks
                )
            }
            target = target_by_id[pred["game_id"]]
            pred["availability_input"]["team_reports"] = injury_team_coverage(target, injuries)
            pred["recent_form"] = recent_form[target.game_id]
            pred["source_coverage"] = game_source_coverage(target, coverage_index)
            pred["source_coverage"]["rest_days"] = {
                "home": target.home_rest,
                "away": target.away_rest,
            }
            out[pred["game_id"]] = pred
        timings["predict"] = time.monotonic() - t0
        logging.getLogger(__name__).info(
            "stats ensemble timings_s=%s missing=%s",
            {k: round(v, 2) for k, v in timings.items()},
            missing,
        )
        return out
    except Exception as error:  # board must still render market comparison
        logging.getLogger(__name__).warning("stats ensemble failed: %s", error)
        return {}


def _espn_roster_status(ctx: Any, targets: list[GameRow]) -> dict[str, dict[str, str]] | None:
    """Team -> ESPN roster status for roster strength (None when the flag is off)."""
    from gbsv_nfl.models import roster_strength
    from gbsv_nfl.providers.nflverse_snap_counts import _team

    if not roster_strength.enabled():
        return None
    out: dict[str, dict[str, str]] = {}
    for team in sorted({_team(t) for tgt in targets for t in (tgt.home, tgt.away)}):
        try:
            out[team] = roster_strength.roster_status(ctx.espn_team_roster(team))
        except Exception as error:  # that team counts injury-report absences only
            logging.getLogger(__name__).warning("espn roster %s unavailable: %s", team, error)
    return out


def _apply_qb_injury_residual(
    pred: dict[str, Any],
    targets: list[GameRow],
    qb_eff: list[Any],
    snaps: Any,
    injuries: Any,
    rosters: dict[str, dict[str, str]] | None = None,
) -> None:
    """QB CPOE/EPA + snap-weighted absence margin residual (joint path only). Never raises."""
    from gbsv_nfl.models import stats_residual
    from gbsv_nfl.models.stats_ensemble import calibrated_home_win_prob

    try:
        joint = (pred.get("components") or {}).get("joint")
        tgt = next((t for t in targets if t.game_id == pred.get("game_id")), None)
        if not joint or tgt is None or stats_residual.COEFS is None:
            return
        names = list(joint.get("qb_names") or [tgt.home_qb, tgt.away_qb])
        keys = sorted({(q.season, q.week) for q in qb_eff} | {(tgt.season, tgt.week or 0)})
        wi = {k: i for i, k in enumerate(keys)}
        now = wi[(tgt.season, tgt.week or 0)]
        form = stats_residual.qb_form(qb_eff, wi, now)
        tcp = stats_residual.team_cpoe(qb_eff, wi, now)
        ids = (
            tgt.home_qb_id if names[0] == tgt.home_qb else None,
            tgt.away_qb_id if names[1] == tgt.away_qb else None,
        )
        wk = tgt.week or 0
        feats = stats_residual.features(
            form(names[0], ids[0]),
            form(names[1], ids[1]),
            tcp(tgt.home),
            tcp(tgt.away),
            stats_residual.group_absences(
                snaps, injuries, team=tgt.home, season=tgt.season, week=wk
            ),
            stats_residual.group_absences(
                snaps, injuries, team=tgt.away, season=tgt.season, week=wk
            ),
            stats_residual.COEFS["fill"],
        )
        adj = stats_residual.margin_adjustment(feats)
        # Net absence effect: the residual's groups correct the base inj_d penalty, so the
        # residual piece alone is not the effect of a team's missing players.
        extra: dict[str, Any] = {
            "absence_terms": stats_residual.absence_terms(
                feats, (joint.get("features") or {}).get("inj_d")
            )
        }
        if rosters is not None:
            from gbsv_nfl.models import roster_strength
            from gbsv_nfl.providers.nflverse_snap_counts import _team

            sides = {
                side: roster_strength.unavailable_value(
                    snaps,
                    injuries,
                    rosters.get(_team(team)),
                    team=team,
                    season=tgt.season,
                    week=wk,
                )
                for side, team in (("home", tgt.home), ("away", tgt.away))
            }
            rs_adj = roster_strength.margin_adjustment(sides["home"], sides["away"])
            adj += rs_adj
            extra["roster_strength"] = {
                "enabled": True,
                "model_id": roster_strength.MODEL_ID,
                "acceptance": roster_strength.ACCEPTANCE,
                "audit": "docs/audits/ROSTER_STRENGTH_2026-11-19.md",
                "coef_per_unit": roster_strength.COEF,
                "home_margin_adjustment": round(rs_adj, 3),
                "home": sides["home"],
                "away": sides["away"],
                "espn_roster": {
                    "home": _team(tgt.home) in rosters,
                    "away": _team(tgt.away) in rosters,
                },
            }
        stats_residual.apply_to_prediction(pred, adj, feats, calibrated_home_win_prob, extra)
    except Exception as error:  # residual is optional; the frozen joint margin stands
        logging.getLogger(__name__).warning("qb/injury residual skipped: %s", error)


def _apply_rz_total_residual(
    pred: dict[str, Any], targets: list[GameRow], units: list[Any]
) -> None:
    """Red-zone TD-rate FG total residual (joint path only). Never raises."""
    from gbsv_nfl.models import stats_rz_total as rz

    try:
        tgt = next((t for t in targets if t.game_id == pred.get("game_id")), None)
        c = rz.COEFS
        if not (pred.get("components") or {}).get("joint") or tgt is None or c is None:
            return
        if not rz.has_drive_counts(units):
            return  # pre-v4 aggregate cache: no drive counts, feature would be biased
        off, dfn = rz.team_rates(units, tgt.season, tgt.week or 0)
        rz_s = rz.feature(off, dfn, tgt.home, tgt.away, float(c["league"]))
        rz.apply_to_prediction(pred, rz.total_adjustment(rz_s), rz_s)
    except Exception as error:  # optional; the joint total stands
        logging.getLogger(__name__).warning("rz total residual skipped: %s", error)


def _align_market_comparison(pred: dict[str, Any] | None, cells: list[dict[str, Any]]) -> None:
    """Re-price market_comparison at the board's displayed FG quotes (one quote per run)."""
    if not pred or not isinstance(pred.get("market_comparison"), dict):
        return
    fg = {c.get("market"): c for c in cells if c.get("segment") == "FG"}
    cmp = pred["market_comparison"]
    ens = pred.get("ensemble") or {}
    spread = (fg.get("spread") or {}).get("line")
    total = (fg.get("total") or {}).get("line")
    if spread is not None and spread != cmp.get("home_spread"):
        cmp["schedule_home_spread"] = cmp.get("home_spread")
        cmp["home_spread"] = spread
        if ens.get("home_margin") is not None:
            cmp["spread_edge_pts"] = round(ens["home_margin"] + spread, 2)
            cmp["spread_lean"] = "HOME" if cmp["spread_edge_pts"] > 0 else "AWAY"
        _recal(cmp, "home_cover_prob", cmp.get("spread_edge_pts"), "CAL_COVER")
        for k in ("home_cover_prob", "push_prob"):
            cmp.pop(k, None)  # simulated at the old line; stale
    if total is not None and total != cmp.get("total"):
        cmp["schedule_total"] = cmp.get("total")
        cmp["total"] = total
        if ens.get("total") is not None:
            cmp["total_edge_pts"] = round(ens["total"] - total, 2)
            cmp["total_lean"] = "OVER" if cmp["total_edge_pts"] > 0 else "UNDER"
        _recal(cmp, "over_prob", cmp.get("total_edge_pts"), "CAL_OVER")
        for k in ("over_prob", "under_prob"):
            cmp.pop(k, None)
    cmp["quote_source"] = "board_fg_cells"


def _recal(cmp: dict[str, Any], key: str, edge: float | None, coef: str) -> None:
    platt = cmp.get("platt_diagnostics")
    if not isinstance(platt, dict):
        platt = cmp.get("calibrated")
    if not isinstance(platt, dict) or edge is None:
        return
    from gbsv_nfl.models import stats_joint_coefs
    from gbsv_nfl.models.stats_ensemble import _platt

    platt[key] = round(_platt(edge, getattr(stats_joint_coefs, coef)), 4)
    platt.setdefault("role", "diagnostics_only")
    cmp["platt_diagnostics"] = platt
    cmp["calibrated"] = platt  # alias


def grade_prediction_board(
    cells: tuple[PredictionCell, ...],
    *,
    fg_home: int | None,
    fg_away: int | None,
    h1_home: int | None = None,
    h1_away: int | None = None,
    q1_home: int | None = None,
    q1_away: int | None = None,
    void: bool = False,
    output_path: Path | None = None,
) -> tuple[CellGrade, ...]:
    grades = grade_board(
        cells,
        fg_home=fg_home,
        fg_away=fg_away,
        h1_home=h1_home,
        h1_away=h1_away,
        q1_home=q1_home,
        q1_away=q1_away,
        void=void,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([grade.model_dump(mode="json") for grade in grades], indent=2),
            encoding="utf-8",
        )
    return grades


_CELL_VIEW_KEYS = (
    "segment",
    "market",
    "availability",
    "decision",
    "provider",
    "bookmaker",
    "book_class",
    "selection_side",
    "line",
    "american_price",
    "opposite_american_price",
    "quote_timestamp_utc",
    "freshness_seconds",
    "quote_observation_id",
    "quote_raw_payload_ref",
    "quote_provider_event_id",
    "sharp_bookmaker",
    "sharp_line",
    "sharp_american_price",
    "square_bookmaker",
    "square_line",
    "square_american_price",
    "sharp_square_status",
    "sharp_square_line_delta",
    "sharp_square_price_delta",
    "sharp_book_count",
    "square_book_count",
    "clv",
    "clv_unavailable_reason",
    "reason",
)


def _sharp_square_summary(cells: list[dict[str, Any]]) -> dict[str, Any]:
    compared = 0
    line_disagree = 0
    sharp_only = 0
    square_only = 0
    for cell in cells:
        status = cell.get("sharp_square_status")
        if status == "sharp_vs_square":
            compared += 1
            delta = cell.get("sharp_square_line_delta")
            if delta not in (None, 0, 0.0):
                line_disagree += 1
        elif status == "sharp_only":
            sharp_only += 1
        elif status == "square_only":
            square_only += 1
    return {
        "cells_compared": compared,
        "cells_line_disagree": line_disagree,
        "cells_sharp_only": sharp_only,
        "cells_square_only": square_only,
        "note": "diagnostic prior; does not change PASS",
    }


def _captured_game_ids(capture: Any) -> frozenset[str]:
    """Game ids captured in this run. Reads ``game_ids`` (current) or ``game_id`` (boards
    persisted before multi-event capture); both shapes exist in hosted blob storage."""
    if not isinstance(capture, dict):
        return frozenset()
    ids = capture.get("game_ids")
    if isinstance(ids, list):
        return frozenset(value for value in ids if isinstance(value, str))
    single = capture.get("game_id")
    return frozenset({single}) if isinstance(single, str) else frozenset()


def public_board_view(
    payload: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    max_board_age_hours: int | None = None,
) -> dict[str, Any]:
    """Compact hosted view with cells for quoted games and this run's captures.

    Freshness is reported explicitly so a board that stopped refreshing is never
    indistinguishable from a current one. ``freshness`` is ``"FRESH"``, ``"STALE"``, or
    ``"UNKNOWN"`` (no ``generated_at_utc`` on the artifact, or no threshold supplied).
    """
    capture = payload.get("capture")
    captured_game_ids = _captured_game_ids(capture)
    games_in = payload.get("games")
    games = games_in if isinstance(games_in, list) else []
    quoted_cell_games = 0
    full_15_union_count = 0
    quoted_games: list[dict[str, Any]] = []
    visible_cells: list[dict[str, Any]] = []
    for entry in games:
        if not isinstance(entry, dict):
            continue
        quoted = entry.get("quoted_cell_count", 0)
        if not isinstance(quoted, int):
            quoted = 0
        if quoted > 0:
            quoted_cell_games += 1
        if quoted == 15:
            full_15_union_count += 1
        game_obj = entry.get("game")
        game = game_obj if isinstance(game_obj, dict) else {}
        game_id = game.get("game_id")
        is_captured = isinstance(game_id, str) and game_id in captured_game_ids
        include = quoted > 0 or is_captured or isinstance(entry.get("prediction"), dict)
        if not include:
            continue
        summary: dict[str, Any] = {
            "prediction": entry.get("prediction"),
            "preview": entry.get("preview"),
            "game_id": game_id,
            "week": game.get("week"),
            "kickoff_utc": game.get("kickoff_utc"),
            "home_team_id": game.get("home_team_id"),
            "away_team_id": game.get("away_team_id"),
            "quoted_cell_count": quoted,
            "captured_this_run": is_captured,
        }
        if is_captured or quoted > 0:
            cells_in = entry.get("cells")
            cells: list[dict[str, Any]] = []
            if isinstance(cells_in, list):
                for cell in cells_in:
                    if isinstance(cell, dict):
                        cells.append({key: cell.get(key) for key in _CELL_VIEW_KEYS})
            summary["cells"] = cells
            summary["sharp_square"] = _sharp_square_summary(cells)
            visible_cells.extend(cells)
        quoted_games.append(summary)
    coverage_in = payload.get("coverage_matrix")
    coverage_src = coverage_in if isinstance(coverage_in, dict) else {}
    generated_at_utc, board_age_seconds, freshness = _board_freshness(
        payload.get("generated_at_utc"), now_utc=now_utc, max_age_hours=max_board_age_hours
    )
    return {
        "release": payload.get("release"),
        "status": "AVAILABLE",
        "freshness": freshness,
        "generated_at_utc": generated_at_utc,
        "board_age_seconds": board_age_seconds,
        "max_board_age_hours": max_board_age_hours,
        "staking_policy": payload.get("staking_policy", "PASS"),
        "primary_output": payload.get("primary_output"),
        "market_role": payload.get("market_role"),
        "model_version": payload.get("model_version"),
        "coefficient_version": payload.get("coefficient_version"),
        "coefficient_source": payload.get("coefficient_source"),
        "coefficients": payload.get("coefficients"),
        "fire_status": payload.get("fire_status"),
        "run_id": payload.get("run_id"),
        "season": payload.get("season"),
        "game_count": payload.get("game_count"),
        "board_sha256": payload.get("board_sha256"),
        "feature_health": payload.get("feature_health"),
        "expected_cells_per_game": EXPECTED_CELLS_PER_GAME,
        "capture": capture if isinstance(capture, dict) else None,
        "quoted_cell_games": quoted_cell_games,
        "full_15_union_count": full_15_union_count,
        "coverage": {
            "observation_count": coverage_src.get("observation_count"),
            "book_count": coverage_src.get("book_count"),
            "full_15_book_game_count": coverage_src.get("full_15_book_game_count"),
            "max_quoted_cells_by_book": coverage_src.get("max_quoted_cells_by_book"),
            "max_quoted_cells_union": coverage_src.get("max_quoted_cells_union"),
        },
        "sharp_square": _sharp_square_summary(visible_cells),
        "quoted_games": quoted_games,
    }


def _board_freshness(
    generated_at: Any,
    *,
    now_utc: datetime | None,
    max_age_hours: int | None,
) -> tuple[str | None, int | None, str]:
    if not isinstance(generated_at, str):
        return None, None, "UNKNOWN"
    try:
        generated = datetime.fromisoformat(generated_at)
    except ValueError:
        return generated_at, None, "UNKNOWN"
    if generated.utcoffset() is None:
        return generated_at, None, "UNKNOWN"
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    age_seconds = int((now - generated.astimezone(UTC)).total_seconds())
    if max_age_hours is None:
        return generated_at, age_seconds, "UNKNOWN"
    stale = age_seconds > max_age_hours * 3600
    return generated_at, age_seconds, "STALE" if stale else "FRESH"


def load_latest_board(data_dir: Path) -> dict[str, Any] | None:
    latest = data_dir / "predictions" / "latest.json"
    if not latest.is_file():
        return None
    loaded = json.loads(latest.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return loaded
