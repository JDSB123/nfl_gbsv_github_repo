"""Research pick-card generation from validated local artifacts.

Design rules (no silent failures, assumptions, or fallbacks):

* Candidate games come only from the requested lookahead window. If the window is
  empty the card says so explicitly; it never widens the window on its own.
* Market baseline probabilities come only from two-sided sportsbook quotes found in the
  observation store. Classification predictions are priced at the model's ``line_used``;
  production stats predictions use the board's exact book, line, prices and timestamp.
  Research regression predictions may use a separately labeled modal-line consensus.
  There is no 50/50 prior and no single-side
  implied probability. Cells without a usable two-sided quote are emitted as
  ``DATA_QUALITY_BLOCK`` with the precise reason.
* Every projection comes from the published board (``stats_card_source``). Retained
  Stack B pipeline artifacts are optional provenance: when they are missing, stale or
  malformed they are ignored and the reason is published in
  ``source_artifacts.pipeline_artifact_status``; they never fail or gate the card.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from gbsv_nfl.canonical.clock import central_label, central_slate_date
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import GameStatus, OddsObservation
from gbsv_nfl.evaluation.cells import DEFAULT_MAX_QUOTE_AGE_HOURS as DEFAULT_MAX_QUOTE_AGE_HOURS
from gbsv_nfl.evaluation.market_quotes import (
    MarketQuoteUnavailable,
    TwoSidedConsensus,
    consensus_for_cell,
)
from gbsv_nfl.evaluation.quote_history import board_quote_cutoffs, latest_quote_context
from gbsv_nfl.evaluation.stats_card_source import (
    JOINT_FEATURES_SOURCE,
    STATS_DERIVED_REASON,
    STATS_DERIVED_STATUS,
    STATS_SOURCE,
    BoardSnapshot,
    board_identity,
    board_joint_features,
    board_validity_problem,
    load_published_board,
    overlay_stats_predictions,
)
from gbsv_nfl.models import stats_joint_coefs
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
from gbsv_nfl.models.feature_policy import (
    MODEL_INPUT_POLICY_VERSION,
    has_current_model_input_policy,
    unverified_pre_event_feature_columns,
)
from gbsv_nfl.models.normal_outcome import cover_probability, over_probability
from gbsv_nfl.models.quality import CLV_CANDIDATE_QUALITY
from gbsv_nfl.pipeline.board_pricing import (
    NO_SIGNAL_BEYOND_MARKET,
    NO_SIGNAL_REASON,
    fire,
    has_market_signal,
    market_anchored_prob,
    market_relative_prob,
    platt_side_prob,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol, create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore

MIN_TRACKING_EDGE = 0.03
DEFAULT_LOOKAHEAD_HOURS = 120
DEFAULT_MAX_PREDICTION_AGE_HOURS = 168
MAX_CANDIDATE_GAMES = 16
PASS_STAKING_POLICY = "PASS"
logger = logging.getLogger(__name__)
FG_ML_TARGET = "home_win"
FG_ML_LEGACY_TARGET = "home_win_fg"
MODEL_DIAGNOSTICS_SCHEMA_VERSION = "nfl-model-diagnostics-v1"
SCORE_PROJECTION_UNAVAILABLE_REASON = (
    "No validated coherent score projection is available from the active target models."
)
BOARD_QUOTE_METHOD = "displayed_book_two_sided_no_vig"
# Board-vs-latest quote tolerance (docs/audits/QUOTE_GATE_TOLERANCE_2026-10-23.md).
# The card prices the board's displayed offer, matched against the displayed book's
# newest two-sided snapshot at or before the board build. A newer snapshot of that book
# only blocks the cell when it moved the offer materially:
# - line: any move of >= 0.5 points (spreads/totals/team totals move in half points, so
#   every real line change is material; float noise below 0.5 is ignored);
# - price: the no-vig probability of the primary side moved by more than 2.0 percentage
#   points (about 10 cents of American price around even money).
MATERIAL_LINE_MOVE_POINTS = 0.5
MATERIAL_NO_VIG_PROB_MOVE = 0.02
_JOINT_SCORE_FIELDS = ("mu_home", "mu_away", "sigma_home", "sigma_away", "rho")

# Honest calibration found no 1H/1Q skill: never present those edges as picks until a
# segment model passes a pre-registered gate (then remove it from this set).
NO_SKILL_SEGMENTS: frozenset[str] = frozenset({"1Q", "1H"})
NO_SKILL_SEGMENT_REASON = "1H/1Q model has no validated skill (honest calibration); no edge"
_SEGMENTS = {"1Q": Segment.FIRST_QUARTER, "1H": Segment.FIRST_HALF, "FG": Segment.FULL_GAME}
_MARKETS = {
    "spread": Market.SPREAD,
    "total": Market.TOTAL,
    "moneyline": Market.MONEYLINE,
    "away_team_total": Market.AWAY_TEAM_TOTAL,
    "home_team_total": Market.HOME_TEAM_TOTAL,
}
PROJECTION_PUSH_REASON = "projection is a push (no projected winner or on the line): no side"


@dataclass(frozen=True, slots=True)
class CellConfig:
    segment: str
    market: str
    target: str | None
    selection_mode: str


CELL_CONFIGS: tuple[CellConfig, ...] = (
    CellConfig("1Q", "spread", "home_cover_1q", "home_away"),
    CellConfig("1Q", "total", "over_1q", "over_under"),
    CellConfig("1Q", "moneyline", "home_win_1q", "home_away"),
    CellConfig("1Q", "away_team_total", "away_team_total_1q", "over_under"),
    CellConfig("1Q", "home_team_total", "home_team_total_1q", "over_under"),
    CellConfig("1H", "spread", "home_cover_1h", "home_away"),
    CellConfig("1H", "total", "over_1h", "over_under"),
    CellConfig("1H", "moneyline", "home_win_1h", "home_away"),
    CellConfig("1H", "away_team_total", "away_team_total_1h", "over_under"),
    CellConfig("1H", "home_team_total", "home_team_total_1h", "over_under"),
    CellConfig("FG", "spread", "home_cover", "home_away"),
    CellConfig("FG", "total", "over", "over_under"),
    CellConfig("FG", "moneyline", FG_ML_TARGET, "home_away"),
    CellConfig("FG", "away_team_total", "away_team_total", "over_under"),
    CellConfig("FG", "home_team_total", "home_team_total", "over_under"),
)

TARGET_TO_CELL: dict[str, CellConfig] = {
    config.target: config for config in CELL_CONFIGS if config.target is not None
}
# Backward compatibility for legacy FG target naming.
TARGET_TO_CELL[FG_ML_LEGACY_TARGET] = CellConfig(
    "FG",
    "moneyline",
    FG_ML_LEGACY_TARGET,
    "home_away",
)


class PickArtifactError(ValueError):
    """Raised when a pipeline artifact is structurally invalid."""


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
    unlock_staking: bool = False,
    max_quote_age_hours: int = DEFAULT_MAX_QUOTE_AGE_HOURS,
    max_prediction_age_hours: int = DEFAULT_MAX_PREDICTION_AGE_HOURS,
    observations: tuple[OddsObservation, ...] | None = None,
    observation_store: ObservationStoreProtocol | None = None,
    ledger_records: tuple[Any, ...] | None = None,
    board: BoardSnapshot | None = None,
) -> PickCardResult:
    """Build the research pick card.

    ``board`` is the board snapshot readiness evaluated; hosted callers pass the same
    snapshot to readiness and to every card build of a request or snapshot run. Without
    it the published board is loaded once here. ``source_artifacts.board_identity``
    names the board the card was built from.
    """
    if lookahead_hours <= 0:
        raise ValueError("lookahead_hours must be positive")
    if max_quote_age_hours <= 0:
        raise ValueError("max_quote_age_hours must be positive")
    if max_prediction_age_hours <= 0:
        raise ValueError("max_prediction_age_hours must be positive")
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    from gbsv_nfl.models.coefficient_registry import ensure_active_coefficients

    # Same coefficient set as the board (registry, TTL cached) or the in-code baseline.
    coefficients = ensure_active_coefficients().as_payload()
    artifacts = _load_latest_pipeline_artifacts(
        data_dir,
        expected_season=season,
        now_utc=now,
        max_prediction_age_hours=max_prediction_age_hours,
    )
    feature_by_id = artifacts.feature_by_id
    prediction_by_game_target = artifacts.prediction_by_game_target
    model_quality = artifacts.model_quality
    # One board read per card: projections, quotes, family agreement and feature summary
    # all come from this snapshot, never a second load.
    published = board.board if board is not None else _load_board(data_dir)
    # The board is the only projection source, so it carries the freshness gate the
    # Stack B artifacts used to: a missing, stale, future-dated or non-stats board serves
    # nothing (every cell becomes "missing prediction row"), and the reason is published.
    board_problem = board_validity_problem(published, now, max_prediction_age_hours)
    serving_board = published if board_problem is None else {}
    schedule = NflverseSchedules(RawObjectStore(data_dir)).fetch(season)
    candidate_records, window_note = _candidate_records(schedule.records, now, lookahead_hours)
    # One source everywhere: every card projection is the board's stats-only predicted
    # score. Market lines are used only for pricing, edge and CLV.
    prediction_by_game_target = overlay_stats_predictions(
        prediction_by_game_target,
        serving_board,
        [record.game.game_id for record in candidate_records],
    )

    quote_window_start = now - timedelta(hours=max_quote_age_hours)
    # Quotes come from the configured odds store (Azure SQL in production, which
    # the hourly/T-6h pulls write to). The SQLite blob copy is frozen once
    # STORE_BACKEND=sql and must not be read here (it produced NO_FRESH_ODDS).
    store = observation_store
    if observations is None:
        if store is None:
            store = create_observation_store(data_dir, read_only=True)
        observations = latest_quote_context(
            store,
            [record.game.game_id for record in candidate_records],
            quote_window_start,
            now,
            historical_cutoffs=board_quote_cutoffs(
                prediction_by_game_target, quote_window_start, now
            ),
        )

    game_rows, tracking_leans, official_bets, blocked_rows = _evaluate_candidates(
        candidate_records,
        feature_by_id,
        prediction_by_game_target,
        observations,
        now,
        max_quote_age_hours=max_quote_age_hours,
        unlock_staking=unlock_staking,
    )
    tracking_leans, official_bets = _annotate_family_agreement(
        data_dir, game_rows, tracking_leans, official_bets, board=published
    )
    model_diagnostics = _build_model_diagnostics(
        candidate_records,
        feature_by_id=feature_by_id,
        prediction_by_game_target=prediction_by_game_target,
        game_rows=game_rows,
        model_quality=model_quality,
        artifacts=artifacts,
        run_id=_run_id(artifacts, published),
        serving_board=serving_board,
        board_problem=board_problem,
    )

    tracking_leans.sort(key=lambda row: float(row.get("edge") or 0.0), reverse=True)
    official_bets.sort(key=lambda row: float(row.get("edge") or 0.0), reverse=True)
    staking_policy = PASS_STAKING_POLICY
    picks = tracking_leans[:10]
    model_families = sorted(
        {
            str(row["model_feature_family"])
            for targets in prediction_by_game_target.values()
            for row in targets.values()
            if isinstance(row.get("model_feature_family"), str)
        }
    )

    from gbsv_nfl.tracking.ledger import BetRecordStore, compute_clv_summary

    clv_summary_dict: dict[str, Any] = {}
    try:
        # Snapshot timer passes immutable ledger_records from single store sync.
        # Normal callers leave it None (standard blob sync per call).
        if ledger_records is not None:
            all_records = ledger_records
        else:
            ledger_store = BetRecordStore(data_dir)
            all_records = ledger_store.for_season(season)
        clv_summary = compute_clv_summary(all_records)
        clv_summary_dict = {
            "total_bets": clv_summary.total_bets,
            "bets_with_closing": clv_summary.bets_with_closing,
            "bets_graded": clv_summary.bets_graded,
            "mean_clv_points": clv_summary.mean_clv_points,
            "mean_clv_probability": clv_summary.mean_clv_probability,
            "beat_close_rate": clv_summary.beat_close_rate,
            "win_rate": clv_summary.win_rate,
            "roi": clv_summary.roi,
        }
    except Exception:
        pass

    payload = _json_safe(
        {
            "schema_version": "nfl-pick-card-v2",
            "generated_at_utc": now.isoformat(),
            "date": central_slate_date(now).isoformat(),
            "run_id": _run_id(artifacts, published),
            "model_version": "+".join(model_families) if model_families else None,
            "season": season,
            "lookahead_hours": lookahead_hours,
            "candidate_window": {
                "start_utc": now.isoformat(),
                "end_utc": (now + timedelta(hours=lookahead_hours)).isoformat(),
                "start_central": central_label(now),
                "end_central": central_label(now + timedelta(hours=lookahead_hours)),
                "candidate_game_count": len(candidate_records),
                "note": window_note,
            },
            "quote_window": {
                "start_utc": quote_window_start.isoformat(),
                "end_utc": now.isoformat(),
                "max_quote_age_hours": max_quote_age_hours,
                "observation_count": len(observations),
            },
            "staking_policy": staking_policy,
            "coefficient_version": coefficients["coefficient_version"],
            "coefficient_source": coefficients["coefficient_source"],
            "coefficients": coefficients,
            "fire_status": _card_fire_status(published),
            "staking_override_requested": unlock_staking,
            "staking_override_status": (
                "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE"
                if unlock_staking
                else "NOT_REQUESTED"
            ),
            "official_bet_count": len(official_bets),
            "official_bets": official_bets,
            "tracking_lean_count": len(tracking_leans),
            "tracking_leans": tracking_leans,
            "pick_count": len(picks),
            "picks": picks,
            "blocked_count": len(blocked_rows),
            "blocked_reasons": _count_reasons(blocked_rows),
            "clv_summary": clv_summary_dict,
            "human_summary": _human_summary(
                game_rows=game_rows,
                candidate_records=candidate_records,
                official_bets=official_bets,
                tracking_leans=tracking_leans,
                observations=observations,
                max_quote_age_hours=max_quote_age_hours,
            ),
            "games": game_rows,
            "model_diagnostics": model_diagnostics,
            "model_projection": _model_projection(model_diagnostics),
            "source_artifacts": {
                "board_run_id": published.get("run_id"),
                "board_generated_at_utc": published.get("generated_at_utc"),
                # The board this card was built from; hosted callers compare it with
                # readiness ``evidence.board.identity`` before claiming READY.
                "board_identity": board_identity(published),
                "board_status": "SERVED" if board_problem is None else f"BLOCKED: {board_problem}",
                "board_coefficient_version": published.get("coefficient_version"),
                # Retained Stack B artifacts are optional provenance; never a projection.
                "pipeline_dir": str(artifacts.directory) if artifacts.directory else None,
                "features": (
                    str(artifacts.directory / "features.json") if artifacts.directory else None
                ),
                "predictions": (
                    str(artifacts.directory / "predictions.json") if artifacts.directory else None
                ),
                "pipeline_artifact_status": artifacts.status,
                "observations": _store_label(store),
                "pipeline_manifest_validated": artifacts.manifest_validated,
            },
            "policy_notes": _policy_notes(),
        }
    )
    return PickCardResult(payload=payload)


def _latest_quotes(
    store: ObservationStoreProtocol,
    candidate_records: list[NflverseScheduleRecord],
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[OddsObservation, ...]:
    """Latest quote per (game, book, segment, market, side) inside the window.

    Only candidate games are read; remote stores reduce to the latest provider
    timestamp in SQL and every backend is reduced again here.
    """
    game_ids = [record.game.game_id for record in candidate_records]
    if not game_ids:
        return ()
    rows = store.iter_between_utc(
        start_utc, end_utc, game_ids=game_ids, latest_timestamps_per_key=1
    )
    # A moved line must not leave the superseded line behind, so the key has no
    # line; every row at the key's newest timestamp is kept.
    latest: dict[tuple[str, str, str, str, str], list[OddsObservation]] = {}
    for obs in rows:
        if obs.is_live:
            continue
        key = (obs.game_id, obs.bookmaker, str(obs.segment), str(obs.market), obs.side)
        current = latest.get(key)
        if current is None or obs.provider_timestamp_utc > current[0].provider_timestamp_utc:
            latest[key] = [obs]
        elif obs.provider_timestamp_utc == current[0].provider_timestamp_utc:
            current.append(obs)
    return tuple(obs for group in latest.values() for obs in group)


def _policy_notes() -> str:
    from gbsv_nfl.tracking import live_mode

    if live_mode.enabled():
        return (
            "Live card (owner decision 2026-12-05): full-game fires rated 2+ (moneyline 3+) "
            "are official picks, 1 unit paper stake. A market whose settled picks lose to the "
            "closing line is pulled automatically; validation against the line is still tracked."
        )
    return (
        "Research card only. A configuration flag cannot bypass CLV promotion, "
        "book-completeness, sizing, exposure, and kill-switch evidence."
    )


def _card_fire_status(board: dict[str, Any]) -> dict[str, Any]:
    """The board's evidence-driven fire status per segment x market. FIRE_LIVE everywhere
    (FIRE_RESEARCH with the kill switch) when the board carries none."""
    from gbsv_nfl.tracking.fire_status import board_block, default_statuses

    block = board.get("fire_status")
    if isinstance(block, dict) and isinstance(block.get("cells"), dict):
        return block
    return board_block(default_statuses("board has no fire_status"))


def _store_label(store: Any) -> str:
    if store is None:
        return "provided"
    path = getattr(store, "path", None)
    if path is not None:
        return str(path)
    return f"{type(store).__name__}"


def _candidate_records(
    records: tuple[NflverseScheduleRecord, ...],
    now: datetime,
    lookahead_hours: int,
) -> tuple[list[NflverseScheduleRecord], str]:
    cutoff = now + timedelta(hours=lookahead_hours)
    candidate_records = sorted(
        (
            record
            for record in records
            if record.game.status is GameStatus.SCHEDULED
            and now <= record.game.scheduled_start_utc <= cutoff
        ),
        key=lambda record: record.game.scheduled_start_utc,
    )
    if not candidate_records:
        next_game = min(
            (
                record.game.scheduled_start_utc
                for record in records
                if record.game.status is GameStatus.SCHEDULED
                and record.game.scheduled_start_utc >= now
            ),
            default=None,
        )
        next_text = next_game.isoformat() if next_game is not None else "none in schedule"
        return [], (
            f"no scheduled games within {lookahead_hours}h; window not widened "
            f"(next scheduled kickoff: {next_text})"
        )
    if len(candidate_records) > MAX_CANDIDATE_GAMES:
        return candidate_records[:MAX_CANDIDATE_GAMES], (
            f"{len(candidate_records)} scheduled games in window; truncated to the earliest "
            f"{MAX_CANDIDATE_GAMES}"
        )
    return candidate_records, f"{len(candidate_records)} scheduled games in window"


FAMILY_CONFLICT_NOTE = "pick-card model disagrees with the board projected score on direction"


def _board_direction(preview: dict[str, Any], segment: str, market: str) -> str | None:
    """Direction the published board projection (stats ensemble) points for a cell."""
    row = preview if segment == "FG" else (preview.get("segments") or {}).get(segment) or {}

    def sign(value: Any, pos: str, neg: str) -> str | None:
        v = _as_float(value)
        return None if v is None or v == 0 else (pos if v > 0 else neg)

    if market == "spread":
        return sign(row.get("spread_edge_pts"), "home", "away")
    if market == "total":
        return sign(row.get("total_edge_pts"), "over", "under")
    if market == "moneyline":
        return sign(row.get("predicted_margin"), "home", "away")
    if market in {"home_team_total", "away_team_total"}:
        return sign(row.get(f"{market}_edge_pts"), "over", "under")
    return None


def _load_board(data_dir: Path) -> dict[str, Any]:
    """Published board (local copy, else the blob the board run writes); {} if unavailable."""
    return load_published_board(data_dir)


def _annotate_family_agreement(
    data_dir: Path,
    game_rows: list[dict[str, Any]],
    tracking_leans: list[dict[str, Any]],
    official_bets: list[dict[str, Any]],
    *,
    board: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Annotate (never hide) rows whose direction disagrees with the board projected score.

    ``board`` is the card's board snapshot; it is loaded only when not given.
    """
    if board is None:
        board = _load_board(data_dir)
    previews: dict[str, dict[str, Any]] = {}
    for g in (board or {}).get("games") or []:
        gid = (g.get("game") or {}).get("game_id")
        if isinstance(gid, str) and isinstance(g.get("preview"), dict):
            previews[gid] = g["preview"]
    if not previews:
        return tracking_leans, official_bets
    for row in game_rows:
        if row.get("decision") not in {"LEAN", "BET"}:
            continue
        preview = previews.get(str(row.get("game_id")))
        if preview is None:
            continue
        direction = _board_direction(preview, str(row.get("segment")), str(row.get("market")))
        row["board_direction"] = direction
        row["family_conflict"] = direction is not None and row.get("side") not in (None, direction)
        if row["family_conflict"]:
            row.setdefault("warnings", []).append(FAMILY_CONFLICT_NOTE)
    return tracking_leans, official_bets


def _evaluate_candidates(
    records: list[NflverseScheduleRecord],
    feature_by_id: dict[str, dict[str, Any]],
    prediction_by_game_target: dict[str, dict[str, dict[str, Any]]],
    observations: tuple[OddsObservation, ...],
    now: datetime,
    *,
    max_quote_age_hours: int,
    unlock_staking: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    game_rows: list[dict[str, Any]] = []
    tracking_leans: list[dict[str, Any]] = []
    official_bets: list[dict[str, Any]] = []
    blocked_rows: list[dict[str, Any]] = []
    for record in records:
        game = record.game
        feature = feature_by_id.get(game.game_id)
        prediction_targets = prediction_by_game_target.get(game.game_id, {})

        for config in CELL_CONFIGS:
            prediction = prediction_targets.get(config.target) if config.target else None
            if prediction is None and config.target == FG_ML_TARGET:
                prediction = prediction_targets.get(FG_ML_LEGACY_TARGET)
            row = _build_pick_row(
                record,
                feature,
                prediction,
                observations,
                now,
                config=config,
                max_quote_age_hours=max_quote_age_hours,
                unlock_staking=unlock_staking,
            )
            game_rows.append(row)
            if row["decision"] == "LEAN":
                tracking_leans.append(row)
            elif row["decision"] == "BET":
                official_bets.append(row)
            elif row["decision"] == "DATA_QUALITY_BLOCK":
                blocked_rows.append(row)
    return game_rows, tracking_leans, official_bets, blocked_rows


def _build_model_diagnostics(
    records: list[NflverseScheduleRecord],
    *,
    feature_by_id: dict[str, dict[str, Any]],
    prediction_by_game_target: dict[str, dict[str, dict[str, Any]]],
    game_rows: list[dict[str, Any]],
    model_quality: dict[str, Any],
    artifacts: PipelineArtifacts,
    run_id: str,
    serving_board: dict[str, Any] | None = None,
    board_problem: str | None = None,
) -> dict[str, Any]:
    """Return safe read-only score, quality, feature, and quote diagnostics.

    The pick rows remain the canonical decision payload. This projection is
    deliberately separate so an unavailable quote can block a market action
    without hiding the pre-event model score or its validation evidence. It
    never exposes raw player identifiers, full feature artifacts, post-event
    outcomes, filesystem paths, or a stake recommendation.
    """

    rows_by_game_target: dict[tuple[str, str | None], dict[str, Any]] = {}
    for row in game_rows:
        game_id = row.get("game_id")
        if isinstance(game_id, str):
            rows_by_game_target[(game_id, row.get("target"))] = row

    target_quality_raw = model_quality.get("target_quality")
    target_quality = target_quality_raw if isinstance(target_quality_raw, dict) else {}
    games: list[dict[str, Any]] = []
    for record in records:
        game = record.game
        feature = feature_by_id.get(game.game_id)
        predictions = prediction_by_game_target.get(game.game_id, {})
        cells: list[dict[str, Any]] = []
        for config in CELL_CONFIGS:
            prediction = predictions.get(config.target) if config.target else None
            if prediction is None and config.target == FG_ML_TARGET:
                prediction = predictions.get(FG_ML_LEGACY_TARGET)
            row = rows_by_game_target.get((game.game_id, config.target), {})
            quality_key = str(prediction.get("target")) if prediction is not None else config.target
            quality_detail = target_quality.get(quality_key) if quality_key else None
            cells.append(
                {
                    "segment": config.segment,
                    "market": config.market,
                    "target": config.target,
                    "decision": row.get("decision", "DATA_QUALITY_BLOCK"),
                    "reason": row.get("reason", "diagnostic row was not generated"),
                    "model": _public_model_diagnostic(prediction, quality_detail),
                    "quote_context": _public_quote_context(row),
                }
            )
        if len(cells) != len(CELL_CONFIGS):
            raise RuntimeError("model diagnostics lost the 15-cell invariant")
        games.append(
            {
                "game_id": game.game_id,
                "week": game.week,
                "kickoff_utc": game.scheduled_start_utc.isoformat(),
                "kickoff_central": central_label(game.scheduled_start_utc),
                "away_team_id": game.away_team_id,
                "home_team_id": game.home_team_id,
                "feature_summary": _game_feature_summary(
                    serving_board or {},
                    game.game_id,
                    feature,
                    board_problem=board_problem,
                ),
                "score_projection": _public_score_projection(
                    predictions,
                    target_quality=target_quality,
                ),
                "cell_count": len(cells),
                "blocked_cell_count": sum(
                    cell["decision"] == "DATA_QUALITY_BLOCK" for cell in cells
                ),
                "cells": cells,
            }
        )

    return cast(
        dict[str, Any],
        _json_safe(
            {
                "schema_version": MODEL_DIAGNOSTICS_SCHEMA_VERSION,
                "pipeline": {
                    "run_id": run_id,
                    "run_completed_utc": artifacts.manifest.get("run_completed_utc"),
                    "manifest_validated": artifacts.manifest_validated,
                    "artifact_status": artifacts.status,
                    "model_quality_available": bool(target_quality),
                    "overall_model_quality": model_quality.get("model_quality"),
                    "overall_quality_blockers": _string_values(
                        model_quality.get("quality_blockers")
                    ),
                },
                "games": games,
            },
        ),
    )


def _public_score_projection(
    predictions: dict[str, dict[str, Any]],
    *,
    target_quality: dict[str, Any],
) -> dict[str, Any]:
    """Return a segment scorecard only for active, validated joint model routes.

    Independent market models may each expose a regression mean, but their values do
    not constitute a single score distribution. This boundary deliberately withholds
    those values rather than reconciling or rounding them into a misleading score.
    """

    segments = [
        _public_segment_score_projection(segment, predictions, target_quality=target_quality)
        for segment in _SEGMENTS
    ]
    all_available = all(segment["available"] for segment in segments)
    return {
        "available": all_available,
        "coherent": all_available,
        "reason": None if all_available else SCORE_PROJECTION_UNAVAILABLE_REASON,
        "source_status": (
            "VALIDATED_ACTIVE_JOINT_SCORE_MODELS"
            if all_available
            else "UNAVAILABLE_NO_COMPLETE_VALIDATED_SCORECARD"
        ),
        "segments": segments,
    }


def _public_segment_score_projection(
    segment: str,
    predictions: dict[str, dict[str, Any]],
    *,
    target_quality: dict[str, Any],
) -> dict[str, Any]:
    segment_configs = [config for config in CELL_CONFIGS if config.segment == segment]
    by_target: dict[str, dict[str, Any]] = {}
    for config in segment_configs:
        target = config.target
        if target is None:
            return _unavailable_segment_score_projection(
                segment,
                "UNAVAILABLE_UNCONFIGURED_TARGET",
            )
        prediction = predictions.get(target)
        if prediction is None and target == FG_ML_TARGET:
            prediction = predictions.get(FG_ML_LEGACY_TARGET)
        if prediction is None:
            return _unavailable_segment_score_projection(
                segment,
                "UNAVAILABLE_MISSING_TARGET_PREDICTION",
            )
        policy_block = _model_artifact_policy_block(prediction, target=target)
        if policy_block is not None:
            return _unavailable_segment_score_projection(
                segment,
                "UNAVAILABLE_POLICY_BLOCK",
            )
        by_target[target] = prediction

    variants = {prediction.get("model_variant") for prediction in by_target.values()}
    if len(variants) != 1:
        return _unavailable_segment_score_projection(
            segment,
            "UNAVAILABLE_INCONSISTENT_JOINT_ROUTE",
        )
    variant = next(iter(variants))
    if not isinstance(variant, str) or not variant.startswith("joint:"):
        return _unavailable_segment_score_projection(
            segment,
            "UNAVAILABLE_NO_ACTIVE_COMPATIBLE_JOINT_ROUTE",
        )

    families = {prediction.get("model_feature_family") for prediction in by_target.values()}
    if len(families) != 1 or not isinstance(next(iter(families)), str):
        return _unavailable_segment_score_projection(
            segment,
            "UNAVAILABLE_INCONSISTENT_JOINT_METADATA",
        )

    quality_by_target: dict[str, str] = {}
    joint_scores: list[dict[str, float]] = []
    for target, prediction in by_target.items():
        quality_detail = target_quality.get(target)
        quality_record = quality_detail if isinstance(quality_detail, dict) else {}
        quality = prediction.get("model_quality") or quality_record.get("model_quality")
        blockers = _string_values(
            prediction.get("model_quality_blockers") or quality_record.get("quality_blockers")
        )
        if not isinstance(quality, str) or not quality.startswith("candidate_") or blockers:
            return _unavailable_segment_score_projection(
                segment,
                "UNAVAILABLE_QUALITY_GATE",
            )
        joint = _validated_joint_score(prediction.get("joint_score"))
        if joint is None:
            return _unavailable_segment_score_projection(
                segment,
                "UNAVAILABLE_INVALID_JOINT_SCORE_METADATA",
            )
        quality_by_target[target] = quality
        joint_scores.append(joint)

    reference = joint_scores[0]
    if not all(_same_joint_score(reference, joint) for joint in joint_scores[1:]):
        return _unavailable_segment_score_projection(
            segment,
            "UNAVAILABLE_INCONSISTENT_JOINT_SCORE_METADATA",
        )

    home = reference["mu_home"]
    away = reference["mu_away"]
    return {
        "available": True,
        "coherent": True,
        "reason": None,
        "source_status": "VALIDATED_ACTIVE_JOINT_SCORE_MODEL",
        "segment": segment,
        "home_expected_points": home,
        "away_expected_points": away,
        "total_expected_points": home + away,
        "margin_expected_points": home - away,
        "model_route": variant,
        "model_feature_family": next(iter(families)),
        "quality": {"by_target": quality_by_target},
    }


def _unavailable_segment_score_projection(segment: str, source_status: str) -> dict[str, Any]:
    """Return an explicitly non-numeric score projection state for a segment."""

    return {
        "available": False,
        "coherent": False,
        "reason": SCORE_PROJECTION_UNAVAILABLE_REASON,
        "source_status": source_status,
        "segment": segment,
        "home_expected_points": None,
        "away_expected_points": None,
        "total_expected_points": None,
        "margin_expected_points": None,
        "model_route": None,
        "model_feature_family": None,
        "quality": None,
    }


def _validated_joint_score(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    parsed: dict[str, float] = {}
    for field in _JOINT_SCORE_FIELDS:
        numeric = _as_float(value.get(field))
        if numeric is None:
            return None
        parsed[field] = numeric
    if parsed["sigma_home"] <= 0.0 or parsed["sigma_away"] <= 0.0:
        return None
    if not -1.0 <= parsed["rho"] <= 1.0:
        return None
    return parsed


def _same_joint_score(left: dict[str, float], right: dict[str, float]) -> bool:
    return all(
        math.isclose(left[field], right[field], abs_tol=1e-9) for field in _JOINT_SCORE_FIELDS
    )


def _public_model_diagnostic(
    prediction: dict[str, Any] | None,
    quality_detail: Any,
) -> dict[str, Any]:
    if prediction is None:
        return {
            "available": False,
            "reason": "prediction artifact has no row for this target",
        }
    quality = quality_detail if isinstance(quality_detail, dict) else {}
    metrics = quality.get("metrics")
    is_stats_projection = prediction.get("projection_source") == STATS_SOURCE
    all_feature_columns = _string_values(prediction.get("model_feature_columns"))
    feature_columns = _public_model_feature_columns(all_feature_columns)
    unsafe_columns = unverified_pre_event_feature_columns(all_feature_columns)
    input_policy_version = prediction.get("model_input_policy_version")
    target = prediction.get("target")
    target_name = target if isinstance(target, str) else None
    policy_block = _model_artifact_policy_block(prediction, target=target_name)
    metadata = {
        "available": True,
        "kind": prediction.get("model_kind") or quality.get("model_kind"),
        "quality": prediction.get("model_quality") or quality.get("model_quality"),
        "quality_blockers": _string_values(
            prediction.get("model_quality_blockers") or quality.get("quality_blockers")
        ),
        "quality_metrics": (
            _json_safe(metrics) if isinstance(metrics, dict) and not is_stats_projection else {}
        ),
        "feature_family": prediction.get("model_feature_family"),
        "input_policy_version": input_policy_version,
        "input_policy_current": has_current_model_input_policy(input_policy_version),
        "variant": prediction.get("model_variant"),
        "feature_count": _as_non_negative_int(prediction.get("model_feature_count")),
        "feature_columns": feature_columns,
        "withheld_feature_column_count": len(all_feature_columns) - len(feature_columns),
        "unverified_pre_event_feature_columns": list(unsafe_columns),
    }
    if is_stats_projection:
        metadata.update(
            {
                "projection_source": prediction.get("projection_source"),
                "projection_validation_status": prediction.get("projection_validation_status"),
                "artifact_model_quality": prediction.get("artifact_model_quality"),
                "artifact_quality_metrics": _json_safe(metrics)
                if isinstance(metrics, dict)
                else {},
                "artifact_variant": metadata["variant"],
                "artifact_feature_count": metadata["feature_count"],
                "artifact_feature_columns": metadata["feature_columns"],
                "variant": prediction.get("board_model_id"),
                "feature_count": None,
                "feature_columns": [],
                "feature_metadata_note": (
                    "Statistics component inputs are reported on the prediction board; "
                    "retained artifact features do not describe this projection."
                ),
            }
        )
    if policy_block is not None:
        # The artifact remains auditable, but obsolete or unsafe model scores are not
        # published as current evidence to an operator or dashboard.
        return {**metadata, "available": False, **policy_block}
    return {
        **metadata,
        "p_raw": _as_float(prediction.get("p_raw")),
        "p_calibrated_at_artifact_line": _as_float(prediction.get("p_calibrated")),
        "artifact_line": _as_float(prediction.get("line_used")),
        "artifact_line_source": prediction.get("line_source"),
        "line_convention": prediction.get("line_convention"),
        "mu": _as_float(prediction.get("mu")),
        "sigma": _as_float(prediction.get("sigma")),
        "clv": _as_float(prediction.get("clv")),
        "clv_unavailable_reason": prediction.get("clv_unavailable_reason"),
    }


def _model_artifact_policy_block(
    prediction: dict[str, Any],
    *,
    target: str | None,
) -> dict[str, Any] | None:
    """Return auditable fail-closed metadata when a prediction cannot be served.

    Board-projected rows (``projection_source == STATS_SOURCE``) are gated on the board's
    own input policy: the stats-only model must not have used market inputs. Their
    projection never comes from a Stack B artifact, so that artifact's policy fields are
    provenance only. Any other row is checked against the Stack B artifact policy.
    """
    if prediction.get("projection_source") == STATS_SOURCE:
        if prediction.get("market_inputs_used") is not False:
            return {
                "reason": "board projection is not certified market-input free",
                "market_inputs_used": prediction.get("market_inputs_used"),
            }
        if target is None:
            return {"reason": "cell has no configured production model target"}
        return None
    input_policy_version = prediction.get("model_input_policy_version")
    if not has_current_model_input_policy(input_policy_version):
        return {
            "reason": "prediction artifact uses an unknown or obsolete pre-event input policy",
            "artifact_model_input_policy_version": input_policy_version,
            "required_model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
        }
    if target is None:
        return {
            "reason": "cell has no configured production model target",
        }
    expected_variant = PRODUCTION_VARIANTS.get(target)
    artifact_variant = prediction.get("model_variant")
    if artifact_variant != expected_variant:
        return {
            "reason": "prediction artifact variant does not match the active production policy",
            "artifact_model_variant": artifact_variant,
            "required_model_variant": expected_variant,
        }
    unsafe_columns = unverified_pre_event_feature_columns(prediction.get("model_feature_columns"))
    if unsafe_columns:
        return {
            "reason": "prediction uses model features without verified pre-event availability",
            "blocked_model_feature_columns": list(unsafe_columns),
        }
    return None


def _public_quote_context(row: dict[str, Any]) -> dict[str, Any]:
    quote_asof = row.get("market_quote_asof_utc")
    quoted = isinstance(quote_asof, str) and bool(quote_asof)
    p_model = row.get("p_model_home")
    if p_model is None:
        p_model = row.get("p_model_over")
    if p_model is None:
        p_model = row.get("p_model_pick")
    p_market = row.get("p_market_home_no_vig")
    if p_market is None:
        p_market = row.get("p_market_over_no_vig")
    if p_market is None:
        p_market = row.get("p_market_pick_no_vig")
    return {
        "available": quoted,
        "as_of_utc": quote_asof if quoted else None,
        "line": row.get("line_used") if quoted else None,
        "selected_price": row.get("selected_price") if quoted else None,
        "primary_price": row.get("primary_price") if quoted else None,
        "book_count": row.get("market_book_count") if quoted else 0,
        "books": _string_values(row.get("market_books")) if quoted else [],
        "observed_lines": _json_safe(row.get("observed_lines")) if not quoted else [],
        "candidate_book_count": row.get("candidate_book_count") if not quoted else 0,
        "model_probability_at_live_line": _as_float(p_model) if quoted else None,
        "market_probability_no_vig": _as_float(p_market) if quoted else None,
        "edge": _as_float(row.get("edge")) if quoted else None,
    }


STACK_B_FEATURE_SOURCE = "stack_b_retained_feature_row"
STACK_B_FEATURE_PROVENANCE = (
    "retained Stack B feature row: provenance only, not an input of the served board projection"
)


def _game_feature_summary(
    serving_board: dict[str, Any],
    game_id: str,
    feature: dict[str, Any] | None,
    *,
    board_problem: str | None,
) -> dict[str, Any]:
    """Feature summary for one card game, sourced from the served board.

    The source is the board's own joint-model inputs for the game
    (``prediction.components.joint.features``), which the served projection was computed
    from. A retained Stack B feature row is published only as labelled provenance under
    ``stack_b_fallback``; it becomes the ``source`` only when the board has no usable
    feature block for the game. Never raises: a missing or malformed block is reported as
    unavailable with the reason, and never fails the card.
    """
    try:
        if board_problem is not None:
            board_block: dict[str, Any] = {
                "available": False,
                "reason": f"board not served: {board_problem}",
            }
        else:
            board_block = board_joint_features(serving_board, game_id)
            if board_block.get("available") is True:
                generated = serving_board.get("generated_at_utc")
                run_id = serving_board.get("run_id")
                board_block = {
                    **board_block,
                    "board_run_id": run_id if isinstance(run_id, str) else None,
                    # Computed when the board was built, from pre-event data only.
                    "computed_at_utc": generated if isinstance(generated, str) else None,
                }
    except Exception as error:  # diagnostics only
        board_block = {
            "available": False,
            "reason": f"board feature block unreadable: {type(error).__name__}",
        }
    stack_b: dict[str, Any] | None = None
    if isinstance(feature, dict):
        try:
            stack_b = {
                **_public_feature_summary(feature),
                "provenance": STACK_B_FEATURE_PROVENANCE,
            }
        except Exception as error:  # diagnostics only
            stack_b = {
                "available": False,
                "reason": f"retained feature row unreadable: {type(error).__name__}",
                "provenance": STACK_B_FEATURE_PROVENANCE,
            }
    if board_block.get("available") is True:
        source: str | None = JOINT_FEATURES_SOURCE
    elif stack_b is not None and stack_b.get("available") is True:
        source = STACK_B_FEATURE_SOURCE
    else:
        source = None
    summary: dict[str, Any] = {
        "available": source is not None,
        "source": source,
        "reason": None if source == JOINT_FEATURES_SOURCE else board_block.get("reason"),
        "board_joint": board_block,
    }
    if stack_b is not None:
        summary["stack_b_fallback"] = stack_b
    return summary


def _public_feature_summary(feature: dict[str, Any] | None) -> dict[str, Any]:
    """Publish a curated feature summary, never the raw feature row.

    Player names/identifiers, referee data, geography, and realized outcomes
    stay in the protected artifact. The values below are the pre-event inputs
    that explain a model cell's context and expose missingness explicitly.
    """

    if feature is None:
        return {"available": False, "reason": "feature artifact has no row for this game"}

    feature_as_of = feature.get("feature_as_of_utc")
    feature_as_of_utc = feature_as_of.strip() if isinstance(feature_as_of, str) else None
    if not feature_as_of_utc:
        feature_as_of_utc = None
    tracked: dict[str, Any] = {
        "context.rest_home_days": feature.get("rest_home"),
        "context.rest_away_days": feature.get("rest_away"),
        "context.rest_difference_days": feature.get("rest_diff"),
        "context.short_week": feature.get("short_week"),
        "context.division_game": feature.get("div_game"),
        "context.away_travel_miles": feature.get("away_travel_miles"),
        "context.home_travel_miles": feature.get("home_travel_miles"),
        "context.away_timezone_shift_hours": feature.get("away_tz_shift_hours"),
        "form.home_margin_roll_5": feature.get("home_margin_roll_5"),
        "form.away_margin_roll_5": feature.get("away_margin_roll_5"),
        "form.margin_difference_roll_5": feature.get("margin_diff_5"),
        "form.epa_net_difference_roll_5": feature.get("epa_net_diff_5"),
        "form.cpoe_difference_roll_5": feature.get("cpoe_diff_5"),
        "form.home_offensive_epa_roll_5": feature.get("home_off_epa_roll_5"),
        "form.away_offensive_epa_roll_5": feature.get("away_off_epa_roll_5"),
        "form.home_defensive_epa_roll_5": feature.get("home_def_epa_roll_5"),
        "form.away_defensive_epa_roll_5": feature.get("away_def_epa_roll_5"),
        "form.home_cpoe_roll_5": feature.get("home_cpoe_roll_5"),
        "form.away_cpoe_roll_5": feature.get("away_cpoe_roll_5"),
        "pbp_efficiency.home_red_zone_td_rate_roll_5": feature.get("home_red_zone_td_rate_roll_5"),
        "pbp_efficiency.away_red_zone_td_rate_roll_5": feature.get("away_red_zone_td_rate_roll_5"),
        "pbp_efficiency.home_red_zone_td_rate_allowed_roll_5": feature.get(
            "home_red_zone_td_rate_allowed_roll_5"
        ),
        "pbp_efficiency.away_red_zone_td_rate_allowed_roll_5": feature.get(
            "away_red_zone_td_rate_allowed_roll_5"
        ),
        "pbp_efficiency.home_third_down_conv_rate_roll_5": feature.get(
            "home_third_down_conv_rate_roll_5"
        ),
        "pbp_efficiency.away_third_down_conv_rate_roll_5": feature.get(
            "away_third_down_conv_rate_roll_5"
        ),
        "pbp_efficiency.home_third_down_conv_rate_allowed_roll_5": feature.get(
            "home_third_down_conv_rate_allowed_roll_5"
        ),
        "pbp_efficiency.away_third_down_conv_rate_allowed_roll_5": feature.get(
            "away_third_down_conv_rate_allowed_roll_5"
        ),
        "pbp_efficiency.home_fourth_down_conv_rate_roll_5": feature.get(
            "home_fourth_down_conv_rate_roll_5"
        ),
        "pbp_efficiency.away_fourth_down_conv_rate_roll_5": feature.get(
            "away_fourth_down_conv_rate_roll_5"
        ),
        "pbp_efficiency.home_fourth_down_conv_rate_allowed_roll_5": feature.get(
            "home_fourth_down_conv_rate_allowed_roll_5"
        ),
        "pbp_efficiency.away_fourth_down_conv_rate_allowed_roll_5": feature.get(
            "away_fourth_down_conv_rate_allowed_roll_5"
        ),
        "injuries.home_qb_out_count": feature.get("home_qb_out_prior"),
        "injuries.away_qb_out_count": feature.get("away_qb_out_prior"),
        "injuries.home_skill_out_count": feature.get("home_skill_out_prior"),
        "injuries.away_skill_out_count": feature.get("away_skill_out_prior"),
        "weather.temperature_f": feature.get("temp"),
        "weather.wind_mph": feature.get("wind"),
        "weather.as_of_utc": feature.get("weather_asof_utc"),
        "weather.forecast_for_utc": feature.get("weather_forecast_for_utc"),
        "market_anchors.spread_home_handicap": feature.get("market_spread_home_handicap"),
        "market_anchors.spread_source": feature.get("market_spread_source"),
        "market_anchors.total": feature.get("market_total"),
        "market_anchors.total_source": feature.get("market_total_source"),
        "market_anchors.home_win_probability_no_vig": feature.get("market_home_prob_novig"),
        "market_anchors.moneyline_source": feature.get("market_ml_source"),
    }
    return cast(
        dict[str, Any],
        _json_safe(
            {
                "available": True,
                "artifact_feature_as_of_utc": feature_as_of_utc,
                "feature_as_of_status": (
                    "RECORDED_NOT_PUBLICLY_VALIDATED" if feature_as_of_utc else "NOT_RECORDED"
                ),
                "context": {
                    "rest_home_days": tracked["context.rest_home_days"],
                    "rest_away_days": tracked["context.rest_away_days"],
                    "rest_difference_days": tracked["context.rest_difference_days"],
                    "short_week": tracked["context.short_week"],
                    "division_game": tracked["context.division_game"],
                    "away_travel_miles": tracked["context.away_travel_miles"],
                    "home_travel_miles": tracked["context.home_travel_miles"],
                    "away_timezone_shift_hours": tracked["context.away_timezone_shift_hours"],
                },
                "form": {
                    "home_margin_roll_5": tracked["form.home_margin_roll_5"],
                    "away_margin_roll_5": tracked["form.away_margin_roll_5"],
                    "margin_difference_roll_5": tracked["form.margin_difference_roll_5"],
                    "epa_net_difference_roll_5": tracked["form.epa_net_difference_roll_5"],
                    "cpoe_difference_roll_5": tracked["form.cpoe_difference_roll_5"],
                    "home_offensive_epa_roll_5": tracked["form.home_offensive_epa_roll_5"],
                    "away_offensive_epa_roll_5": tracked["form.away_offensive_epa_roll_5"],
                    "home_defensive_epa_roll_5": tracked["form.home_defensive_epa_roll_5"],
                    "away_defensive_epa_roll_5": tracked["form.away_defensive_epa_roll_5"],
                    "home_cpoe_roll_5": tracked["form.home_cpoe_roll_5"],
                    "away_cpoe_roll_5": tracked["form.away_cpoe_roll_5"],
                },
                "pbp_efficiency_prior_five_completed_games": {
                    "window": "same_season_prior_five_completed_games",
                    "home_red_zone_td_rate": tracked["pbp_efficiency.home_red_zone_td_rate_roll_5"],
                    "away_red_zone_td_rate": tracked["pbp_efficiency.away_red_zone_td_rate_roll_5"],
                    "home_red_zone_td_rate_allowed": tracked[
                        "pbp_efficiency.home_red_zone_td_rate_allowed_roll_5"
                    ],
                    "away_red_zone_td_rate_allowed": tracked[
                        "pbp_efficiency.away_red_zone_td_rate_allowed_roll_5"
                    ],
                    "home_third_down_conversion_rate": tracked[
                        "pbp_efficiency.home_third_down_conv_rate_roll_5"
                    ],
                    "away_third_down_conversion_rate": tracked[
                        "pbp_efficiency.away_third_down_conv_rate_roll_5"
                    ],
                    "home_third_down_conversion_rate_allowed": tracked[
                        "pbp_efficiency.home_third_down_conv_rate_allowed_roll_5"
                    ],
                    "away_third_down_conversion_rate_allowed": tracked[
                        "pbp_efficiency.away_third_down_conv_rate_allowed_roll_5"
                    ],
                    "home_fourth_down_conversion_rate": tracked[
                        "pbp_efficiency.home_fourth_down_conv_rate_roll_5"
                    ],
                    "away_fourth_down_conversion_rate": tracked[
                        "pbp_efficiency.away_fourth_down_conv_rate_roll_5"
                    ],
                    "home_fourth_down_conversion_rate_allowed": tracked[
                        "pbp_efficiency.home_fourth_down_conv_rate_allowed_roll_5"
                    ],
                    "away_fourth_down_conversion_rate_allowed": tracked[
                        "pbp_efficiency.away_fourth_down_conv_rate_allowed_roll_5"
                    ],
                },
                "injuries": {
                    "home_qb_out_count": tracked["injuries.home_qb_out_count"],
                    "away_qb_out_count": tracked["injuries.away_qb_out_count"],
                    "home_skill_out_count": tracked["injuries.home_skill_out_count"],
                    "away_skill_out_count": tracked["injuries.away_skill_out_count"],
                    "home_key_player_out_count": _count_values(
                        feature.get("home_key_player_out_ids_prior")
                    ),
                    "away_key_player_out_count": _count_values(
                        feature.get("away_key_player_out_ids_prior")
                    ),
                },
                "weather": {
                    "temperature_f": tracked["weather.temperature_f"],
                    "wind_mph": tracked["weather.wind_mph"],
                    "source": feature.get("weather_source"),
                    "as_of_utc": tracked["weather.as_of_utc"],
                    "forecast_for_utc": tracked["weather.forecast_for_utc"],
                },
                "market_anchors": {
                    "spread_home_handicap": tracked["market_anchors.spread_home_handicap"],
                    "spread_source": tracked["market_anchors.spread_source"],
                    "total": tracked["market_anchors.total"],
                    "total_source": tracked["market_anchors.total_source"],
                    "home_win_probability_no_vig": tracked[
                        "market_anchors.home_win_probability_no_vig"
                    ],
                    "moneyline_source": tracked["market_anchors.moneyline_source"],
                },
                "missing_fields": sorted(key for key, value in tracked.items() if value is None),
            },
        ),
    )


def _string_values(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if isinstance(item, str) and item]
    if isinstance(value, str) and value:
        return [value]
    return []


def _public_model_feature_columns(columns: list[str]) -> list[str]:
    """Return public-safe feature metadata without identifier-like field names."""

    forbidden_exact = {"game_id"}
    return [
        column
        for column in columns
        if column not in forbidden_exact
        and not column.endswith("_id")
        and not column.endswith("_name")
    ]


def _count_values(value: Any) -> int | None:
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return None


def write_today_pick_card(
    data_dir: Path,
    *,
    season: int,
    now_utc: datetime | None = None,
    lookahead_hours: int = DEFAULT_LOOKAHEAD_HOURS,
    unlock_staking: bool = False,
    max_quote_age_hours: int = DEFAULT_MAX_QUOTE_AGE_HOURS,
    max_prediction_age_hours: int = DEFAULT_MAX_PREDICTION_AGE_HOURS,
) -> PickCardResult:
    result = build_today_pick_card(
        data_dir,
        season=season,
        now_utc=now_utc,
        lookahead_hours=lookahead_hours,
        unlock_staking=unlock_staking,
        max_quote_age_hours=max_quote_age_hours,
        max_prediction_age_hours=max_prediction_age_hours,
    )
    generated = str(result.payload["generated_at_utc"]).replace(":", "").replace("+0000", "Z")
    out_dir = data_dir / "picks" / datetime.now(UTC).date().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / f"today_card_{generated}.json"
    artifact.write_text(json.dumps(result.payload, indent=2, allow_nan=False), encoding="utf-8")
    return PickCardResult(payload=result.payload, artifact_path=artifact)


def _quote_for_prediction(
    observations: tuple[OddsObservation, ...],
    *,
    prediction: dict[str, Any],
    game: Any,
    config: CellConfig,
    now: datetime,
    max_quote_age_hours: int,
    research_line: float | None,
) -> TwoSidedConsensus | MarketQuoteUnavailable:
    """Production cards price the board's actual offer; research consensus is explicit."""
    board = prediction.get("board_quote")
    is_stats = prediction.get("projection_source") == STATS_SOURCE
    line = research_line
    if is_stats:
        if not isinstance(board, dict) or not isinstance(board.get("bookmaker"), str):
            return MarketQuoteUnavailable("board quote lacks per-market bookmaker provenance")
        primary, secondary = (
            _as_float(board.get("primary_price")),
            _as_float(board.get("secondary_price")),
        )
        if primary is None or secondary is None:
            return MarketQuoteUnavailable("board quote lacks a complete two-sided offer")
        try:
            board_time = datetime.fromisoformat(board["quote_asof_utc"])
        except (KeyError, TypeError, ValueError):
            return MarketQuoteUnavailable("board quote lacks a valid timestamp")
        if board_time.utcoffset() is None:
            return MarketQuoteUnavailable("board quote timestamp is not timezone-aware")
        line = _as_float(board.get("line"))
        if config.market != "moneyline" and line is None:
            return MarketQuoteUnavailable("board quote has no line for this market")
        observations = tuple(obs for obs in observations if obs.bookmaker == board["bookmaker"])
    common: dict[str, Any] = {
        "game_id": game.game_id,
        "segment": _SEGMENTS[config.segment],
        "market": _MARKETS[config.market],
        "home_team_id": game.home_team_id,
        "away_team_id": game.away_team_id,
        "as_of_utc": now,
        "kickoff_utc": game.scheduled_start_utc,
        "max_quote_age_hours": max_quote_age_hours,
    }
    cell_line = None if config.market == "moneyline" else line
    if not is_stats or not isinstance(board, dict):
        return consensus_for_cell(observations, line=cell_line, **common)
    cutoff = _board_built_cutoff(board, board_time)
    # The board's offer is the displayed book's newest snapshot at or before the build.
    at_build = tuple(obs for obs in observations if obs.provider_timestamp_utc <= cutoff)
    quote = consensus_for_cell(at_build, line=cell_line, **common)
    if isinstance(quote, MarketQuoteUnavailable):
        return quote  # truly missing, or stale beyond the freshness window
    if (
        quote.quote_asof_utc != board_time
        or quote.primary_price_american != primary
        or quote.secondary_price_american != secondary
    ):
        return MarketQuoteUnavailable(
            "board quote does not match the displayed book's snapshot at board build; rebuild board"
        )
    moved = _material_move_since_board(observations, quote, cutoff, cell_line, common)
    if moved is not None:
        return MarketQuoteUnavailable(moved)
    return replace(quote, method=BOARD_QUOTE_METHOD)


def _board_built_cutoff(board: dict[str, Any], board_time: datetime) -> datetime:
    """Board build time (falls back to the board quote time for older boards)."""
    raw = board.get("board_built_utc")
    try:
        built = datetime.fromisoformat(str(raw)) if raw else None
    except ValueError:
        built = None
    if built is None or built.utcoffset() is None:
        return board_time
    return max(built, board_time)


def _material_move_since_board(
    observations: tuple[OddsObservation, ...],
    board_quote: TwoSidedConsensus,
    cutoff: datetime,
    cell_line: float | None,
    common: dict[str, Any],
) -> str | None:
    """Reason when the book's newer snapshot moved the board offer materially, else None."""
    newer = tuple(obs for obs in observations if obs.provider_timestamp_utc > cutoff)
    if not newer:
        return None
    latest = consensus_for_cell(observations, line=cell_line, **common)
    if isinstance(latest, TwoSidedConsensus) and latest.quote_asof_utc > board_quote.quote_asof_utc:
        delta = abs(latest.p_primary - board_quote.p_primary)
        if delta > MATERIAL_NO_VIG_PROB_MOVE:
            return (
                f"newer bookmaker snapshot moved the price {delta * 100:.1f} pts no-vig "
                f"(> {MATERIAL_NO_VIG_PROB_MOVE * 100:.1f}); rebuild board"
            )
        return None
    if cell_line is None:
        return None  # moneyline: no newer complete two-sided snapshot to compare
    any_line = consensus_for_cell(observations, line=None, **common)
    if (
        isinstance(any_line, TwoSidedConsensus)
        and any_line.line is not None
        and any_line.quote_asof_utc > board_quote.quote_asof_utc
        and abs(any_line.line - cell_line) >= MATERIAL_LINE_MOVE_POINTS
    ):
        return (
            f"newer bookmaker snapshot moved the line {cell_line:g} -> {any_line.line:g}; "
            "rebuild board"
        )
    return None


def _build_pick_row(
    record: NflverseScheduleRecord,
    feature: dict[str, Any] | None,
    prediction: dict[str, Any] | None,
    observations: tuple[OddsObservation, ...],
    now: datetime,
    *,
    config: CellConfig,
    max_quote_age_hours: int,
    unlock_staking: bool,
) -> dict[str, Any]:
    game = record.game
    base: dict[str, Any] = {
        "game_id": game.game_id,
        "week": game.week,
        "kickoff_utc": game.scheduled_start_utc.isoformat(),
        "kickoff_central": central_label(game.scheduled_start_utc),
        "slate_date_central": central_slate_date(game.scheduled_start_utc).isoformat(),
        "away_team_id": game.away_team_id,
        "home_team_id": game.home_team_id,
        "segment": config.segment,
        "market": config.market,
        "target": config.target,
        "generated_at_utc": now.isoformat(),
    }

    # The retained Stack B feature row is display context only (feature_summary and the
    # schedule moneylines); no gate depends on it, so its absence never blocks a cell.
    feature = feature or {}
    if prediction is None:
        reason = f"missing prediction row for target={config.target}"
        if config.market in {"away_team_total", "home_team_total"}:
            reason += "; team-total model is not enabled in this artifact"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
        }

    model_quality = str(prediction.get("model_quality") or "")
    policy_block = _model_artifact_policy_block(prediction, target=config.target)
    if policy_block is not None:
        reason = policy_block.get("reason", "policy block")
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "model_quality": model_quality or None,
            "block_reasons": [reason],
            **policy_block,
        }
    if prediction.get("model_kind") == "regression":
        return _build_regression_pick_row(
            base,
            record=record,
            feature=feature,
            prediction=prediction,
            observations=observations,
            now=now,
            config=config,
            max_quote_age_hours=max_quote_age_hours,
            unlock_staking=unlock_staking,
            model_quality=model_quality,
        )

    p_home = _as_float(prediction.get("p_calibrated"))
    if p_home is None or not 0.0 < p_home < 1.0:
        reason = "missing or out-of-range calibrated probability"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
        }

    line_used = _as_float(prediction.get("line_used"))
    if config.market in {"spread", "total"} and line_used is None:
        reason = f"prediction has no line_used for {config.market}; cannot price the model"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
        }

    quote = _quote_for_prediction(
        observations,
        prediction=prediction,
        game=game,
        config=config,
        now=now,
        max_quote_age_hours=max_quote_age_hours,
        research_line=line_used,
    )
    if isinstance(quote, MarketQuoteUnavailable):
        reason = f"market baseline unavailable: {quote.reason}"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
            "line_used": line_used,
            "observed_lines": list(quote.observed_lines),
            "candidate_book_count": quote.candidate_book_count,
        }

    # FG moneyline: the board's market-relative slope (ADR_MODEL_FIXES_ROUND2). Slope 0 prices
    # the cell at the quote's no-vig (edge 0, side = where the stats probability sits against
    # the price, as ``board_sides``); the stats probability stays a labelled diagnostic.
    raw_slope = prediction.get("calibration_slope")
    slope: float | None = (
        float(raw_slope)
        if isinstance(raw_slope, (int, float)) and not isinstance(raw_slope, bool)
        else None
    )
    no_signal = slope is not None and not has_market_signal(slope)
    p_value = p_home
    projection_side: str | None = None
    # Projected winner from the stats-only win probability (derived from the predicted score);
    # an exact 0.5 has no winner ("push": the cell is a PASS).
    score_side = "home" if p_home > 0.5 else "away" if p_home < 0.5 else "push"
    if no_signal:
        p_value = quote.p_primary
        projection_side = score_side
    elif slope is not None:
        p_value = market_relative_prob(p_home, quote.p_primary, slope) or p_home
    row = _score_row(
        base,
        game=game,
        feature=feature,
        prediction=prediction,
        quote=quote,
        p_home=p_value,
        model_quality=model_quality,
        config=config,
        unlock_staking=unlock_staking,
        projection_side=projection_side,
        score_side=score_side,
    )
    if slope is not None:
        row["calibration_slope"] = slope
        row["stats_p_model_home"] = round(p_home, 6)
    if no_signal:
        raw = p_home if row["side"] == "home" else 1.0 - p_home
        row.update(
            value_signal_status=NO_SIGNAL_BEYOND_MARKET,
            value_signal_unavailable_reason=NO_SIGNAL_REASON,
            raw_normal_p_model_pick_diagnostic=round(raw, 6),
        )
    return row


def _calibrated_stats_signal(
    market: str, slope: float, mu: float, line: float, p_raw: float
) -> float:
    """The board's calibrated stats-only P(primary side | no push) for an FG regression cell.

    Spread/total: slope-only Platt on the points edge (``stats_joint_coefs`` CAL_COVER /
    CAL_OVER ``sd``), as ``board_preview`` prices it. Team totals: ``sigmoid(a * logit(p_raw))``
    on the analytic probability, as ``board_preview_segments.calibrated_signal`` does (the slope
    already includes the MC-to-analytic transfer factor).
    """
    if market == "spread":
        sd = float(stats_joint_coefs.CAL_COVER["sd"])
        return platt_side_prob(mu + line, {"a": slope, "b": 0.0, "sd": sd})
    if market == "total":
        sd = float(stats_joint_coefs.CAL_OVER["sd"])
        return platt_side_prob(mu - line, {"a": slope, "b": 0.0, "sd": sd})
    p = min(max(p_raw, 1e-4), 1 - 1e-4)
    return 1.0 / (1.0 + math.exp(-(slope * math.log(p / (1 - p)))))


def _build_regression_pick_row(
    base: dict[str, Any],
    *,
    record: NflverseScheduleRecord,
    feature: dict[str, Any],
    prediction: dict[str, Any],
    observations: tuple[OddsObservation, ...],
    now: datetime,
    config: CellConfig,
    max_quote_age_hours: int,
    unlock_staking: bool,
    model_quality: str,
) -> dict[str, Any]:
    """Price stats at the board's exact offer, or research at the modal two-sided line."""
    game = record.game
    if config.market not in {
        "spread",
        "total",
        "away_team_total",
        "home_team_total",
    }:
        reason = f"regression prediction cannot price a {config.market} cell"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
        }
    mu = _as_float(prediction.get("mu"))
    sigma = _as_float(prediction.get("sigma"))
    if mu is None or sigma is None or sigma <= 0.0:
        reason = "regression prediction is missing a finite mu/sigma"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
        }

    # A board projection must match its displayed line, book, prices and timestamp.
    quote = _quote_for_prediction(
        observations,
        prediction=prediction,
        game=game,
        config=config,
        now=now,
        max_quote_age_hours=max_quote_age_hours,
        research_line=None,
    )
    if isinstance(quote, MarketQuoteUnavailable):
        reason = f"market baseline unavailable: {quote.reason}"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
            "block_reasons": [reason],
            "model_quality": model_quality or None,
            "model_mu": mu,
            "model_sigma": sigma,
            "observed_lines": list(quote.observed_lines),
            "candidate_book_count": quote.candidate_book_count,
        }
    if quote.line is None:
        raise PickArtifactError(
            f"consensus for {config.segment}/{config.market} returned no line for a "
            "regression-priced cell"
        )

    if config.market == "spread":
        outcome = cover_probability(mu, sigma, quote.line)
    else:
        outcome = over_probability(mu, sigma, quote.line)
    # Live calibration slope 0 (ADR_CALIBRATION_SHRINK): the value probability is the
    # market's no-vig; the raw Normal stays a labelled diagnostic, never an edge.
    slope = prediction.get("calibration_slope")
    no_signal = isinstance(slope, (int, float)) and not has_market_signal(float(slope))
    projection_side: str | None = None
    # A positive live slope prices the cell exactly like the board: the calibrated stats
    # signal combined with the displayed book's no-vig on the log-odds scale. The raw Normal
    # is kept only as a labelled diagnostic, so card and board edges agree in sign and size.
    calibrated_p: float | None = None
    if isinstance(slope, (int, float)) and has_market_signal(float(slope)):
        calibrated_p = market_anchored_prob(
            _calibrated_stats_signal(
                config.market, float(slope), mu, quote.line, outcome.p_primary
            ),
            quote.p_primary,
        )
    # Side from the predicted score vs the line (the only side the cell may take).
    diff = mu + quote.line if config.market == "spread" else mu - quote.line
    if diff == 0:
        score_side = "push"  # projection on the line: no side (PASS)
    elif config.selection_mode == "home_away":
        score_side = "home" if diff > 0 else "away"
    else:
        score_side = "over" if diff > 0 else "under"
    if no_signal:
        projection_side = score_side

    priced = {
        **prediction,
        "line_used": quote.line,
        "close_line": prediction.get("close_line"),
    }
    row = _score_row(
        base,
        game=game,
        feature=feature,
        prediction=priced,
        quote=quote,
        p_home=(
            quote.p_primary
            if no_signal
            else calibrated_p
            if calibrated_p is not None
            else outcome.p_primary
        ),
        model_quality=model_quality,
        config=config,
        unlock_staking=unlock_staking,
        projection_side=projection_side,
        score_side=score_side,
    )
    if no_signal:
        raw = outcome.p_primary if row["side"] in {"home", "over"} else 1.0 - outcome.p_primary
        row.update(
            calibration_slope=float(slope) if slope is not None else None,
            value_signal_status=NO_SIGNAL_BEYOND_MARKET,
            value_signal_unavailable_reason=NO_SIGNAL_REASON,
            raw_normal_p_model_pick_diagnostic=round(raw, 6),
        )
    if calibrated_p is not None:
        raw = outcome.p_primary if row["side"] in {"home", "over"} else 1.0 - outcome.p_primary
        row.update(
            calibration_slope=float(slope) if isinstance(slope, (int, float)) else None,
            value_signal_status="CALIBRATED",
            probability_combination="market_logit_plus_calibrated_stats_signal",
            raw_normal_p_model_pick_diagnostic=round(raw, 6),
        )
    row["model_mu"] = round(mu, 4)
    row["model_sigma"] = round(sigma, 4)
    row["model_p_push"] = round(outcome.p_push, 6)
    row["model_probability_method"] = outcome.method
    row["line_source"] = (
        "board_displayed_quote"
        if quote.method == BOARD_QUOTE_METHOD
        else "market_modal_two_sided_line"
    )
    return row


def _format_pick_text(
    *,
    side: str,
    pick_team_id: str | None,
    line_used: float | None,
    market: str,
) -> str:
    """Generate human-readable pick text for dashboard rendering.

    Examples:
        - Spread: "KC -3.5", "LAC +3.5"
        - Total: "Over 47.5", "Under 47.5"
        - Moneyline: "KC ML"
        - Team total: "KC Over 24.5"

    Note:
        For spreads, line_used is always the HOME line. When picking the away team,
        the displayed line is negated (away_line = -home_line).
    """
    if market == "moneyline":
        return f"{pick_team_id} ML" if pick_team_id else "ML"

    if market in {"away_team_total", "home_team_total"}:
        direction = "Over" if side == "over" else "Under"
        team_prefix = f"{pick_team_id} " if pick_team_id else ""
        line_suffix = f" {line_used}" if line_used is not None else ""
        return f"{team_prefix}{direction}{line_suffix}".strip()

    if market == "total":
        direction = "Over" if side == "over" else "Under"
        line_suffix = f" {line_used}" if line_used is not None else ""
        return f"{direction}{line_suffix}".strip()

    # spread: line_used is the home line; negate for away picks
    if pick_team_id and line_used is not None:
        display_line = line_used if side == "home" else -line_used
        sign = "+" if display_line > 0 else ""
        return f"{pick_team_id} {sign}{display_line}"

    return f"{pick_team_id or side}"


def _score_row(
    base: dict[str, Any],
    *,
    game: Any,
    feature: dict[str, Any],
    prediction: dict[str, Any],
    quote: TwoSidedConsensus,
    p_home: float,
    model_quality: str,
    config: CellConfig,
    unlock_staking: bool,
    projection_side: str | None = None,
    score_side: str | None = None,
) -> dict[str, Any]:
    """``projection_side`` (with ``p_home`` equal to the market) marks a cell whose live
    calibration slope is 0: the value probability is the market's, the edge is 0 and the
    side shown is the projection's, never a value pick.

    ``score_side`` is the side the predicted score favours (projected winner, or projection
    vs line). When given, it is the only side the cell can take (owner rule 2026-12-08: a
    pick never contradicts the predicted score); its own edge decides BET/LEAN/PASS, so a
    projected winner priced past its win chance is a PASS, never the other side."""
    consensus_home = quote.p_primary
    consensus_away = quote.p_secondary
    p_other = 1.0 - p_home
    home_edge = p_home - consensus_home
    other_edge = p_other - consensus_away
    if projection_side is not None:
        home_edge = other_edge = 0.0
    # The predicted score's side wins over every other choice; a push names no side.
    forced = score_side or projection_side
    no_side = forced == "push"
    primary = forced in {"home", "over"} if forced and not no_side else home_edge >= other_edge

    if config.selection_mode == "home_away":
        side = "home" if primary else "away"
        pick_team = game.home_team_id if side == "home" else game.away_team_id
    else:
        side = "over" if primary else "under"
        pick_team = None

    p_pick = p_home if side in {"home", "over"} else p_other
    market_pick = consensus_home if side in {"home", "over"} else consensus_away
    edge = home_edge if side in {"home", "over"} else other_edge
    selected_price = (
        quote.primary_price_american if side in {"home", "over"} else quote.secondary_price_american
    )
    # Market-relative validation for regression is proven only by the pre-registered
    # forward closing-line-value gate (candidate_v4_forward_clv_gate). A model that only
    # beats a training-mean baseline (candidate_v2_ridgecv_market_anchor) has NOT proven
    # it beats the sportsbook, so it stays blocked. Classification clears Gate 1 directly.
    clv_validated = model_quality == CLV_CANDIDATE_QUALITY
    is_regression = prediction.get("model_kind") == "regression"
    decision = "PASS"
    reason = "edge below tracking threshold"
    if model_quality.endswith("_stub") or model_quality == "":
        decision = "DATA_QUALITY_BLOCK"
        reason = (
            "statistics projection requires its own validation after the QB identity correction"
            if prediction.get("projection_validation_status") == "REQUIRES_REVALIDATION"
            else "model quality is not promotable"
        )
    elif prediction.get("projection_validation_status") == STATS_DERIVED_STATUS:
        # Accuracy-validated stats derivation, unproven against the line. Owner decision
        # 2026-12-05 (tracking.live_mode): a full-game edge rated fire >= 2 (moneyline >= 3)
        # is a live pick, 1 unit paper stake; anything below stays PASS. Kill switch restores PASS.
        from gbsv_nfl.tracking import live_mode

        live_fire = fire(edge) if edge > 0 else None
        if (
            live_mode.enabled()
            and config.segment not in NO_SKILL_SEGMENTS
            and live_fire is not None
            and live_fire >= live_mode.min_live_rating(config.market)
        ):
            decision = "BET"
            reason = (
                f"live pick (owner decision {live_mode.OWNER_DECISION}): fire {live_fire}, "
                f"{live_mode.STAKE_UNITS:g} unit {live_mode.STAKE_TYPE} stake"
            )
        else:
            decision = "PASS"
            reason = STATS_DERIVED_REASON
    elif is_regression and not clv_validated and edge >= MIN_TRACKING_EDGE:
        decision = "DATA_QUALITY_BLOCK"
        reason = "regression model lacks market-relative validation; research lean disabled"
    elif edge >= MIN_TRACKING_EDGE:
        decision = "LEAN"
        reason = (
            "forward-CLV-validated model edge; staking policy remains PASS"
            if clv_validated
            else "positive model-vs-market edge; staking policy remains PASS"
        )

    if decision == "LEAN" and config.segment in NO_SKILL_SEGMENTS:
        decision = "PASS"
        reason = NO_SKILL_SEGMENT_REASON
    if no_side and decision in {"BET", "LEAN"}:
        decision = "PASS"
        reason = PROJECTION_PUSH_REASON

    line_used_value = _as_float(prediction.get("line_used"))
    pick_text = _format_pick_text(
        side=side,
        pick_team_id=pick_team,
        line_used=line_used_value,
        market=config.market,
    )

    # Dashboard expects block_reasons as an array; include for all decisions
    block_reasons = [reason] if decision == "DATA_QUALITY_BLOCK" else []

    from gbsv_nfl.tracking import live_mode as _live

    live_bet = decision == "BET" and _live.enabled()
    return {
        **base,
        "decision": decision,
        "reason": reason,
        "block_reasons": block_reasons,
        "stake_type": _live.STAKE_TYPE if live_bet else None,
        "stake_units": _live.STAKE_UNITS if live_bet else None,
        # The rating that admitted the pick, from the unrounded edge (logs never recompute it).
        "fire_rating": (fire(edge) if edge > 0 else None) if live_bet else None,
        "pick": pick_text,
        "pick_team_id": pick_team,
        "side": side,
        "p_model_pick": round(p_pick, 6),
        "p_model_home": round(p_home, 6) if config.selection_mode == "home_away" else None,
        "p_model_over": round(p_home, 6) if config.selection_mode == "over_under" else None,
        "p_market_pick_no_vig": round(market_pick, 6),
        "p_market_home_no_vig": (
            round(consensus_home, 6) if config.selection_mode == "home_away" else None
        ),
        "p_market_away_no_vig": (
            round(consensus_away, 6) if config.selection_mode == "home_away" else None
        ),
        "p_market_over_no_vig": (
            round(consensus_home, 6) if config.selection_mode == "over_under" else None
        ),
        "p_market_under_no_vig": (
            round(consensus_away, 6) if config.selection_mode == "over_under" else None
        ),
        "edge": round(edge, 6),
        "selected_price": selected_price,
        "selected_price_source": (
            "displayed_book_offer"
            if quote.method == BOARD_QUOTE_METHOD
            else "median_consensus_book_price_at_line_used"
        ),
        "selected_price_is_executable": quote.method == BOARD_QUOTE_METHOD,
        "selected_bookmaker": quote.books[0] if quote.method == BOARD_QUOTE_METHOD else None,
        # Consensus price on the primary side (home / over), whichever side is picked.
        "primary_price": quote.primary_price_american,
        "home_moneyline": _json_safe(feature.get("home_moneyline")),
        "away_moneyline": _json_safe(feature.get("away_moneyline")),
        "model_quality": model_quality,
        "model_feature_family": _json_safe(prediction.get("model_feature_family")),
        "model_feature_count": _json_safe(prediction.get("model_feature_count")),
        "market_probability_method": quote.method,
        "market_book_count": quote.book_count,
        "market_books": list(quote.books),
        "market_quote_asof_utc": quote.quote_asof_utc.isoformat(),
        # A moneyline has no line; the artifact's line_used there is a stale decimal
        # price from training time, so it is never published as a market line.
        "line_used": (
            None if config.market == "moneyline" else _json_safe(prediction.get("line_used"))
        ),
        "line_convention": _json_safe(prediction.get("line_convention")),
        "close_line": _json_safe(prediction.get("close_line")),
        "clv": _json_safe(prediction.get("clv")),
        "staking_policy": PASS_STAKING_POLICY,
    }


def _index_features(features: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    feature_by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(features):
        game_id = row.get("game_id")
        if not isinstance(game_id, str) or not game_id:
            raise PickArtifactError(f"features.json row {index} has no game_id")
        if game_id in feature_by_id:
            raise PickArtifactError(f"features.json has duplicate game_id={game_id}")
        feature_by_id[game_id] = row
    return feature_by_id


def _index_predictions(predictions: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    by_game_target: dict[str, dict[str, dict[str, Any]]] = {}
    for index, row in enumerate(predictions):
        game_id = row.get("game_id")
        target = row.get("target")
        if not isinstance(game_id, str) or not game_id:
            raise PickArtifactError(f"predictions.json row {index} has no game_id")
        if not isinstance(target, str) or target not in TARGET_TO_CELL:
            raise PickArtifactError(
                f"predictions.json row {index} (game_id={game_id}) has unknown target={target!r}"
            )
        targets = by_game_target.setdefault(game_id, {})
        if target in targets:
            raise PickArtifactError(
                f"predictions.json has duplicate rows for game_id={game_id} target={target}"
            )
        targets[target] = row
    return by_game_target


@dataclass(frozen=True)
class PipelineArtifacts:
    """Retained Stack B pipeline artifacts: optional provenance, never a projection.

    ``status`` is ``"LOADED"`` or the reason the artifacts were ignored. Missing, stale,
    future-dated, wrong-season or malformed artifacts never fail the card: every
    projection comes from the published board.
    """

    status: str
    directory: Path | None = None
    feature_by_id: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    prediction_by_game_target: dict[str, dict[str, dict[str, Any]]] = dataclass_field(
        default_factory=dict
    )
    manifest_validated: bool = False
    model_quality: dict[str, Any] = dataclass_field(default_factory=dict)
    manifest: dict[str, Any] = dataclass_field(default_factory=dict)


def _run_id(artifacts: PipelineArtifacts, board: dict[str, Any]) -> str:
    if artifacts.directory is not None:
        return f"pipeline-{artifacts.directory.name}"
    board_run = board.get("run_id")
    return f"board-{board_run}" if isinstance(board_run, str) and board_run else "board-unavailable"


def _load_latest_pipeline_artifacts(
    data_dir: Path,
    *,
    expected_season: int,
    now_utc: datetime,
    max_prediction_age_hours: int,
) -> PipelineArtifacts:
    pipeline_root = data_dir / "pipeline"
    if not pipeline_root.is_dir():
        return PipelineArtifacts(status="IGNORED: pipeline artifact root missing")
    try:
        date_dirs = sorted(
            path
            for path in pipeline_root.iterdir()
            if path.is_dir() and (path / "predictions.json").is_file()
        )
    except OSError as error:
        return PipelineArtifacts(status=f"IGNORED: pipeline artifact root unreadable: {error}")
    if not date_dirs:
        return PipelineArtifacts(status="IGNORED: no pipeline artifact directories found")
    latest = date_dirs[-1]
    try:
        return _read_pipeline_artifacts(
            latest,
            expected_season=expected_season,
            now_utc=now_utc,
            max_prediction_age_hours=max_prediction_age_hours,
        )
    except (PickArtifactError, OSError, ValueError) as error:
        logger.warning("Ignoring pipeline artifacts in %s: %s", latest, error)
        return PipelineArtifacts(status=f"IGNORED: {error}")


def _read_pipeline_artifacts(
    latest: Path,
    *,
    expected_season: int,
    now_utc: datetime,
    max_prediction_age_hours: int,
) -> PipelineArtifacts:
    manifest_path = latest / "pipeline_run.json"
    if not manifest_path.is_file():
        # Without the completion manifest the artifacts' age cannot be validated.
        raise PickArtifactError("pipeline_run.json missing; artifact age cannot be validated")
    manifest_validated = True
    manifest: dict[str, Any] = _load_object_json(manifest_path)
    if manifest_validated:
        manifest_season = manifest.get("season")
        if manifest_season != expected_season:
            raise PickArtifactError(
                f"pipeline artifact season mismatch: {manifest_season!r} != {expected_season}"
            )
        completed_raw = manifest.get("run_completed_utc")
        if not isinstance(completed_raw, str):
            raise PickArtifactError("pipeline_run.json has no run_completed_utc")
        try:
            completed = datetime.fromisoformat(completed_raw.replace("Z", "+00:00"))
        except ValueError as error:
            raise PickArtifactError("pipeline_run.json run_completed_utc is invalid") from error
        if completed.utcoffset() is None:
            raise PickArtifactError("pipeline_run.json run_completed_utc must be timezone-aware")
        completed = completed.astimezone(UTC)
        if completed > now_utc:
            raise PickArtifactError("pipeline artifact completion timestamp is in the future")
        if now_utc - completed > timedelta(hours=max_prediction_age_hours):
            raise PickArtifactError(
                f"pipeline artifact is older than {max_prediction_age_hours} hours"
            )
    features = _load_list_json(latest / "features.json")
    predictions = _load_list_json(latest / "predictions.json")
    model_quality_path = latest / "model_quality.json"
    model_quality = _load_object_json(model_quality_path) if model_quality_path.is_file() else {}
    for index, row in enumerate(predictions):
        # Provenance fields the diagnostics hash or compare must be scalar strings.
        for key in ("model_variant", "model_feature_family", "model_quality"):
            value = row.get(key)
            if value is not None and not isinstance(value, str):
                raise PickArtifactError(
                    f"predictions.json row {index} has a non-string {key}: {type(value).__name__}"
                )
    return PipelineArtifacts(
        status="LOADED",
        directory=latest,
        feature_by_id=_index_features(features),
        prediction_by_game_target=_index_predictions(predictions),
        manifest_validated=manifest_validated,
        model_quality=model_quality,
        manifest=manifest,
    )


def _load_object_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"artifact missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PickArtifactError(f"artifact must be a JSON object: {path}")
    return payload


def _load_list_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"artifact missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise PickArtifactError(f"artifact must be a JSON list: {path}")
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise PickArtifactError(f"artifact row {index} is not an object: {path}")
    return payload


def _count_reasons(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("reason"))
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


# Ordered substring -> plain-English translations for block reasons. First match wins.
_PLAIN_REASONS: tuple[tuple[str, str], ...] = (
    ("market baseline unavailable", "No fresh sportsbook price before kickoff to compare against."),
    (
        "lacks market-relative validation",
        "Model is calibrated but has not proven an edge over the sportsbook, so no pick.",
    ),
    ("is not promotable", "Model is not accurate enough to bet this market yet."),
    ("missing prediction row", "No model prediction is available for this market."),
    ("missing feature row", "Missing input data for this game."),
    ("cannot price", "Not enough price data to evaluate this market."),
)


def _plain_reason(reason: str | None) -> str:
    text = str(reason or "").strip()
    if not text:
        return "No pick."
    lowered = text.lower()
    for needle, friendly in _PLAIN_REASONS:
        if needle in lowered:
            return friendly
    return text


def _cell_projection_text(
    *,
    market: str,
    kind: str | None,
    mu: float | None,
    prob: float | None,
    line: float | None,
    away_team: str,
    home_team: str,
    price: int | float | None = None,
) -> str | None:
    """Plain-English description of the engine's own projection for one market."""
    line_text = "no market line" if line is None else f"market line {line:g}"
    if market == "moneyline":
        if prob is None:
            return None
        price_text = "no market price" if price is None else f"market price {int(price):+d}"
        return f"{home_team} win probability {prob * 100:.0f}% ({price_text})"
    if mu is None:
        return None
    if market == "spread":
        side = home_team if mu >= 0 else away_team
        return f"projected margin {abs(mu):.1f} toward {side} ({line_text})"
    if market == "total":
        return f"projected total {mu:.1f} points ({line_text})"
    if market == "away_team_total":
        return f"projected {away_team} points {mu:.1f} ({line_text})"
    if market == "home_team_total":
        return f"projected {home_team} points {mu:.1f} ({line_text})"
    return None


def _unvalidated_status() -> str:
    from gbsv_nfl.tracking import live_mode

    return "LIVE" if live_mode.enabled() else "RESEARCH_ONLY"


def _model_projection(model_diagnostics: dict[str, Any]) -> dict[str, Any]:
    """A plain-English view of what the prediction engine actually projected.

    Additive and read-only. Surfaces the engine's own per-market projections (already
    computed in ``model_diagnostics``) so they are visible even when a market is not an
    actionable bet. A projection is labelled ACTIONABLE only when the model passed the
    pre-registered forward closing-line-value gate; otherwise it is RESEARCH_ONLY.
    """
    games: list[dict[str, Any]] = []
    validated_total = 0
    for game in model_diagnostics.get("games", []):
        away = str(game.get("away_team_id"))
        home = str(game.get("home_team_id"))
        projections: list[dict[str, Any]] = []
        cell_models: dict[tuple[str, str], dict[str, Any]] = {}
        for cell in game.get("cells", []):
            model = cell.get("model", {})
            seg = str(cell.get("segment"))
            mkt = str(cell.get("market"))
            cell_models[(seg, mkt)] = model
            if not model.get("available"):
                projections.append(
                    {
                        "segment": seg,
                        "market": mkt,
                        "available": False,
                        "status": "UNAVAILABLE",
                        "projection": None,
                        "note": str(model.get("reason") or "projection unavailable"),
                    }
                )
                continue
            quality = model.get("quality")
            validated = quality == CLV_CANDIDATE_QUALITY
            validated_total += int(validated)
            # Show the same live line the card is priced at (quote_context), not the
            # training-time artifact line; a moneyline shows its live price, never a line.
            quote_ctx = cell.get("quote_context") or {}
            live = bool(quote_ctx.get("available"))
            if mkt == "moneyline":
                shown_line = None
                # The text states the HOME win probability, so show the home price, not
                # the picked side's (an away pick showed +121 next to "CHI win 46%").
                shown_price = quote_ctx.get("primary_price") if live else None
            else:
                shown_line = _as_float(quote_ctx.get("line")) if live else None
                if shown_line is None:
                    shown_line = _as_float(model.get("artifact_line"))
                shown_price = None
            text = _cell_projection_text(
                market=mkt,
                kind=model.get("kind"),
                mu=_as_float(model.get("mu")),
                prob=_as_float(model.get("p_calibrated_at_artifact_line")),
                line=shown_line,
                away_team=away,
                home_team=home,
                price=_as_float(shown_price),
            )
            projections.append(
                {
                    "segment": seg,
                    "market": mkt,
                    "available": True,
                    "status": "ACTIONABLE" if validated else _unvalidated_status(),
                    "projection": text,
                    "model_probability": _as_float(model.get("p_calibrated_at_artifact_line")),
                    "model_value": _as_float(model.get("mu")),
                    "market_line": shown_line,
                    "market_price": _as_float(shown_price),
                    "validated_vs_closing_line": validated,
                }
            )

        segment_scores: list[dict[str, Any]] = []
        for seg in ("1Q", "1H", "FG"):
            home_tt_mu = _as_float(cell_models.get((seg, "home_team_total"), {}).get("mu"))
            away_tt_mu = _as_float(cell_models.get((seg, "away_team_total"), {}).get("mu"))
            tot_mu = _as_float(cell_models.get((seg, "total"), {}).get("mu"))
            spread_mu = _as_float(cell_models.get((seg, "spread"), {}).get("mu"))
            ml_p = _as_float(
                cell_models.get((seg, "moneyline"), {}).get("p_calibrated_at_artifact_line")
            )
            implied_tot = (
                home_tt_mu + away_tt_mu
                if home_tt_mu is not None and away_tt_mu is not None
                else None
            )
            implied_spd = (
                home_tt_mu - away_tt_mu
                if home_tt_mu is not None and away_tt_mu is not None
                else None
            )
            segment_scores.append(
                {
                    "segment": seg,
                    "projected_home_score": home_tt_mu,
                    "projected_away_score": away_tt_mu,
                    "implied_total": implied_tot,
                    "direct_total_projection": tot_mu,
                    "implied_margin": implied_spd,
                    "direct_spread_projection": spread_mu,
                    "home_win_probability": ml_p,
                }
            )

        games.append(
            {
                "matchup": f"{away} @ {home}",
                "kickoff_central": game.get("kickoff_central"),
                "projections": projections,
                "segment_scores": segment_scores,
            }
        )

    game_count = len(games)
    from gbsv_nfl.tracking import live_mode

    if live_mode.enabled():
        headline = (
            f"The prediction engine ran and projected all 15 markets on {game_count} "
            "game(s). Full-game fires rated 2+ (moneyline 3+) are live picks "
            "(1 unit paper stake)."
        )
        rule = (
            "Live picks (owner decision 2026-12-05): full-game fires rated 2+ (moneyline 3+) "
            "are official picks. Validation against the sportsbook closing line is tracked on "
            "every settled pick; a market that loses to the close is pulled automatically."
        )
    else:
        headline = (
            f"The prediction engine ran and projected all 15 markets on {game_count} "
            f"game(s). {validated_total} market(s) are validated as actionable; the rest are "
            "research-only projections."
        )
        rule = (
            "A projection becomes an actionable pick only after the model has beaten the "
            "sportsbook closing line over >=200 games (forward closing-line-value gate). "
            "Research-only projections are the engine's honest estimate but have not "
            "proven an edge over the market."
        )
    return {
        "headline": headline,
        "validated_actionable_count": validated_total,
        "validation_rule": rule,
        "games": games,
    }


def _human_summary(
    *,
    game_rows: list[dict[str, Any]],
    candidate_records: list[NflverseScheduleRecord],
    official_bets: list[dict[str, Any]],
    tracking_leans: list[dict[str, Any]],
    observations: tuple[OddsObservation, ...],
    max_quote_age_hours: int,
) -> dict[str, Any]:
    """A deterministic, plain-English view of the card for non-technical readers.

    Purely additive: it summarizes the same decisions already present in ``games``
    and never changes, hides, or overrides any raw field or decision.
    """
    rows_by_game: dict[str, list[dict[str, Any]]] = {}
    for row in game_rows:
        rows_by_game.setdefault(str(row.get("game_id")), []).append(row)

    games: list[dict[str, Any]] = []
    for record in candidate_records:
        game = record.game
        rows = rows_by_game.get(game.game_id, [])
        bet = sum(1 for r in rows if r.get("decision") == "BET")
        lean = sum(1 for r in rows if r.get("decision") == "LEAN")
        blocked = sum(1 for r in rows if r.get("decision") == "DATA_QUALITY_BLOCK")
        if bet:
            status = f"{bet} official bet(s)"
        elif lean:
            status = f"No bets. {lean} tracking lean(s) only"
        else:
            status = f"No pick — all {len(rows) or 15} markets blocked"
        top_reason = None
        if not bet and not lean:
            reasons = [
                str(r.get("reason")) for r in rows if r.get("decision") == "DATA_QUALITY_BLOCK"
            ]
            if reasons:
                top_reason = _plain_reason(max(set(reasons), key=reasons.count))
        games.append(
            {
                "matchup": f"{game.away_team_id} @ {game.home_team_id}",
                "kickoff_central": central_label(game.scheduled_start_utc),
                "status": status,
                "blocked_markets": blocked,
                "lean_markets": lean,
                "bet_markets": bet,
                "why": top_reason,
            }
        )

    game_count = len(candidate_records)
    if official_bets:
        headline = f"{len(official_bets)} official bet(s) today."
    elif tracking_leans:
        headline = (
            f"No official bets. {len(tracking_leans)} tracking lean(s) "
            f"across {game_count} game(s) — informational only."
        )
    elif game_count == 0:
        headline = "No games in the window."
    else:
        headline = (
            f"No bets today. {game_count} game(s) checked; every market is blocked "
            "because the model has no proven edge or no fresh price is available."
        )

    if observations:
        odds_status = "FRESH"
        odds_message = (
            f"{len(observations)} sportsbook price(s) captured within the last "
            f"{max_quote_age_hours}h."
        )
    else:
        odds_status = "NO_FRESH_ODDS"
        odds_message = (
            f"No sportsbook prices captured within the last {max_quote_age_hours}h — "
            "odds are stale, so no market comparison is possible."
        )

    return {
        "headline": headline,
        "action": "NO_BET" if not official_bets else "BET_AVAILABLE",
        "odds_freshness": {
            "status": odds_status,
            "message": odds_message,
            "fresh_quote_count": len(observations),
            "window_hours": max_quote_age_hours,
        },
        "games": games,
    }


def _as_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _as_non_negative_int(value: Any) -> int | None:
    parsed = _as_float(value)
    if parsed is None or parsed < 0 or not parsed.is_integer():
        return None
    return int(parsed)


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


def _log_safe(value: Any) -> str:
    """A feed-sourced value made safe for a single log line (no control characters)."""
    return "".join(ch if ch.isprintable() else " " for ch in str(value))


def live_pick_entries(card: dict[str, Any]) -> list[dict[str, Any]]:
    """The card's official picks as plain log/telemetry fields (rating as admitted)."""
    out = []
    for bet in card.get("official_bets") or []:
        if not isinstance(bet, dict):
            continue
        edge = _as_float(bet.get("edge"))
        rating = bet.get("fire_rating")
        if not isinstance(rating, int):
            rating = fire(edge) if edge is not None and edge > 0 else None
        away, home = bet.get("away_team_id"), bet.get("home_team_id")
        out.append(
            {
                "matchup": _log_safe(f"{away}@{home}") if away and home else None,
                "game_id": _log_safe(bet.get("game_id")),
                "segment": _log_safe(bet.get("segment")),
                "market": _log_safe(bet.get("market")),
                "pick": _log_safe(bet.get("pick")),
                "fire": rating,
                "edge": edge if edge is None else round(edge, 4),
                "stake_units": bet.get("stake_units"),
                "stake_type": _log_safe(bet.get("stake_type")),
            }
        )
    return out


def live_pick_summary(card: dict[str, Any]) -> str:
    """One compact log line of the card's official picks (live mode: paper picks).

    ``LIVE_PICKS: count=N picks=AWAY@HOME segment market "pick" fire=F edge=E; ...`` (the
    game id when the teams are missing) so the
    day's live picks are visible in App Insights without reading the card blob. Every
    feed-sourced value has its control characters removed (one line per summary).
    """
    entries = live_pick_entries(card)
    parts = [
        f'{e["matchup"] or e["game_id"]} {e["segment"]} {e["market"]} "{e["pick"]}" '
        f"fire={e['fire'] if e['fire'] is not None else 'na'} edge={e['edge']} "
        f"stake={e['stake_units']}u {e['stake_type']}"
        for e in entries
    ]
    return f"LIVE_PICKS: count={len(entries)} picks={'; '.join(parts) or 'none'}"
