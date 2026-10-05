"""Research pick-card generation from validated local artifacts.

Design rules (no silent failures, assumptions, or fallbacks):

* Candidate games come only from the requested lookahead window. If the window is
  empty the card says so explicitly; it never widens the window on its own.
* Market baseline probabilities come only from two-sided sportsbook quotes found in the
  observation store. Classification predictions are priced at the model's ``line_used``;
  regression predictions (``mu``/``sigma``) are priced at the line quoted two-sided by the
  most books, and that line is reported. There is no 50/50 prior and no single-side
  implied probability. Cells without a usable two-sided quote are emitted as
  ``DATA_QUALITY_BLOCK`` with the precise reason.
* Malformed artifacts raise; they are not filtered away.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.canonical.clock import central_label, central_slate_date
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import GameStatus, OddsObservation
from gbsv_nfl.evaluation.market_quotes import (
    MarketQuoteUnavailable,
    TwoSidedConsensus,
    consensus_for_cell,
)
from gbsv_nfl.models.feature_policy import unverified_pre_event_feature_columns
from gbsv_nfl.models.normal_outcome import cover_probability, over_probability
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord, NflverseSchedules
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

MIN_TRACKING_EDGE = 0.03
DEFAULT_LOOKAHEAD_HOURS = 120
DEFAULT_MAX_QUOTE_AGE_HOURS = 8
DEFAULT_MAX_PREDICTION_AGE_HOURS = 168
MAX_CANDIDATE_GAMES = 16
PASS_STAKING_POLICY = "PASS"
FG_ML_TARGET = "home_win"
FG_ML_LEGACY_TARGET = "home_win_fg"

_SEGMENTS = {"1Q": Segment.FIRST_QUARTER, "1H": Segment.FIRST_HALF, "FG": Segment.FULL_GAME}
_MARKETS = {
    "spread": Market.SPREAD,
    "total": Market.TOTAL,
    "moneyline": Market.MONEYLINE,
    "away_team_total": Market.AWAY_TEAM_TOTAL,
    "home_team_total": Market.HOME_TEAM_TOTAL,
}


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
) -> PickCardResult:
    if lookahead_hours <= 0:
        raise ValueError("lookahead_hours must be positive")
    if max_quote_age_hours <= 0:
        raise ValueError("max_quote_age_hours must be positive")
    if max_prediction_age_hours <= 0:
        raise ValueError("max_prediction_age_hours must be positive")
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    features, predictions, artifact_dir, manifest_validated = _load_latest_pipeline_artifacts(
        data_dir,
        expected_season=season,
        now_utc=now,
        max_prediction_age_hours=max_prediction_age_hours,
    )
    feature_by_id = _index_features(features)
    prediction_by_game_target = _index_predictions(predictions)
    schedule = NflverseSchedules(RawObjectStore(data_dir)).fetch(season)
    candidate_records, window_note = _candidate_records(schedule.records, now, lookahead_hours)

    quote_window_start = now - timedelta(hours=max_quote_age_hours)
    store = ObservationStore(data_dir)
    if observations is None:
        observations = store.between_utc(quote_window_start, now)

    game_rows, tracking_leans, official_bets, blocked_rows = _evaluate_candidates(
        candidate_records,
        feature_by_id,
        prediction_by_game_target,
        observations,
        now,
        max_quote_age_hours=max_quote_age_hours,
        unlock_staking=unlock_staking,
    )

    tracking_leans.sort(key=lambda row: float(row.get("edge") or 0.0), reverse=True)
    official_bets.sort(key=lambda row: float(row.get("edge") or 0.0), reverse=True)
    staking_policy = PASS_STAKING_POLICY
    picks = tracking_leans[:10]
    model_families = sorted(
        {
            str(row["model_feature_family"])
            for row in predictions
            if isinstance(row.get("model_feature_family"), str)
        }
    )
    payload = _json_safe(
        {
            "schema_version": "nfl-pick-card-v2",
            "generated_at_utc": now.isoformat(),
            "date": central_slate_date(now).isoformat(),
            "run_id": f"pipeline-{artifact_dir.name}",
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
            "games": game_rows,
            "source_artifacts": {
                "pipeline_dir": str(artifact_dir),
                "features": str(artifact_dir / "features.json"),
                "predictions": str(artifact_dir / "predictions.json"),
                "observations": str(store.path),
                "pipeline_manifest_validated": manifest_validated,
            },
            "policy_notes": (
                "Research card only. A configuration flag cannot bypass CLV promotion, "
                "book-completeness, sizing, exposure, and kill-switch evidence."
            ),
        }
    )
    return PickCardResult(payload=payload)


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

    if feature is None:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "missing feature row for game",
        }
    if prediction is None:
        reason = f"missing prediction row for target={config.target}"
        if config.market in {"away_team_total", "home_team_total"}:
            reason += "; team-total model is not enabled in this artifact"
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": reason,
        }

    model_quality = str(prediction.get("model_quality") or "")
    unsafe_columns = unverified_pre_event_feature_columns(prediction.get("model_feature_columns"))
    if unsafe_columns:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "prediction uses model features without verified pre-event availability",
            "model_quality": model_quality or None,
            "blocked_model_feature_columns": list(unsafe_columns),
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
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "missing or out-of-range calibrated probability",
            "model_quality": model_quality or None,
        }

    line_used = _as_float(prediction.get("line_used"))
    if config.market in {"spread", "total"} and line_used is None:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": f"prediction has no line_used for {config.market}; cannot price the model",
            "model_quality": model_quality or None,
        }

    quote = consensus_for_cell(
        observations,
        game_id=game.game_id,
        segment=_SEGMENTS[config.segment],
        market=_MARKETS[config.market],
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
        as_of_utc=now,
        kickoff_utc=game.scheduled_start_utc,
        max_quote_age_hours=max_quote_age_hours,
        line=None if config.market == "moneyline" else line_used,
    )
    if isinstance(quote, MarketQuoteUnavailable):
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": f"market baseline unavailable: {quote.reason}",
            "model_quality": model_quality or None,
            "line_used": line_used,
            "observed_lines": list(quote.observed_lines),
            "candidate_book_count": quote.candidate_book_count,
        }

    return _score_row(
        base,
        game=game,
        feature=feature,
        prediction=prediction,
        quote=quote,
        p_home=p_home,
        model_quality=model_quality,
        config=config,
        unlock_staking=unlock_staking,
    )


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
    """Price a ``mu``/``sigma`` outcome model at the market's modal two-sided line."""
    game = record.game
    if config.market not in {
        "spread",
        "total",
        "away_team_total",
        "home_team_total",
    }:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": f"regression prediction cannot price a {config.market} cell",
            "model_quality": model_quality or None,
        }
    mu = _as_float(prediction.get("mu"))
    sigma = _as_float(prediction.get("sigma"))
    if mu is None or sigma is None or sigma <= 0.0:
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": "regression prediction is missing a finite mu/sigma",
            "model_quality": model_quality or None,
        }

    quote = consensus_for_cell(
        observations,
        game_id=game.game_id,
        segment=_SEGMENTS[config.segment],
        market=_MARKETS[config.market],
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
        as_of_utc=now,
        kickoff_utc=game.scheduled_start_utc,
        max_quote_age_hours=max_quote_age_hours,
        line=None,
    )
    if isinstance(quote, MarketQuoteUnavailable):
        return {
            **base,
            "decision": "DATA_QUALITY_BLOCK",
            "reason": f"market baseline unavailable: {quote.reason}",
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
        p_home=outcome.p_primary,
        model_quality=model_quality,
        config=config,
        unlock_staking=unlock_staking,
    )
    row["model_mu"] = round(mu, 4)
    row["model_sigma"] = round(sigma, 4)
    row["model_p_push"] = round(outcome.p_push, 6)
    row["model_probability_method"] = outcome.method
    row["line_source"] = "market_modal_two_sided_line"
    return row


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
) -> dict[str, Any]:
    consensus_home = quote.p_primary
    consensus_away = quote.p_secondary
    p_other = 1.0 - p_home
    home_edge = p_home - consensus_home
    other_edge = p_other - consensus_away

    if config.selection_mode == "home_away":
        side = "home" if home_edge >= other_edge else "away"
        pick_team = game.home_team_id if side == "home" else game.away_team_id
    else:
        side = "over" if home_edge >= other_edge else "under"
        pick_team = None

    p_pick = p_home if side in {"home", "over"} else p_other
    market_pick = consensus_home if side in {"home", "over"} else consensus_away
    edge = home_edge if side in {"home", "over"} else other_edge
    selected_price = (
        quote.primary_price_american
        if side in {"home", "over"}
        else quote.secondary_price_american
    )
    decision = "PASS"
    reason = "edge below tracking threshold"
    if model_quality.endswith("_stub") or model_quality == "":
        decision = "DATA_QUALITY_BLOCK"
        reason = "model quality is not promotable"
    elif prediction.get("model_kind") == "regression" and edge >= MIN_TRACKING_EDGE:
        decision = "DATA_QUALITY_BLOCK"
        reason = (
            "regression model lacks market-relative validation; "
            "research lean disabled"
        )
    elif edge >= MIN_TRACKING_EDGE:
        decision = "LEAN"
        reason = "positive model-vs-market edge; staking policy remains PASS"

    return {
        **base,
        "decision": decision,
        "reason": reason,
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
        "selected_price_source": "median_consensus_book_price_at_line_used",
        "home_moneyline": _json_safe(feature.get("home_moneyline")),
        "away_moneyline": _json_safe(feature.get("away_moneyline")),
        "model_quality": model_quality,
        "model_feature_family": _json_safe(prediction.get("model_feature_family")),
        "model_feature_count": _json_safe(prediction.get("model_feature_count")),
        "market_probability_method": quote.method,
        "market_book_count": quote.book_count,
        "market_books": list(quote.books),
        "market_quote_asof_utc": quote.quote_asof_utc.isoformat(),
        "line_used": _json_safe(prediction.get("line_used")),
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


def _load_latest_pipeline_artifacts(
    data_dir: Path,
    *,
    expected_season: int,
    now_utc: datetime,
    max_prediction_age_hours: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path, bool]:
    pipeline_root = data_dir / "pipeline"
    if not pipeline_root.is_dir():
        raise FileNotFoundError(f"pipeline artifact root missing: {pipeline_root}")
    date_dirs = sorted(path for path in pipeline_root.iterdir() if path.is_dir())
    if not date_dirs:
        raise FileNotFoundError("no pipeline artifact directories found")
    latest = date_dirs[-1]
    manifest_path = latest / "pipeline_run.json"
    manifest_validated = manifest_path.is_file()
    if manifest_validated:
        manifest = _load_object_json(manifest_path)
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
    return features, predictions, latest, manifest_validated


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
