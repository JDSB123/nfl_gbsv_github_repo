"""One projection source for the pick card: the board's stats-only predicted scores.

The pick card used to price the market-input baseline family (``predictions.json``:
ridge market-anchor regressions + ``context_market_injury_h2h_v6`` classifiers). Those
targets are fit independently, use market lines as inputs, and disagreed with the board's
``stats_ensemble_v5_joint`` predicted score in 24/32 games on 2026-10-18 (see
``docs/audits/reconciliation_2026-10-18.md``).

This module overlays every card target with the board's published scores so the board
and card show one predicted score per game. Market lines are only used downstream for
pricing, edge and CLV. Artifact provenance is retained, but its promotion evidence
cannot validate a different score model. Corrected stats projections remain research
outputs until their own validation is available. A game the board has not projected
gets no projection rather than falling back to the market family.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.models import stats_joint_coefs
from gbsv_nfl.pipeline.board_preview_segments import _sigmas, calibration_slope
from gbsv_nfl.pipeline.board_pricing import FG_SIGMA_MARGIN, FG_SIGMA_TOTAL, fg_moneyline_slope

STATS_FAMILY = "stats_ensemble_v5_joint"
STATS_SOURCE = "board_stats_ensemble"
STATS_UNVALIDATED_QUALITY = "stats_identity_revalidation_stub"
STATS_VALIDATION_REASON = (
    "Statistics projection requires validation after the QB identity correction; "
    "market-input artifact promotion evidence does not validate this model."
)
# Targets whose stats-only derivation passed the 2026-10-22 walk-forward backtest
# (scripts/research/stub_targets_20261022; docs/audits/STUB_TARGETS_2026-10-22.md):
# tuned on 2018-2022 folds, 2023-2025 not worse than the current derivation and better
# than the base rate / training mean, 2026 holdout better than naive. The derivation is
# the card's existing one (FG: platt_margin_2018_2022 on the stats margin; 1H/1Q: the
# board's segment score distribution). Accuracy is validated; skill versus the line is
# NOT (FG win prob loses to the no-vig close on 2023-2025), so these rows publish the
# probability and edge as research and never become leans or stakes.
# over_1q is absent: its 2026 holdout was worse than the training mean.
#
# 2026-10-23 revalidation after the QB identity correction
# (scripts/research/stats_reval_20261023; docs/audits/STATS_REVALIDATION_2026-10-23.md):
# walk-forward from 2015, tuned on 2018-2022, frozen on <= 2022, judged on 2023-2025 (not
# worse than naive or than the tuning period) and the 2026 holdout (beats naive) on winner
# %, MAE, discrete NLL, Brier and calibration. Passed: FG spread/total/away team total;
# 1H total, 1H home/away team totals; 1Q home team total. Failed (stay
# stats_identity_revalidation_stub): FG home team total (2026 MAE worse than the training
# mean), 1H and 1Q spread (2026 winner % not above always-home), 1Q total. The FG
# spread/total probabilities lose to the closing line (Brier 0.262/0.256 vs 0.25), so
# these rows are research only: probability and edge shown, never a lean or a stake.
STATS_DERIVED_QUALITY = "stats_derived_validated_v1"
STATS_DERIVED_STATUS = "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
STATS_REVALIDATED_20261023 = frozenset(
    {
        "home_cover",
        "over",
        "away_team_total",
        "over_1h",
        "home_team_total_1h",
        "away_team_total_1h",
        "home_team_total_1q",
    }
)
REVALIDATION_ARTIFACT = Path(__file__).with_name("stats_revalidation.json")


def revalidated_targets(path: Path = REVALIDATION_ARTIFACT) -> frozenset[str]:
    """Targets the latest revalidation artifact passed (same protocol and gate as
    2026-10-23, rerun with the grown 2026 holdout). Fails closed: a missing or malformed
    artifact, or a target without a passing gate entry, validates nothing."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        gate = doc["gate"]
        return frozenset(
            t
            for t in doc["passed"]
            if isinstance(t, str)
            and isinstance(gate.get(t), dict)
            and gate[t].get("passed") is True
        )
    except Exception:
        return frozenset()


# 2026-11-19 revalidation (scripts/research/stats_reval_20261119; docs/audits/
# STATS_REVALIDATION_2026-11-19.md): 2026 holdout weeks 1-10 (150 games). Adds
# home_team_total, home_cover_1h, home_cover_1q; over_1q still fails.
STATS_REVALIDATED_ARTIFACT = revalidated_targets()
STATS_DERIVED_TARGETS = (
    frozenset({"home_win", "fg_home_win", "home_win_1h", "home_win_1q", "away_team_total_1q"})
    | STATS_REVALIDATED_20261023
    | STATS_REVALIDATED_ARTIFACT
)
STATS_DERIVED_REASON = (
    "stats-derived probability validated for accuracy (walk-forward 2018-2022, holdouts "
    "2023-2025 and 2026); not proven against the line, research only"
)
# Stub targets that failed the 2026-10-23 revalidation (listed for the card/report).
STATS_REVALIDATION_FAILED_20261023 = frozenset(
    {"home_team_total", "home_cover_1h", "home_cover_1q", "over_1q"}
)
# Compatibility name for the card's stats provenance; it never grants promotion.
STATS_QUALITY = STATS_UNVALIDATED_QUALITY
ML_FROM_SCORE = "normal_cdf_of_predicted_margin"
ML_FROM_BOARD = "board_calibrated_home_win_prob"

# target -> (segment, market)
_TARGETS: dict[str, tuple[str, str]] = {
    "home_cover_1q": ("1Q", "spread"),
    "over_1q": ("1Q", "total"),
    "home_win_1q": ("1Q", "moneyline"),
    "away_team_total_1q": ("1Q", "away_team_total"),
    "home_team_total_1q": ("1Q", "home_team_total"),
    "home_cover_1h": ("1H", "spread"),
    "over_1h": ("1H", "total"),
    "home_win_1h": ("1H", "moneyline"),
    "away_team_total_1h": ("1H", "away_team_total"),
    "home_team_total_1h": ("1H", "home_team_total"),
    "home_cover": ("FG", "spread"),
    "over": ("FG", "total"),
    "home_win": ("FG", "moneyline"),
    "fg_home_win": ("FG", "moneyline"),
    "away_team_total": ("FG", "away_team_total"),
    "home_team_total": ("FG", "home_team_total"),
}


def _f(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def load_published_board_with_error(data_dir: Path) -> tuple[dict[str, Any], str | None]:
    """Published board (local copy, else the blob the board run writes) and the load error.

    Returns ``({}, reason)`` when the board is missing, unreadable or not a JSON object, so
    callers fail closed and can still report why.
    """
    try:
        path = Path(data_dir) / "predictions" / "latest.json"
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
        else:
            from gbsv_nfl.storage.blob_sync import open_container

            container = open_container()
            raw = container.download_blob("predictions/latest.json") if container else None
            if not raw:
                return {}, "no published board (predictions/latest.json)"
            loaded = json.loads(raw)
    except Exception as error:  # an unreadable board is no board; callers fail closed
        return {}, f"published board unreadable: {type(error).__name__}: {error}"
    if not isinstance(loaded, dict):
        return {}, "published board is not a JSON object"
    return loaded, None


def load_published_board(data_dir: Path) -> dict[str, Any]:
    """Published board; {} if unavailable (see ``load_published_board_with_error``)."""
    return load_published_board_with_error(data_dir)[0]


def board_identity(board: Any) -> dict[str, str | None]:
    """The fields that identify one published board: ``run_id``, ``generated_at_utc`` and
    ``board_sha256`` exactly as published (None when absent). Readiness and the card both
    publish it, so a response can show that both read the same board."""

    def text(key: str) -> str | None:
        value = board.get(key) if isinstance(board, dict) else None
        return value if isinstance(value, str) and value else None

    return {
        "run_id": text("run_id"),
        "generated_at_utc": text("generated_at_utc"),
        "board_sha256": text("board_sha256"),
    }


@dataclass(frozen=True, slots=True)
class BoardSnapshot:
    """One read of the published board.

    A request (or one snapshot-timer run) loads the board once and passes this snapshot
    to readiness and to every card build, so a board refresh in between cannot make
    readiness certify one board while the card serves another. Consumers treat
    ``board`` as read-only.
    """

    board: dict[str, Any]
    load_error: str | None = None

    @property
    def identity(self) -> dict[str, str | None]:
        return board_identity(self.board)


def load_board_snapshot(data_dir: Path) -> BoardSnapshot:
    """Read the published board once (see ``load_published_board_with_error``)."""
    board, error = load_published_board_with_error(data_dir)
    return BoardSnapshot(board=board, load_error=error)


BOARD_SNAPSHOT_MISMATCH = "BOARD_SNAPSHOT_MISMATCH"
BOARD_IDENTITY_REQUIRED_KEYS = ("run_id", "generated_at_utc")


def board_snapshot_mismatch(readiness_evidence: Any, card_payload: Any) -> str | None:
    """Why a READY claim is unsafe because readiness and the card read different boards.

    Compares readiness ``evidence.board.identity`` with the card's
    ``source_artifacts.board_identity``. Fails closed: a side that does not publish the
    identity it used counts as a mismatch. None when both name the same board.
    """

    def identity(container: Any, *path: str) -> dict[str, Any] | None:
        node = container
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        return node if isinstance(node, dict) else None

    certified = identity(readiness_evidence, "board", "identity")
    served = identity(card_payload, "source_artifacts", "board_identity")
    if certified is None or served is None:
        missing = "readiness" if certified is None else "pick card"
        return f"{BOARD_SNAPSHOT_MISMATCH}: {missing} did not publish the board identity it used"
    # Every published board carries run_id and generated_at_utc (pipeline/board.py), so an
    # identity without both cannot name one board: two empty or timestamp-only identities
    # would otherwise compare equal for different projections. board_sha256 stays optional.
    for side, ident in (("readiness", certified), ("pick card", served)):
        incomplete = [
            key
            for key in BOARD_IDENTITY_REQUIRED_KEYS
            if not (isinstance(ident.get(key), str) and ident.get(key))
        ]
        if incomplete:
            return (
                f"{BOARD_SNAPSHOT_MISMATCH}: {side} board identity is incomplete "
                f"(missing {', '.join(incomplete)})"
            )
    if certified != served:
        return (
            f"{BOARD_SNAPSHOT_MISMATCH}: readiness certified board "
            f"run_id={certified.get('run_id')!r} "
            f"generated_at_utc={certified.get('generated_at_utc')!r} but the pick card was "
            f"built from board run_id={served.get('run_id')!r} "
            f"generated_at_utc={served.get('generated_at_utc')!r}"
        )
    return None


STATS_BOARD_PREFIX = "stats_"


def board_validity_problem(
    board: dict[str, Any], now: datetime, max_age_hours: int
) -> str | None:
    """Why this board must not be served (None when it may be): no or invalid
    ``generated_at_utc``, generated in the future or more than ``max_age_hours`` ago, or a
    primary output that is not a stats model. Shared by readiness and the pick card."""
    if not board:
        return "published prediction board is unavailable"
    raw = board.get("generated_at_utc")
    generated: datetime | None = None
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            generated = parsed.astimezone(UTC) if parsed.utcoffset() is not None else None
        except ValueError:
            generated = None
    if generated is None:
        return "published board has no valid generated_at_utc"
    if generated > now:
        return "published board generated_at_utc is in the future"
    if now - generated > timedelta(hours=max_age_hours):
        return f"published board is older than {max_age_hours} hours"
    primary = board.get("primary_output")
    if not (isinstance(primary, str) and primary.startswith(STATS_BOARD_PREFIX)):
        return f"published board primary output is not a stats model: {primary!r}"
    return None


# Line convention of the board quote each market is priced against (``board_line``):
# spreads are the home handicap, totals and team totals are the posted number.
LINE_CONVENTION: dict[str, str | None] = {
    "spread": "home_handicap",
    "total": "total",
    "home_team_total": "team_total",
    "away_team_total": "team_total",
    "moneyline": None,
}


def board_previews(board: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """game_id -> preview; malformed ``games`` content is skipped, never raised."""
    out: dict[str, dict[str, Any]] = {}
    games = board.get("games") if isinstance(board, dict) else None
    for g in games if isinstance(games, list) else []:
        if not isinstance(g, dict) or not isinstance(g.get("game"), dict):
            continue
        gid = g["game"].get("game_id")
        if isinstance(gid, str) and isinstance(g.get("preview"), dict):
            out[gid] = g["preview"]
    return out


def board_predictions(board: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """game_id -> the board's stats ``prediction`` object; malformed content is skipped."""
    out: dict[str, dict[str, Any]] = {}
    games = board.get("games") if isinstance(board, dict) else None
    for g in games if isinstance(games, list) else []:
        if not isinstance(g, dict) or not isinstance(g.get("game"), dict):
            continue
        gid = g["game"].get("game_id")
        if isinstance(gid, str) and isinstance(g.get("prediction"), dict):
            out[gid] = g["prediction"]
    return out


JOINT_FEATURES_SOURCE = "board_components_joint_features"


def board_joint_features(board: dict[str, Any], game_id: str) -> dict[str, Any]:
    """The board's own joint-model inputs for one game (``prediction.components.joint``).

    These are the pre-event values the served projection was computed from. Only
    string-named finite numbers are published; anything else is counted in
    ``dropped_feature_count``. A game whose projection is not certified market-input
    free publishes none, matching the card, which serves no cell for it. Never raises:
    a missing or malformed block is ``available: False`` with the reason.
    """
    try:
        prediction = board_predictions(board).get(game_id)
        if prediction is None:
            return {"available": False, "reason": "board has no prediction for this game"}
        components = prediction.get("components")
        joint = components.get("joint") if isinstance(components, dict) else None
        if not isinstance(joint, dict):
            return {"available": False, "reason": "board prediction has no joint component"}
        raw = joint.get("features")
        if not isinstance(raw, dict) or not raw:
            return {"available": False, "reason": "board joint component has no feature block"}
        if prediction.get("market_inputs_used") is not False:
            return {
                "available": False,
                "reason": "board projection is not certified market-input free",
            }
        features: dict[str, float] = {}
        for name, value in raw.items():
            number = _f(value)
            if isinstance(name, str) and name and number is not None:
                features[name] = number
        if not features:
            return {"available": False, "reason": "board joint feature block has no numeric values"}
        model_id = joint.get("model_id")
        return {
            "available": True,
            "model_id": model_id if isinstance(model_id, str) else None,
            "prediction_model_id": (
                prediction.get("model_id") if isinstance(prediction.get("model_id"), str) else None
            ),
            "market_inputs_used": False,
            "feature_count": len(features),
            "dropped_feature_count": len(raw) - len(features),
            "features": dict(sorted(features.items())),
        }
    except Exception as error:  # diagnostics only: never fail the card
        return {
            "available": False,
            "reason": f"board joint feature block unreadable: {type(error).__name__}",
        }


def segment_row(preview: dict[str, Any], segment: str) -> dict[str, Any]:
    if segment == "FG":
        return preview
    seg = (preview.get("segments") or {}).get(segment)
    return seg if isinstance(seg, dict) else {}


_LINE_KEYS = {
    "spread": "market_home_spread",
    "total": "market_total",
    "home_team_total": "home_team_total_line",
    "away_team_total": "away_team_total_line",
}


def board_line(preview: dict[str, Any], segment: str, market: str) -> float | None:
    """The exact quote the board summary shows for this cell (None for moneyline/unquoted)."""
    key = _LINE_KEYS.get(market)
    return None if key is None else _f(segment_row(preview, segment).get(key))


def board_quote(
    preview: dict[str, Any], segment: str, market: str, board_built_utc: Any = None
) -> dict[str, Any]:
    """The displayed book, prices and timestamp for this specific market.

    The old generic ``market_bookmaker`` combined spread/total and cannot establish
    which book supplied a particular offer. Missing per-market provenance remains
    unavailable until the board is rebuilt; it is never inferred from another cell.
    """
    row = segment_row(preview, segment)
    if market.endswith("team_total"):
        prefix = market
        primary, secondary = f"{prefix}_over_price", f"{prefix}_under_price"
    else:
        prefix = {"spread": "market_spread", "total": "market_total", "moneyline": "market_ml"}[
            market
        ]
        primary, secondary = {
            "spread": ("market_home_spread_price", "market_away_spread_price"),
            "total": ("market_over_price", "market_under_price"),
            "moneyline": ("market_home_ml", "market_away_ml"),
        }[market]
    return {
        "bookmaker": row.get(f"{prefix}_bookmaker"),
        "quote_asof_utc": row.get(f"{prefix}_quote_asof_utc"),
        "line": board_line(preview, segment, market),
        "primary_price": _f(row.get(primary)),
        "secondary_price": _f(row.get(secondary)),
        # Board build time: the card matches this offer against the book's newest
        # snapshot at or before the build, not against captures that landed later.
        "board_built_utc": board_built_utc if isinstance(board_built_utc, str) else None,
    }


def has_stats_source(preview: dict[str, Any], segment: str) -> bool:
    """A segment is servable only when the board projected it from the stats model.

    1H/1Q scores are derived from the full-game projection, so the game's (FG) model
    must be a stats model as well as the segment's own model; a stats-labelled segment
    under a market-anchored game projection is not a stats source.
    """
    row = segment_row(preview, segment)
    if _f(row.get("predicted_home_score")) is None or _f(row.get("predicted_away_score")) is None:
        return False
    game_model = preview.get("model_id")
    if not (isinstance(game_model, str) and game_model.startswith("stats_")):
        return False
    model_id = row.get("model_id") or game_model
    return isinstance(model_id, str) and model_id.startswith("stats_")


def stats_projection(preview: dict[str, Any], segment: str, market: str) -> dict[str, Any] | None:
    """mu/sigma (regression) or p (moneyline) for one cell from the board's predicted score."""
    row = segment_row(preview, segment)
    h, a = _f(row.get("predicted_home_score")), _f(row.get("predicted_away_score"))
    if h is None or a is None:
        return None
    sig = _sigmas(segment.lower())
    margin_sd = FG_SIGMA_MARGIN if segment == "FG" else sig["margin"]
    total_sd = FG_SIGMA_TOTAL if segment == "FG" else sig["total"]
    if market == "moneyline":
        # FG uses the board's stats-only calibrated prob; never a market-informed one.
        board_p = (
            _f(preview.get("home_win_prob"))
            if segment == "FG" and preview.get("market_inputs_used") is not True
            else None
        )
        ml_slope = live_calibration_slope(segment, market)
        extra = {} if ml_slope is None else {"calibration_slope": ml_slope}
        if board_p is not None:
            # FG: exactly the board's calibrated win probability (one number per game).
            return {
                "model_kind": "classification",
                "p_calibrated": min(max(board_p, 1e-4), 1 - 1e-4),
                "mu": None,
                "sigma": None,
                "probability_method": ML_FROM_BOARD,
                **extra,
            }
        # Derived from the predicted score only (never a market-blended probability).
        p = 0.5 * (1.0 + math.erf((h - a) / (margin_sd * math.sqrt(2.0))))
        p = min(max(round(p, 6), 1e-4), 1 - 1e-4)
        return {
            "model_kind": "classification",
            "p_calibrated": p,
            "mu": None,
            "sigma": None,
            "probability_method": ML_FROM_SCORE,
            **extra,
        }
    mu, sd = {
        "spread": (h - a, margin_sd),
        "total": (h + a, total_sd),
        "home_team_total": (h, sig["team"]),
        "away_team_total": (a, sig["team"]),
    }[market]
    out: dict[str, Any] = {
        "model_kind": "regression",
        "mu": round(mu, 4),
        "sigma": round(sd, 4),
        "p_calibrated": None,  # never carry the market family's probability forward
    }
    slope = live_calibration_slope(segment, market)
    if slope is not None:
        out["calibration_slope"] = slope
    return out


def live_calibration_slope(segment: str, market: str) -> float | None:
    """The board's live calibration slope for an FG cell (None elsewhere).

    0 means the board's value probability is the market's (ADR_CALIBRATION_SHRINK; FG
    moneyline: ADR_MODEL_FIXES_ROUND2); the card then prices the cell at the market too, so
    board and card show no edge.
    """
    if segment != "FG":
        return None
    if market == "spread":
        return float(stats_joint_coefs.CAL_COVER["a"])
    if market == "total":
        return float(stats_joint_coefs.CAL_OVER["a"])
    if market in {"home_team_total", "away_team_total"}:
        return calibration_slope("fg", market)
    if market == "moneyline":
        # Market-relative slope of the FG moneyline value (ADR_MODEL_FIXES_ROUND2; 0 = market).
        return fg_moneyline_slope()
    return None



def board_servable_game_count(board: dict[str, Any]) -> int:
    """Games whose full-game projection the card can serve (stats model, certified
    market-input free). Readiness coverage is measured against this, not a fixed count."""
    return sum(
        1
        for preview in board_previews(board).values()
        if has_stats_source(preview, "FG") and preview.get("market_inputs_used") is False
    )


def board_target_rows(board: dict[str, Any], targets: Any) -> list[dict[str, Any]]:
    """One row per (game, target) the card would serve from this board.

    ``model_quality`` is the target's model-level label (``stats_projection_gate`` with
    no per-game QB/weather block): per-game integrity blocks stay per-cell on the card
    and never mark a whole target as unvalidated.
    """
    rows: list[dict[str, Any]] = []
    for game_id, preview in board_previews(board).items():
        # Only servable games (stats FG projection, certified market-input free) count,
        # the same set ``board_servable_game_count`` measures coverage against; so a
        # target's distinct-game count equals full coverage of the servable games.
        if not (
            has_stats_source(preview, "FG") and preview.get("market_inputs_used") is False
        ):
            continue
        for target, (segment, market) in _TARGETS.items():
            if target not in targets:
                continue
            if not has_stats_source(preview, segment):
                continue
            if stats_projection(preview, segment, market) is None:
                continue
            if preview.get("market_inputs_used") is not False:
                continue  # the card's policy gate blocks it, so it is not servable
            gate = stats_projection_gate(target, qb_blocked=False, weather_blocked=False)
            rows.append(
                {"game_id": game_id, "target": target, "model_quality": gate["model_quality"]}
            )
    return rows

def stats_projection_gate(
    target: str, *, qb_blocked: bool, weather_blocked: bool
) -> dict[str, Any]:
    """Quality and validation status the pick-card overlay assigns to one target.

    This is the only implementation of that assignment. ``overlay_stats_predictions``
    and fire-rating eligibility both call it.
    """
    if qb_blocked:
        return {
            "model_quality": "qb_integrity_unresolved_stub",
            "model_quality_blockers": [
                "QB_DATA_QUALITY_BLOCK: unavailable starter or conflicting QB evidence"
            ],
            "projection_validation_status": "QB_AVAILABILITY_UNRESOLVED",
        }
    if weather_blocked:
        return {
            "model_quality": "weather_input_unavailable_stub",
            "model_quality_blockers": [
                "WEATHER_DATA_QUALITY_BLOCK: outdoor forecast missing or incomplete"
            ],
            "projection_validation_status": "WEATHER_INPUT_UNAVAILABLE",
        }
    if target in STATS_DERIVED_TARGETS:
        return {
            "model_quality": STATS_DERIVED_QUALITY,
            "model_quality_blockers": [STATS_DERIVED_REASON],
            "projection_validation_status": STATS_DERIVED_STATUS,
        }
    return {
        "model_quality": STATS_UNVALIDATED_QUALITY,
        "model_quality_blockers": [STATS_VALIDATION_REASON],
        "projection_validation_status": "REQUIRES_REVALIDATION",
    }


def overlay_stats_predictions(
    prediction_by_game_target: dict[str, dict[str, dict[str, Any]]],
    board: dict[str, Any],
    game_ids: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Replace every card projection with the board's stats-only score (never the market family).

    The board is the only source. A retained prediction-artifact row (Stack B), when one
    exists for the game and target, contributes provenance only (``artifact_*`` fields);
    without one the cell is still served from the board. A game the board did not project
    gets no rows, so the card's "missing prediction row" gate applies.
    """
    previews = board_previews(board)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for gid in game_ids:
        artifact = prediction_by_game_target.get(gid, {})
        preview = previews.get(gid)
        targets: dict[str, dict[str, Any]] = {}
        for target, (segment, market) in _TARGETS.items():
            if preview is None:
                continue  # no board projection for this game -> none
            artifact_row = artifact.get(target)
            base = artifact_row if artifact_row is not None else {"game_id": gid, "target": target}
            if not has_stats_source(preview, segment):
                continue  # no stats score source -> unavailable on the card
            proj = stats_projection(preview, segment, market)
            if proj is None:
                continue
            qb_blocked = preview.get("qb_integrity_status") == "BLOCKED"
            weather_blocked = preview.get("weather_integrity_status") == "BLOCKED"
            gate = stats_projection_gate(
                target, qb_blocked=qb_blocked, weather_blocked=weather_blocked
            )
            targets[target] = {
                **base,
                **proj,
                "p_raw": proj.get("p_calibrated"),
                # Same quote as the board summary for this run; never the artifact's line.
                "line_used": board_line(preview, segment, market),
                "line_convention": LINE_CONVENTION[market],
                "artifact_row_available": artifact_row is not None,
                "board_quote": board_quote(preview, segment, market, board.get("generated_at_utc")),
                "artifact_line_used": base.get("line_used"),
                "model_feature_family": STATS_FAMILY,
                "projection_source": STATS_SOURCE,
                "board_model_id": preview.get("model_id"),
                "artifact_feature_family": base.get("model_feature_family"),
                "artifact_model_quality": base.get("model_quality"),
                "artifact_model_quality_blockers": base.get("model_quality_blockers"),
                "model_quality": gate["model_quality"],
                "model_quality_blockers": gate["model_quality_blockers"],
                "projection_validation_status": gate["projection_validation_status"],
                # Passed through unchanged: only an explicit False passes the card's gate.
                "market_inputs_used": preview.get("market_inputs_used"),
                # Stack B CLV/closing-line values never describe this projection.
                "clv": None,
                "clv_unavailable_reason": "board projection: CLV is tracked in the bet ledger",
                "close_line": None,
                "artifact_clv": base.get("clv"),
                "artifact_close_line": base.get("close_line"),
            }
            if segment != "FG":  # same score + label the board shows for this segment
                row = segment_row(preview, segment)
                targets[target].update(
                    board_segment_model_id=row.get("model_id"),
                    score_label=row.get("score_label"),
                    score_validation_status=row.get("score_validation_status"),
                    predicted_home_score=row.get("predicted_home_score"),
                    predicted_away_score=row.get("predicted_away_score"),
                )
        out[gid] = targets
    return out
