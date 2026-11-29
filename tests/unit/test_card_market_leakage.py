"""The card never serves market-anchor identity, market-blended ML, or unsourced 1Q rows."""

from __future__ import annotations

import math
from typing import Any

from gbsv_nfl.evaluation.stats_card_source import (
    STATS_QUALITY,
    has_stats_source,
    overlay_stats_predictions,
    stats_projection,
)
from gbsv_nfl.models.stats_ensemble import market_inputs_used

PREVIEW: dict[str, Any] = {
    "model_id": "stats_ensemble_v5_joint",
    "predicted_home_score": 28.0,
    "predicted_away_score": 21.0,
    "home_win_prob": 0.99,  # deliberately inconsistent: only stats-only board probs are used
    "market_inputs_used": False,
    "segments": {
        "1H": {
            "model_id": "stats_segment_mc_v1",
            "predicted_home_score": 14.0,
            "predicted_away_score": 10.5,
        },
        "1Q": {"model_id": None, "predicted_home_score": None, "predicted_away_score": None},
    },
}
BOARD = {"games": [{"game": {"game_id": "g1"}, "preview": PREVIEW}]}


def test_all_artifact_quality_labels_are_isolated_from_stats_validation() -> None:
    artifact: dict[str, Any] = {
        "g1": {
            "home_cover": {
                "model_kind": "regression",
                "line_used": -7.5,
                "model_quality": "candidate_v2_ridgecv_market_anchor",
            },
            "home_win": {"model_kind": "classification", "model_quality": "walk_forward_x"},
        }
    }
    card = overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]
    # home_cover passed the 2026-10-23 revalidation: validated accuracy, never promotable.
    assert card["home_cover"]["model_quality"] == "stats_derived_validated_v1"
    assert STATS_QUALITY.endswith("_stub")
    assert card["home_cover"]["artifact_model_quality"] == "candidate_v2_ridgecv_market_anchor"
    assert card["home_cover"]["market_inputs_used"] is False
    # home_win passed the stats-derivation backtest: validated accuracy, never promotable.
    assert card["home_win"]["model_quality"] == "stats_derived_validated_v1"
    assert card["home_win"]["projection_validation_status"] == (
        "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
    )
    assert card["home_win"]["artifact_model_quality"] == "walk_forward_x"
    assert card["home_cover"]["projection_validation_status"] == (
        "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
    )
    assert not card["home_cover"]["model_quality"].endswith("_stub")
    for row in card.values():
        assert row["model_quality"] != "walk_forward_x"
        assert row["model_quality_blockers"]


def test_1q_spread_unavailable_without_stats_source() -> None:
    assert not has_stats_source(PREVIEW, "1Q")
    assert has_stats_source(PREVIEW, "1H")
    artifact: dict[str, Any] = {
        "g1": {"home_cover_1q": {"model_kind": "regression", "line_used": -3.0}}
    }
    assert "home_cover_1q" not in overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]


def test_finite_scores_from_a_non_stats_model_cannot_supply_card_projection() -> None:
    preview = {**PREVIEW, "model_id": "ridgecv_market_anchor_v2_pit"}
    assert not has_stats_source(preview, "FG")
    board = {"games": [{"game": {"game_id": "g1"}, "preview": preview}]}
    artifact = {"g1": {"home_cover": {"model_kind": "regression"}}}
    assert overlay_stats_predictions(artifact, board, ["g1"]) == {"g1": {}}


def test_fg_ml_is_the_board_calibrated_prob_when_stats_only() -> None:
    ml = stats_projection(PREVIEW, "FG", "moneyline")
    assert ml is not None
    assert ml["p_calibrated"] == 0.99  # identical to the board (one FG number per game)


def test_ml_falls_back_to_predicted_score_when_board_used_market_inputs() -> None:
    preview = {**PREVIEW, "market_inputs_used": True}
    ml = stats_projection(preview, "FG", "moneyline")
    assert ml is not None
    assert ml["p_calibrated"] < 0.9  # market-informed board prob must not leak
    sp = stats_projection(preview, "FG", "spread")
    assert sp is not None
    expected = 0.5 * (1 + math.erf(sp["mu"] / (sp["sigma"] * math.sqrt(2))))
    assert math.isclose(ml["p_calibrated"], expected, abs_tol=1e-5)


def test_market_inputs_used_is_computed_from_inputs() -> None:
    assert market_inputs_used({"epa_d": 0.1, "elo": 3.0}) is False
    assert market_inputs_used({"epa_d": 0.1, "market_spread": -3.0}) is True
    assert market_inputs_used({"total_line_close": 44.5}) is True


def test_board_serves_cells_without_any_stack_b_artifact_row() -> None:
    card = overlay_stats_predictions({}, BOARD, ["g1"])["g1"]
    # FG and 1H are projected by stats models; 1Q has no stats score -> no rows.
    assert {"home_cover", "over", "home_win", "home_cover_1h", "over_1h"} <= set(card)
    assert not any(target.endswith("_1q") for target in card)
    for target, row in card.items():
        assert row["artifact_row_available"] is False
        assert row["projection_source"] == "board_stats_ensemble"
        assert row["market_inputs_used"] is False
        assert row["target"] == target and row["game_id"] == "g1"
        assert row.get("artifact_model_quality") is None
    assert card["home_cover"]["line_convention"] == "home_handicap"
    assert card["over"]["line_convention"] == "total"
    assert card["home_team_total"]["line_convention"] == "team_total"
    assert card["home_win"]["line_convention"] is None


def test_artifact_row_is_provenance_only() -> None:
    artifact = {
        "g1": {
            "home_cover": {
                "model_kind": "regression",
                "mu": 99.0,
                "line_used": 9.5,
                "line_convention": "nflverse_home_margin",
            }
        }
    }
    row = overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]["home_cover"]
    assert row["artifact_row_available"] is True
    assert row["mu"] == 7.0  # the board's 28-21, never the artifact's 99
    assert row["artifact_line_used"] == 9.5
    assert row["line_convention"] == "home_handicap"


def test_segment_needs_a_stats_game_projection_too() -> None:
    # A stats-labelled 1H row under a market-anchored game projection is not a stats source.
    preview = {**PREVIEW, "model_id": "ridgecv_market_anchor_v2_pit"}
    assert not has_stats_source(preview, "1H")
    no_game_model = {k: v for k, v in PREVIEW.items() if k != "model_id"}
    assert not has_stats_source(no_game_model, "1H")
    assert has_stats_source(PREVIEW, "1H")


def test_board_rows_are_gated_on_the_board_input_policy() -> None:
    from gbsv_nfl.evaluation.picks import _model_artifact_policy_block

    row = overlay_stats_predictions({}, BOARD, ["g1"])["g1"]["home_cover"]
    assert _model_artifact_policy_block(row, target="home_cover") is None
    leaky = {**row, "market_inputs_used": True}
    block = _model_artifact_policy_block(leaky, target="home_cover")
    assert block is not None and "market-input free" in block["reason"]
    unknown = {**row, "market_inputs_used": None}
    assert _model_artifact_policy_block(unknown, target="home_cover") is not None
    assert _model_artifact_policy_block(row, target=None) is not None


def test_board_target_rows_use_model_level_quality() -> None:
    from gbsv_nfl.evaluation.stats_card_source import board_target_rows

    blocked = {**PREVIEW, "qb_integrity_status": "BLOCKED"}
    board = {"games": [{"game": {"game_id": "g1"}, "preview": blocked}]}
    rows = {r["target"]: r for r in board_target_rows(board, {"home_cover", "home_cover_1q"})}
    assert set(rows) == {"home_cover"}  # 1Q has no stats score; unlisted targets excluded
    # A per-game QB block stays per-cell on the card; the target is still validated.
    assert rows["home_cover"]["model_quality"] == "stats_derived_validated_v1"


def test_uncertified_board_projection_is_never_servable() -> None:
    from gbsv_nfl.evaluation.picks import _model_artifact_policy_block
    from gbsv_nfl.evaluation.stats_card_source import board_target_rows

    for flag in ("absent", None, "false", True):
        preview = {k: v for k, v in PREVIEW.items() if k != "market_inputs_used"}
        if flag != "absent":
            preview["market_inputs_used"] = flag
        board = {"games": [{"game": {"game_id": "g1"}, "preview": preview}]}
        row = overlay_stats_predictions({}, board, ["g1"])["g1"]["home_cover"]
        assert row["market_inputs_used"] is (None if flag == "absent" else flag)
        assert _model_artifact_policy_block(row, target="home_cover") is not None
        assert board_target_rows(board, {"home_cover"}) == []


def test_artifact_clv_is_provenance_only() -> None:
    artifact = {"g1": {"home_cover": {"clv": 0.4, "close_line": -3.5}}}
    row = overlay_stats_predictions(artifact, BOARD, ["g1"])["g1"]["home_cover"]
    assert row["clv"] is None and row["close_line"] is None
    assert row["artifact_clv"] == 0.4 and row["artifact_close_line"] == -3.5


def test_malformed_board_content_is_skipped_not_raised() -> None:
    from gbsv_nfl.evaluation.stats_card_source import board_previews, board_target_rows

    for board in (
        {"games": "x"},
        {"games": [None, 7, {"game": "x"}, {"game": {"game_id": 1}, "preview": {}}]},
        {"games": [{"game": {"game_id": "g1"}, "preview": "x"}]},
    ):
        assert board_previews(board) == {}
        assert board_target_rows(board, {"home_cover"}) == []


def test_board_validity_problem() -> None:
    from datetime import UTC, datetime, timedelta

    from gbsv_nfl.evaluation.stats_card_source import board_validity_problem

    now = datetime(2026, 11, 29, tzinfo=UTC)
    good = {"primary_output": "stats_ensemble_v5_joint", "generated_at_utc": now.isoformat()}
    assert board_validity_problem(good, now, 24) is None
    cases = {
        "unavailable": {},
        "no valid generated_at_utc": {**good, "generated_at_utc": "2026-11-29T00:00:00"},
        "in the future": {**good, "generated_at_utc": (now + timedelta(seconds=1)).isoformat()},
        "older than 24 hours": {
            **good,
            "generated_at_utc": (now - timedelta(hours=25)).isoformat(),
        },
        "not a stats model": {**good, "primary_output": "ridgecv_market_anchor"},
    }
    for expected, board in cases.items():
        problem = board_validity_problem(board, now, 24)
        assert problem is not None and expected in problem


def test_board_preview_publishes_the_model_input_certification() -> None:
    from gbsv_nfl.pipeline.board_preview import build_game_preview

    game = {"game_id": "g1", "home_team_id": "H", "away_team_id": "A"}
    pred = {
        "model_id": "stats_ensemble_v5_joint",
        "market_inputs_used": False,
        "ensemble": {"home_points": 24.0, "away_points": 20.0},
    }
    assert build_game_preview(game, [], pred)["market_inputs_used"] is False
    unstated = {k: v for k, v in pred.items() if k != "market_inputs_used"}
    assert build_game_preview(game, [], unstated)["market_inputs_used"] is None
