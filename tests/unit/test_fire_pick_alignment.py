"""Fire ratings use the same overlay gates as the pick path.

A stats-derived unproven-vs-market edge stays fire 1. A market the overlay does
not mark unproven, stub, 1H/1Q, or integrity-blocked can still reach fire 5.
Research fire is that same raw-edge bucket before the gate.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.stats_card_source import STATS_DERIVED_STATUS, has_stats_source
from gbsv_nfl.pipeline.board_preview import build_game_preview
from gbsv_nfl.pipeline.board_preview_segments import (
    attach_dashboard_preview,
    build_preview_segments,
    flat_segment_preview,
)
from gbsv_nfl.pipeline.board_pricing import fire
from gbsv_nfl.pipeline.fire_eligibility import is_fire_eligible

GAME = {
    "game_id": "g1",
    "week": 6,
    "kickoff_utc": "2026-10-16T00:15:00+00:00",
    "home_team_id": "DEN",
    "away_team_id": "SEA",
}
NOW = datetime(2026, 10, 16, 0, 0, tzinfo=UTC)
KICKOFF = datetime(2026, 10, 16, 0, 15, tzinfo=UTC)


def _cell(
    segment: str, market: str, line: float | None, price: int, opp: int | None
) -> dict[str, Any]:
    return {
        "segment": segment,
        "market": market,
        "line": line,
        "american_price": price,
        "opposite_american_price": opp,
        "bookmaker": "pinnacle",
        "quote_timestamp_utc": "2026-10-15T23:00:00+00:00",
    }


CELLS = [
    _cell("FG", "spread", 3.5, -110, -110),
    _cell("FG", "total", 40.0, -110, -110),
    _cell("FG", "moneyline", None, 300, -400),
]


def _stats_ensemble_pred(**extra: Any) -> dict[str, Any]:
    """Large FG edge. Default model is the live stats ensemble (unproven vs the line)."""
    pred: dict[str, Any] = {
        "model_id": "stats_ensemble_v5_joint",
        "ensemble": {
            "home_points": 30.0,
            "away_points": 18.0,
            "home_margin": 12.0,
            "total": 48.0,
            "home_win_prob": 0.82,
        },
        "components": {"joint": {}},
        "market_comparison": {"home_spread": 3.5, "total": 40.0},
        "staking_policy": "PASS_GATE_NOT_MET",
    }
    pred.update(extra)
    return pred


def _attach(preview: dict[str, Any], pred: dict[str, Any]) -> None:
    segments = build_preview_segments(GAME, CELLS, pred, [], NOW, KICKOFF)
    attach_dashboard_preview(preview, segments)


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_stats_derived_large_edge_is_fire_1_not_5() -> None:
    """Live stats ensemble: a large edge is unproven vs the line, so fire stays 1."""
    pred = _stats_ensemble_pred()
    preview = build_game_preview(GAME, CELLS, pred)
    assert preview["best_edge_prob"] >= 0.08
    assert has_stats_source(preview, "FG") is True
    target = "home_cover" if preview["best_edge_side"] in {"home_cover", "away_cover"} else "over"
    assert is_fire_eligible(preview, segment="FG", target=target) is False
    assert preview["fire_rating"] == 1
    _attach(preview, pred)
    assert preview["home_ml_edge_prob"] >= 0.08 or preview["away_ml_edge_prob"] >= 0.08
    assert preview["moneyline_fire_rating"] == 1


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_eligible_builder_edge_is_fire_5() -> None:
    """A model the overlay does not stamp unproven still uses the 8% fire bucket.

    ``validated_v1`` is not a stats source, so ``overlay_stats_predictions`` does
    not assign VALIDATED_ACCURACY_UNPROVEN_VS_MARKET. Missing model_quality is
    not a gate. The edge is large enough for fire 5.
    """
    pred = _stats_ensemble_pred(model_id="validated_v1")
    preview = build_game_preview(GAME, CELLS, pred)
    assert has_stats_source(preview, "FG") is False
    assert preview["best_edge_prob"] >= 0.08
    target = "home_cover" if preview["best_edge_side"] in {"home_cover", "away_cover"} else "over"
    assert is_fire_eligible(preview, segment="FG", target=target) is True
    assert preview["fire_rating"] == 5
    _attach(preview, pred)
    assert is_fire_eligible(preview, segment="FG", target="home_win") is True
    assert preview["moneyline_fire_rating"] == 5


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_explicit_validated_status_on_stats_model_is_fire_5() -> None:
    """A later validated status wins even when the model id still starts with stats_."""
    pred = _stats_ensemble_pred(
        projection_validation_status="VALIDATED_VS_MARKET",
        model_quality="candidate_v1",
    )
    assert pred["projection_validation_status"] != STATS_DERIVED_STATUS
    preview = build_game_preview(GAME, CELLS, pred)
    assert preview["best_edge_prob"] >= 0.08
    assert preview["fire_rating"] == 5
    _attach(preview, pred)
    assert preview["moneyline_fire_rating"] == 5


def test_unproven_status_and_stub_and_segments_stay_ineligible() -> None:
    row = {
        "model_id": "validated_v1",
        "predicted_home_score": 30.0,
        "predicted_away_score": 18.0,
        "projection_validation_status": STATS_DERIVED_STATUS,
    }
    assert is_fire_eligible(row, segment="FG", target="home_cover") is False
    stub = {**row, "projection_validation_status": "VALIDATED_VS_MARKET"}
    stub["model_quality"] = "stats_identity_revalidation_stub"
    assert is_fire_eligible(stub, segment="FG", target="home_cover") is False
    blocked = {**row, "projection_validation_status": "VALIDATED_VS_MARKET"}
    blocked["qb_integrity_status"] = "BLOCKED"
    assert is_fire_eligible(blocked, segment="FG", target="home_win") is False
    assert is_fire_eligible(blocked, segment="1H", target="home_win") is False
    assert is_fire_eligible(blocked, segment="1Q", target="over") is False


def test_1h_1q_segments_stay_fire_1() -> None:
    pred = _stats_ensemble_pred()
    cells = [
        _cell("1H", "spread", 1.5, -110, -110),
        _cell("1H", "total", 24.0, -110, -110),
        _cell("1Q", "spread", 0.5, -110, -110),
        _cell("1Q", "total", 10.0, -110, -110),
    ]
    segments = build_preview_segments(GAME, cells, pred, [], NOW, KICKOFF)
    assert segments["1h"]["spread"]["fire_rating"] == 1
    assert segments["1h"]["total"]["fire_rating"] == 1
    assert segments["1q"]["spread"]["fire_rating"] == 1
    assert segments["1q"]["total"]["fire_rating"] == 1


def test_dashboard_contract_fields_present() -> None:
    pred = _stats_ensemble_pred()
    preview = build_game_preview(GAME, CELLS, pred)
    _attach(preview, pred)
    for field in (
        "fire_rating",
        "best_edge_prob",
        "best_edge_side",
        "home_cover_edge_prob",
        "away_cover_edge_prob",
        "over_edge_prob",
        "under_edge_prob",
        "predicted_margin",
        "predicted_total",
        "home_win_prob",
        "moneyline_fire_rating",
    ):
        assert field in preview


def test_fire_buckets_unchanged() -> None:
    assert fire(0.08) == 5
    assert fire(0.06) == 4
    assert fire(0.04) == 3
    assert fire(0.02) == 2
    assert fire(0.019) == 1


def _tt_obs(side: str, line: float, price: int, i: int) -> OddsObservation:
    dec = 1 + (price / 100 if price > 0 else 100 / -price)
    quoted = NOW - timedelta(minutes=5)
    return OddsObservation(
        observation_id=f"tt{i}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="e",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.HOME_TEAM_TOTAL,
        side=side,
        line=line,
        american_price=price,
        decimal_price=dec,
        implied_probability_raw=1 / dec,
        provider_timestamp_utc=quoted,
        ingested_at_utc=quoted,
        is_live=False,
        raw_payload_ref="r",
        available_at_utc=quoted,
    )


def _with_team_total(preview: dict[str, Any], pred: dict[str, Any]) -> None:
    """Attach segments plus a two-way FG home team total far under the projection."""
    obs = (
        _tt_obs("Denver Broncos:Over", 22.5, -110, 1),
        _tt_obs("Denver Broncos:Under", 22.5, -110, 2),
    )
    segments = build_preview_segments(GAME, CELLS, pred, obs, NOW, KICKOFF)
    attach_dashboard_preview(preview, segments)


def _best_ml_edge(preview: dict[str, Any]) -> float:
    side = preview["moneyline_best_edge_side"]
    edge = preview["home_ml_edge_prob"] if side == "home_ml" else preview["away_ml_edge_prob"]
    assert isinstance(edge, float)
    return edge


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_stats_derived_research_fire_is_5_while_official_stays_1() -> None:
    """Unproven stats ensemble: official fire stays 1; research fire buckets the raw edge."""
    pred = _stats_ensemble_pred()
    preview = build_game_preview(GAME, CELLS, pred)
    # 15.5-pt FG edge: calibrated ~0.10 (raw Normal said ~0.41); still the top bucket.
    assert preview["best_edge_prob"] >= 0.08
    assert preview["fire_rating"] == 1
    assert preview["research_fire_rating"] == fire(preview["best_edge_prob"]) == 5
    _with_team_total(preview, pred)
    ml_edge = _best_ml_edge(preview)
    assert ml_edge >= 0.12
    assert preview["moneyline_fire_rating"] == 1
    assert preview["research_moneyline_fire_rating"] == fire(ml_edge) == 5
    home_edge = preview["home_team_total_over_edge_prob"]
    # FG team totals: fitted slope 0.106 (weak skill), so the calibrated edge is small.
    # The raw Normal edge for this fixture is >= 0.12; anything that large means the
    # segment calibration was skipped.
    assert isinstance(home_edge, float) and 0 < home_edge < 0.05
    assert preview["home_team_total_fire_rating"] == 1
    assert preview["research_home_team_total_fire_rating"] == fire(home_edge) >= 2
    assert preview["staking_policy"] == "PASS_GATE_NOT_MET"


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_validated_status_official_fire_matches_research_fire() -> None:
    """An explicit market-validated status lets official fire use the same bucket."""
    pred = _stats_ensemble_pred(
        projection_validation_status="VALIDATED_VS_MARKET",
        model_quality="candidate_v1",
    )
    preview = build_game_preview(GAME, CELLS, pred)
    assert (
        preview["fire_rating"] == preview["research_fire_rating"] == fire(preview["best_edge_prob"])
    )
    assert preview["fire_rating"] == 5
    _with_team_total(preview, pred)
    ml_edge = _best_ml_edge(preview)
    assert (
        preview["moneyline_fire_rating"]
        == preview["research_moneyline_fire_rating"]
        == fire(ml_edge)
    )
    home_edge = preview["home_team_total_over_edge_prob"]
    assert isinstance(home_edge, float) and 0 < home_edge < 0.05  # raw Normal >= 0.12
    assert (
        preview["home_team_total_fire_rating"]
        == preview["research_home_team_total_fire_rating"]
        == fire(home_edge)
        >= 2
    )


def test_missing_edge_research_fire_is_none() -> None:
    """No quoted edge: official fire stays 1 and research fire is absent."""
    pred = _stats_ensemble_pred()
    preview = build_game_preview(GAME, [], pred)
    assert preview["best_edge_prob"] is None
    assert preview["fire_rating"] == 1
    assert preview["research_fire_rating"] is None
    segments = build_preview_segments(GAME, [], pred, [], NOW, KICKOFF)
    attach_dashboard_preview(preview, segments)
    assert preview["home_ml_edge_prob"] is None
    assert preview["moneyline_fire_rating"] == 1
    assert preview["research_moneyline_fire_rating"] is None
    assert preview["home_team_total_over_edge_prob"] is None
    assert preview["home_team_total_fire_rating"] == 1
    assert preview["research_home_team_total_fire_rating"] is None
    assert preview["research_away_team_total_fire_rating"] is None


def test_no_skill_segments_keep_research_fire_at_1() -> None:
    pred = _stats_ensemble_pred()
    preview = build_game_preview(GAME, [], pred)
    segments = build_preview_segments(GAME, [], pred, [], NOW, KICKOFF)
    assert segments["1h"]["spread"]["fire_rating"] == 1
    assert segments["1h"]["spread"]["research_fire_rating"] == 1
    assert segments["1q"]["total"]["research_fire_rating"] == 1
    attach_dashboard_preview(preview, segments)
    for key in ("1H", "1Q"):
        row = preview["segments"][key]
        assert row["fire_rating"] == 1
        assert row["research_fire_rating"] == 1
        assert row["moneyline_fire_rating"] == 1
        assert row["research_moneyline_fire_rating"] == 1
        assert row["home_team_total_fire_rating"] == 1
        assert row["research_home_team_total_fire_rating"] == 1
        assert row["research_away_team_total_fire_rating"] == 1


def test_no_skill_segment_without_rating_omits_research_fire() -> None:
    """A withheld segment that publishes no rating does not gain a research rating."""
    row = flat_segment_preview(
        {
            "spread": {"edge_status": "NO_VALIDATED_SKILL", "best_edge_side": None},
            "total": {"edge_status": "NO_VALIDATED_SKILL", "best_edge_side": None},
            "moneyline": {
                "edge_status": "NO_VALIDATED_SKILL",
                "fire_rating": None,
                "best_edge_side": None,
            },
        }
    )
    assert row["fire_rating"] == 1
    assert row["research_fire_rating"] == 1
    assert row["moneyline_fire_rating"] is None
    assert row["research_moneyline_fire_rating"] is None


@pytest.mark.usefixtures("pre_shrink_calibration", "pre_round2_fg_moneyline")
def test_qb_block_nulls_research_fire_with_official_fire() -> None:
    """QB integrity removes research fire the same way it removes official fire."""
    from gbsv_nfl.pipeline.board import _apply_qb_integrity

    pred = _stats_ensemble_pred()
    pred["components"] = {"joint": {"qb_blockers": ["starter unavailable"]}}
    preview = build_game_preview(GAME, CELLS, pred)
    _with_team_total(preview, pred)
    assert preview["research_fire_rating"] == 5
    assert preview["research_moneyline_fire_rating"] == 5
    assert (preview["research_home_team_total_fire_rating"] or 0) >= 2
    _apply_qb_integrity({"game": GAME, "prediction": pred, "preview": preview, "cells": []})
    assert preview["best_edge_prob"] is None
    assert preview["fire_rating"] is None
    assert preview["research_fire_rating"] is None
    assert preview["moneyline_fire_rating"] is None
    assert preview["research_moneyline_fire_rating"] is None
    assert preview["home_team_total_fire_rating"] is None
    assert preview["research_home_team_total_fire_rating"] is None
    assert preview["segments"]["1H"]["fire_rating"] is None
    assert preview["segments"]["1H"]["research_fire_rating"] is None


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_qb_resolution_audit_fields_published_without_block() -> None:
    from gbsv_nfl.pipeline.board import _apply_qb_integrity

    pred = _stats_ensemble_pred()
    discarded = [
        {"team": "DEN", "source": "nflverse_schedule", "qb": "Hurt Qb", "reason": ["x:ir"]}
    ]
    pred["components"] = {
        "joint": {
            "qb_blockers": [],
            "qb_resolution_method": {"DEN": "depth_chart_healthy_qb_after_unavailable_x"},
            "qb_sources_discarded": discarded,
        }
    }
    preview = build_game_preview(GAME, CELLS, pred)
    _apply_qb_integrity({"game": GAME, "prediction": pred, "preview": preview, "cells": []})
    assert preview["qb_integrity_status"] != "BLOCKED"
    assert preview["qb_resolution_method"]["DEN"].startswith("depth_chart_healthy")
    assert preview["qb_sources_discarded"] == discarded
    assert preview["research_fire_rating"] is not None
    assert pred["qb_integrity"]["sources_discarded"] == discarded
