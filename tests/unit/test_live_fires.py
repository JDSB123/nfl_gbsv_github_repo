"""Live fires: owner decision 2026-12-05 (tracking.live_mode). SYNTHETIC TEST-ONLY rows."""

from __future__ import annotations

import json
from typing import Any

import pytest

from gbsv_nfl.pipeline.board_fire import LIVE, RESEARCH_ONLY, UNRATED, publish_canonical_fire
from gbsv_nfl.tracking import fire_status as fs
from gbsv_nfl.tracking import live_mode

UNPROVEN = "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"


def _row(**extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model_id": "stats_ensemble_v5_joint",
        "predicted_home_score": 22.3,
        "predicted_away_score": 20.5,
        "spread_best_edge_side": "away_cover",
        "home_cover_edge_prob": -0.056,
        "away_cover_edge_prob": 0.056,
        "total_best_edge_side": "under",
        "over_edge_prob": -0.014,
        "under_edge_prob": 0.014,
        "moneyline_best_edge_side": "away_ml",
        "home_ml_edge_prob": -0.049,
        "away_ml_edge_prob": 0.049,
        "home_team_total_best_edge_side": "push",
        "away_team_total_best_edge_side": "push",
    }
    row.update(extra)
    return row


def test_production_default_is_live() -> None:
    import os

    os.environ.pop(live_mode.ENV, None)
    assert live_mode.enabled() is True


@pytest.mark.usefixtures("live_fires")
def test_unproven_fire_is_served_live_without_research_wording() -> None:
    row = _row()
    publish_canonical_fire(row)
    spread, total = row["fire_ratings"]["spread"], row["fire_ratings"]["total"]
    assert spread["rating"] == 3 and spread["status"] == LIVE
    assert spread["live_pick"] is True and spread["label"] == "Live pick"
    assert spread["stake_type"] == "paper" and spread["stake_units"] == 1.0
    assert spread["validated_vs_market"] is False and spread["validation_status"] == UNPROVEN
    assert spread["reason"] is None and spread["official_eligible"] is False
    # A fire-1 edge is live but not a pick.
    assert total["rating"] == 1 and total["status"] == LIVE and total["live_pick"] is False
    assert total["label"] == "Live" and total["stake_type"] is None
    assert "research" not in json.dumps(row["fire_ratings"]).lower()


@pytest.mark.usefixtures("live_fires")
def test_data_quality_blocks_are_never_live() -> None:
    row = _row(qb_integrity_status="BLOCKED")
    publish_canonical_fire(row)
    for block in row["fire_ratings"].values():
        assert block["status"] != LIVE and not block.get("live_pick")


def test_kill_switch_restores_research(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(live_mode.ENV, "false")
    row = _row()
    publish_canonical_fire(row)
    spread = row["fire_ratings"]["spread"]
    assert spread["status"] == RESEARCH_ONLY and spread["reason"] == UNPROVEN
    assert "live_pick" not in spread
    assert fs.default_statuses()["cells"]["FG/spread"]["status"] == fs.RESEARCH
    assert row["fire_ratings"]["home_team_total"]["status"] == UNRATED


@pytest.mark.usefixtures("live_fires")
def test_fire_status_is_live_until_evidence_says_otherwise() -> None:
    assert {c["status"] for c in fs.default_statuses()["cells"].values()} == {fs.LIVE}
    few = fs.decide([0.01] * 5, [(2026, w) for w in range(5)], holdout=None)
    assert few["status"] == fs.LIVE
    losing = fs.decide([-0.03] * 120, [(2026, w % 12) for w in range(120)], holdout=None)
    assert losing["status"] == fs.SUSPENDED  # the evidence rule still pulls a losing market
    block = fs.board_block(fs.default_statuses())
    assert "paper" in block["staking_effect"]


@pytest.mark.usefixtures("live_fires")
def test_status_file_written_in_research_mode_is_read_live() -> None:
    class Store:
        def download_blob(self, name: str) -> bytes:
            cells = {c: {"status": fs.RESEARCH} for c in fs.CELLS}
            cells["FG/total"] = {"status": fs.SUSPENDED, "reason": fs.SUSPENDED_REASON}
            return json.dumps({"rule_id": fs.RULE_ID, "cells": cells}).encode()

    loaded = fs.load_statuses(Store())
    assert loaded["cells"]["FG/spread"]["status"] == fs.LIVE
    assert loaded["cells"]["FG/total"]["status"] == fs.SUSPENDED


def test_rule_json_records_the_owner_amendment() -> None:
    assert fs.committed_rule_json() == fs.FIRE_STATUS_RULE
    assert fs.FIRE_STATUS_RULE["live_owner_amendment"]["decision"] == live_mode.OWNER_DECISION
    thresholds = fs.FIRE_STATUS_RULE["live_owner_amendment"]["min_live_rating"]
    assert thresholds["default"] == live_mode.MIN_LIVE_RATING
    assert thresholds["by_market"] == live_mode.MIN_LIVE_RATING_BY_MARKET


def test_moneyline_needs_fire_three_other_markets_two() -> None:
    assert live_mode.min_live_rating("moneyline") == 3
    for market in ("spread", "total", "away_team_total", "home_team_total"):
        assert live_mode.min_live_rating(market) == 2


@pytest.mark.usefixtures("live_fires")
def test_moneyline_fire_two_is_live_but_not_a_pick_while_spread_fire_two_is() -> None:
    """Owner decision 2026-12-06: moneyline picks need fire 3+; spread stays at 2+."""
    row = _row(
        home_cover_edge_prob=-0.025,
        away_cover_edge_prob=0.025,
        home_ml_edge_prob=-0.025,
        away_ml_edge_prob=0.025,
    )
    publish_canonical_fire(row)
    spread, ml = row["fire_ratings"]["spread"], row["fire_ratings"]["moneyline"]
    assert spread["rating"] == 2 and spread["live_pick"] is True
    assert spread["label"] == "Live pick"
    assert ml["rating"] == 2 and ml["status"] == LIVE
    assert ml["live_pick"] is False and ml["label"] == "Live" and ml["stake_type"] is None

    row = _row(home_ml_edge_prob=-0.045, away_ml_edge_prob=0.045)
    publish_canonical_fire(row)
    ml = row["fire_ratings"]["moneyline"]
    assert ml["rating"] == 3 and ml["live_pick"] is True and ml["stake_units"] == 1.0
