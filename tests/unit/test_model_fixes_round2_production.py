"""Production follows the round-2 pre-registered rules (ADR_MODEL_FIXES_ROUND2).

Each test pins a production constant to ``served_after_rule`` in
docs/evaluation/model_fixes_2026-11-29/<task>/results.json and checks the behaviour that
follows. Synthetic inputs are test-only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.models import joint_refit, stats_joint_coefs, stats_qb_adjust
from gbsv_nfl.models import model_fixes_round2 as mf
from gbsv_nfl.pipeline import board_preview_segments as seg
from gbsv_nfl.pipeline.board_fire import publish_canonical_fire
from gbsv_nfl.pipeline.board_pricing import market_anchored_prob

RESULTS = Path(__file__).resolve().parents[2] / "docs/evaluation/model_fixes_2026-11-29"
NOW = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)


def _results(task: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((RESULTS / task / "results.json").read_text("utf-8"))
    assert out["rule"]["id"] == mf.RULES_ID
    assert out["inputs"]["test_scored"] is True
    return out


# --- rule 1: QB stacks --------------------------------------------------------------------


def test_qb_stacks_are_the_rules_output() -> None:
    doc = _results("qb_adjust")
    served = doc["served_after_rule"]
    assert stats_qb_adjust.MARGIN_STACK == served["MARGIN_STACK"] == mf.DROP_MARGIN_STACK
    assert stats_qb_adjust.TOTAL_STACK == served["TOTAL_STACK"] == mf.DROP_TOTAL_STACK
    assert stats_qb_adjust.STACK_RULE == mf.RULES_ID
    for kind in ("margin", "total"):
        training = doc["training"][kind]
        assert training["chosen"] == "drop"
        assert training["qualifies"] == {"committed": False, "refit_oof": False}
        assert set(training["training_rows"]["seasons"]) <= set(mf.TRAIN_SEASONS)
    assert doc["pre_round2"]["MARGIN_STACK"] == mf.PRE_ROUND2["MARGIN_STACK"]
    assert doc["pre_round2"]["TOTAL_STACK"] == mf.PRE_ROUND2["TOTAL_STACK"]
    # The FG cover/over calibration slopes stay 0 with the new served projection.
    recheck = doc["downstream_training_check_calibration_shrink"]
    assert recheck["fg_cover"]["a_shrunk"] == stats_joint_coefs.CAL_COVER["a"] == 0.0
    assert recheck["fg_over"]["a_shrunk"] == stats_joint_coefs.CAL_OVER["a"] == 0.0
    assert doc["test"]["margin"]["committed_base"]["n_games"] == 855


def test_served_projection_is_the_base_projection() -> None:
    m, t, feats = stats_qb_adjust.adjust(
        -2.75, 47.25, qb_margin=(0.31, -0.12), qb_total=(0.05, 0.02), backup=(0.0, 1.0)
    )
    assert (m, t) == (-2.75, 47.25)
    assert feats["qb_value_diff"] == pytest.approx(0.43)
    frame = pd.DataFrame(
        {
            "qbadj_qb_value_diff": [0.4, -0.2],
            "qbadj_qb_value_sum": [0.1, 0.0],
            "qbadj_backup_sum": [1.0, 0.0],
        }
    )
    base = np.array([3.5, -1.0])
    assert np.allclose(joint_refit._served_margin(frame, base), base)
    assert np.allclose(joint_refit._served_total(frame, np.array([44.0, 41.5])), [44.0, 41.5])


# --- rule 2: 1H/1Q shares ---------------------------------------------------------------


def test_segment_shares_are_the_rules_output() -> None:
    doc = _results("segment_shares")
    assert doc["adopted"] == {"1h": True, "1q": True}
    for s in ("1h", "1q"):
        assert list(seg.SEGMENT_PARAMS[s][:2]) == doc["served_after_rule"][s]
        assert doc["served_after_rule"][s] == doc["candidate_shares"][s]
        # SDs and rho are unchanged (rollback shares recorded).
        assert seg.SEGMENT_PARAMS[s][2:] == mf.PRE_ROUND2["SEGMENT_PARAMS"][s][2:]
        assert doc["pre_round2_shares"][s] == list(mf.PRE_ROUND2["SEGMENT_PARAMS"][s][:2])
        test = doc["test"][s]
        assert test["adopt"] and not test["nll_worse_beyond_noise"]
        assert not test["margin_bias_check"]["worse_beyond_noise"]
    assert seg.SEGMENT_PARAMS["1h"][:2] == (0.5175, 0.4814)
    assert seg.SEGMENT_PARAMS["1q"][:2] == (0.2036, 0.1822)
    assert doc["projection_stacks"]["MARGIN_STACK"] == stats_qb_adjust.MARGIN_STACK


def test_fallback_segment_scores_use_the_refit_shares() -> None:
    pred = {"ensemble": {"home_points": 24.0, "away_points": 20.0}}
    game = {"game_id": "g1", "home_team_id": "GB", "away_team_id": "CHI"}
    out = seg.build_preview_segments(game, [], pred, [], NOW, NOW + timedelta(days=3))
    for s, (kh, ka) in (("1h", (0.5175, 0.4814)), ("1q", (0.2036, 0.1822))):
        block = out[s]["spread"]
        assert block["predicted_home_score"] == round(kh * 24.0, 2)
        assert block["predicted_away_score"] == round(ka * 20.0, 2)
    # Direct 1H/1Q ridge scores still take precedence over the shares.
    direct = seg.build_preview_segments(
        game, [], pred, [], NOW, NOW + timedelta(days=3), {"1h": (12.0, 9.5)}
    )
    assert direct["1h"]["spread"]["predicted_home_score"] == 12.0


# --- rule 3: 1H/1Q moneyline outcome calibration -------------------------------------------

GAME = {"game_id": "g1", "home_team_id": "GB", "away_team_id": "CHI"}


def _obs(seg_: Segment, side: str, price: int, i: int) -> OddsObservation:
    dec = 1 + (price / 100 if price > 0 else 100 / -price)
    return OddsObservation(
        observation_id=f"o{i}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="e",
        bookmaker="pinnacle",
        segment=seg_,
        market=Market.MONEYLINE,
        side=side,
        line=None,
        american_price=price,
        decimal_price=dec,
        implied_probability_raw=1 / dec,
        provider_timestamp_utc=NOW - timedelta(minutes=5),
        ingested_at_utc=NOW - timedelta(minutes=4),
        is_live=False,
        raw_payload_ref="r",
        available_at_utc=NOW - timedelta(minutes=4),
    )


def test_segment_ml_outcome_slopes_are_the_rules_output() -> None:
    doc = _results("segment_ml_calibration")
    assert doc["adopted"] == {"1h": True, "1q": True}
    for s in ("1h", "1q"):
        assert seg.SEGMENT_OUTCOME_CALIBRATION[(s, "moneyline")] == doc["served_after_rule"][s]
        est = doc["estimates"][s]
        assert round(est["a_shrunk"], 4) == doc["served_after_rule"][s]
        assert est["seasons"] == list(mf.ML_FOLDS)
        assert doc["test"][s]["adopt"]
        # The market-combination slope is unchanged (no historical 1H/1Q prices).
        mc_slope = seg.SEGMENT_CALIBRATION[(s, "moneyline")][0]
        assert mc_slope == mf.PRE_ROUND2["SEGMENT_ML_MC_SLOPE"][s]
    assert set(seg.SEGMENT_OUTCOME_CALIBRATION) == {("1h", "moneyline"), ("1q", "moneyline")}
    assert frozenset({"1h", "1q"}) == seg.GATED_SEGMENTS


def test_segment_ml_without_a_price_shows_the_outcome_calibrated_probability() -> None:
    pred = {"ensemble": {"home_points": 27.0, "away_points": 17.0}}
    out = seg.build_preview_segments(GAME, [], pred, [], NOW, NOW + timedelta(days=3))
    for s in ("1h", "1q"):
        ml = out[s]["moneyline"]
        p_raw = ml["raw_normal_prob_diagnostic"]
        a = seg.SEGMENT_OUTCOME_CALIBRATION[(s, "moneyline")]
        want = 1 / (1 + math.exp(-a * math.log(p_raw / (1 - p_raw))))
        assert ml["stats_outcome_calibrated_prob"] == pytest.approx(want, abs=1e-4)
        assert ml["home_win_prob"] == ml["stats_outcome_calibrated_prob"]
        # The spread-reuse signal would have flattened it towards 0.5.
        assert abs(ml["stats_calibrated_prob"] - 0.5) < abs(ml["home_win_prob"] - 0.5)
        assert ml["calibration_method"] == seg.SEGMENT_OUTCOME_CALIBRATION_METHOD
        assert ml["probability_combination"] == "stats_only_outcome_calibrated_no_two_way_price"
        assert ml["home_ml_edge_prob"] is None and ml["edge_status"] == "NO_VALIDATED_SKILL"
    # Other cells carry no outcome calibration.
    assert out["1h"]["spread"]["stats_outcome_calibrated_prob"] is None
    assert out["fg"]["moneyline"]["stats_outcome_calibrated_prob"] is None


def test_segment_ml_with_a_price_keeps_the_market_value_and_no_edge() -> None:
    obs = [
        _obs(Segment.FIRST_HALF, "Green Bay Packers", -160, 1),
        _obs(Segment.FIRST_HALF, "Chicago Bears", 140, 2),
    ]
    pred = {"ensemble": {"home_points": 27.0, "away_points": 17.0}}
    out = seg.build_preview_segments(GAME, [], pred, obs, NOW, NOW + timedelta(days=3))
    ml = out["1h"]["moneyline"]
    m = ml["market_home_ml_prob"]
    assert m is not None
    signal = seg.calibrated_signal("1h", "moneyline", ml["raw_normal_prob_diagnostic"])
    assert ml["home_win_prob"] == pytest.approx(market_anchored_prob(signal, m), abs=1e-4)
    p_raw = ml["raw_normal_prob_diagnostic"]
    a = seg.SEGMENT_OUTCOME_CALIBRATION[("1h", "moneyline")]
    assert ml["stats_outcome_calibrated_prob"] == pytest.approx(
        1 / (1 + math.exp(-a * math.log(p_raw / (1 - p_raw)))), abs=1e-4
    )
    assert ml["calibration_method"] == seg.SEGMENT_CALIBRATION_METHOD
    assert ml["home_ml_edge_prob"] is None and ml["away_ml_edge_prob"] is None
    assert ml["fire_rating"] == 1 and ml["best_edge_side"] is None
    preview: dict[str, Any] = {"status": "preview"}
    seg.attach_dashboard_preview(preview, out)
    row = preview["segments"]["1H"]
    assert row["stats_home_win_prob"] == ml["stats_outcome_calibrated_prob"]
    assert row["stats_away_win_prob"] == pytest.approx(1 - row["stats_home_win_prob"], abs=1e-4)
    assert row["stats_win_prob_method"] == seg.SEGMENT_OUTCOME_CALIBRATION_METHOD
    assert row["home_win_prob"] == ml["home_win_prob"]
    assert row["home_ml_edge_prob"] is None and row["moneyline_fire_rating"] == 1
    publish_canonical_fire(preview)
    assert row["fire_ratings"]["moneyline"]["rating"] is None
    assert row["fire_ratings"]["moneyline"]["reason"] == "NO_VALIDATED_SKILL"
