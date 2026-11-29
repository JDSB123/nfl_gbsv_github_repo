"""Pre-registered calibration shrinkage (ADR_CALIBRATION_SHRINK) and the slope-0 contract.

Synthetic frames below are test-only (seeded RNG); no production data is fabricated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation import stats_card_source
from gbsv_nfl.evaluation.picks import CELL_CONFIGS, _build_pick_row
from gbsv_nfl.models import calibration_shrink as cs
from gbsv_nfl.models import joint_refit, stats_joint_coefs
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.pipeline import board_preview_segments as seg
from gbsv_nfl.pipeline.board_fire import publish_canonical_fire
from gbsv_nfl.pipeline.board_preview import build_game_preview
from gbsv_nfl.pipeline.board_pricing import (
    FG_CALIBRATION_METHOD,
    NO_SIGNAL_BEYOND_MARKET,
    calibrated_cover_probs,
    fire,
    has_market_signal,
    market_anchored_prob,
    platt_side_prob,
    sign_consistent,
)
from gbsv_nfl.pipeline.board_sides import publish_projection_sides
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord

RESULTS = (
    Path(__file__).resolve().parents[2]
    / "docs/evaluation/calibration_shrink_2026-11-29/results.json"
)


# --- the rule ---------------------------------------------------------------------------


def test_shrink_is_zero_inside_the_95_interval_and_for_negative_slopes() -> None:
    assert cs.shrink_slope(0.198, 0.224) == 0.0  # FG cover: z = 0.89
    assert cs.shrink_slope(0.19, 0.19 / cs.Z_CRIT) == 0.0  # exactly on the boundary
    assert cs.shrink_slope(-0.5, 0.01) == 0.0  # anti-informative is never served reversed
    assert cs.shrink_slope(0.0, 0.1) == 0.0


def test_shrink_is_continuous_and_tends_to_the_estimate() -> None:
    a, se = 0.4, 0.1  # z = 4
    assert cs.shrink_slope(a, se) == pytest.approx(a * (1 - (cs.Z_CRIT * se / a) ** 2))
    assert 0 < cs.shrink_slope(a, se) < a
    assert cs.shrink_slope(a, 1e-9) == pytest.approx(a)
    just_above = cs.shrink_slope(0.2, 0.2 / cs.Z_CRIT - 1e-6)
    assert 0 < just_above < 1e-4  # no jump at the threshold
    with pytest.raises(ValueError):
        cs.shrink_slope(math.nan, 0.1)


def test_standard_errors_fisher_and_cluster() -> None:
    rng = np.random.default_rng(3)  # test-only synthetic sample
    x = rng.normal(0, 1, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-0.5 * x))).astype(float)
    a = joint_refit.fit_platt_slope(x, y, 1.0)
    se_f, se_c, g = cs.slope_standard_errors(x, y, a, list(range(4000)))
    p = 1 / (1 + np.exp(-a * x))
    assert se_f == pytest.approx(1 / math.sqrt(float(np.sum(p * (1 - p) * x * x))))
    assert g == 4000
    assert se_c == pytest.approx(se_f, rel=0.1)  # independent rows: sandwich ~ Fisher
    with pytest.raises(ValueError):
        cs.slope_standard_errors(x, y, a, [0] * 4000)
    with pytest.raises(ValueError):
        cs.slope_standard_errors(np.zeros(3), np.ones(3), 0.0, [0, 1, 2])
    with pytest.raises(ValueError):
        cs.slope_standard_errors(x, y, a, [0, 1])


def _sample(a: float, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only synthetic sample
    x = rng.normal(0, 0.5, n)
    won = (rng.random(n) < 1 / (1 + np.exp(-a * x))).astype(float)
    return pd.DataFrame(
        {"x": x, "won": won, "season": 2020 + np.arange(n) % 3, "week": np.arange(n) % 17}
    )


def test_estimate_serves_zero_for_noise_and_shrinks_a_strong_signal() -> None:
    noise = cs.estimate(_sample(0.0, 800, 1), "noise")
    assert noise.a_shrunk == 0.0
    assert noise.ci95[0] < 0 < noise.ci95[1]
    strong = cs.estimate(_sample(2.0, 6000, 2), "strong")
    assert strong.z > 10
    assert 0 < strong.a_shrunk < strong.a_hat
    assert strong.se == max(strong.se_fisher, strong.se_cluster)
    assert strong.as_dict()["market"] == "strong"


# --- out-of-fold samples ------------------------------------------------------------------


def _refit_frame(seed: int = 7, per_season: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only synthetic replay table
    names = sorted(
        {
            *(c[2:] for c in joint_refit.V4_INPUTS.values() if c.startswith("f_")),
            *joint_refit.TOTAL_INPUTS,
        }
    )
    rows: list[dict[str, Any]] = []
    for season in range(2016, 2026):
        for i in range(per_season):
            rec: dict[str, Any] = {
                "game_id": f"{season}_{i:03d}",
                "season": season,
                "week": 1 + i % 17,
            }
            for name in names:
                rec[f"f_{name}"] = float(rng.normal(0, 0.1 if name in {"sr_m", "sr_t"} else 1))
            for col in ("elo_c", "massey_c", "od_m_c", "po_m_c"):
                rec[col] = float(rng.normal(0, 5))
            margin = 2 * rec["elo_c"] / 5 + 30 * rec["f_sr_m"] + rng.normal(0, 3)
            total = 44 + 2 * rec["f_epa_t"] + rng.normal(0, 3)
            rec["result"] = round(float(margin))
            rec["total"] = round(float(total))
            rec["home_score"] = (rec["total"] + rec["result"]) / 2
            rec["away_score"] = (rec["total"] - rec["result"]) / 2
            rec["spread_line"] = round(float(margin + rng.normal(0, 2)) * 2) / 2
            rec["total_line"] = round(float(total + rng.normal(0, 2)) * 2) / 2
            rec["stacked"] = rec["qbadj_margin"] = rec["v4"] = 0.0
            rec["v3_total"] = rec["qbadj_total"] = 0.0
            rec["qbadj_qb_value_diff"] = float(rng.normal(0, 0.1))
            rec["qbadj_qb_value_sum"] = float(rng.normal(0, 0.1))
            rec["qbadj_backup_sum"] = float(rng.integers(0, 2))
            rows.append(rec)
    return pd.DataFrame(rows)


def test_oof_samples_are_training_only_and_match_the_refit_slopes() -> None:
    result = joint_refit.refit(_refit_frame())
    cover = cs.oof_cover_sample(result)
    over = cs.oof_over_sample(result)
    team = cs.oof_team_total_sample(result, seg._sigmas("fg")["team"])
    assert set(cover["season"]) == {2019, 2020, 2021, 2022}
    assert set(over["season"]) == {2018, 2019, 2020, 2021, 2022}
    assert set(team["season"]) <= set(result.config.train_seasons)
    assert len(team) == 2 * int(result.oof["cal_stacked"].notna().sum())
    assert (team["line"] % 1 == 0.5).all()  # derived x.5 lines: no pushes
    assert cs.estimate(cover, "c").a_hat == pytest.approx(result.cal_cover_a, abs=1e-9)
    assert cs.estimate(over, "o").a_hat == pytest.approx(result.cal_over_a, abs=1e-9)


def test_derived_team_lines_split_the_close() -> None:
    frame = pd.DataFrame({"total_line": [44.5, 47.0], "spread_line": [3.5, -7.0]})
    home, away = cs.derived_team_lines(frame)
    assert list(home) == [24.5, 20.5]  # 24.0 -> 24.5, 20.0 -> 20.5
    assert list(away) == [20.5, 27.5]


def test_side_market_scoring_counts_no_fire_or_lean_at_slope_zero() -> None:
    test = pd.DataFrame(
        {
            "spread_line": [3.0, -2.5, 6.5, 1.0],
            "result": [10, -7, 3, 1],  # last row is a push
            "home_spread_odds": [-110, -105, None, -110],
            "away_spread_odds": [-110, -115, -110, -110],
        }
    )
    proj = np.array([9.0, -9.0, 9.0, 4.0])
    out = cs.score_side_market(
        test,
        proj,
        line="spread_line",
        actual="result",
        price_a="home_spread_odds",
        price_b="away_spread_odds",
        sd=11.75,
        slopes={"strong": 3.0, "zero": 0.0},
    )
    assert out["n"] == 3 and out["n_with_two_way_close_price"] == 2
    assert out["zero"]["fire_ge_2"]["n_games"] == 0
    assert out["zero"]["lean"]["n_games"] == 0
    assert out["zero"]["value_vs_close"] == out["market_no_vig"]
    assert out["strong"]["fire_ge_2"]["n_games"] == 2
    assert out["strong"]["fire_ge_2"]["hit_rate"] == 1.0
    assert out["strong"]["fire_ge_2"]["flat_stake_roi_at_close"] == pytest.approx(
        (100 / 110 + 100 / 115) / 2,
        abs=1e-4,  # home -110, then away -115
    )


def test_price_helpers() -> None:
    assert cs.no_vig(-110, -110) == pytest.approx(0.5)
    assert cs.no_vig("x", -110) is None
    assert cs.no_vig(-50, -110) is None
    assert cs.american_profit(150) == 1.5
    assert cs.american_profit(-200) == 0.5


# --- production constants follow the rule's output -----------------------------------------


def test_production_slopes_are_the_owner_override_and_the_rule_output_is_kept() -> None:
    """Owner override (2026-11-29): production serves the pre-shrink slopes; the rule's
    output (0) is unchanged in results.json and in the *_SHRUNK constants."""
    doc = json.loads(RESULTS.read_text(encoding="utf-8"))
    served = doc["served_after_rule"]
    pre = cs.PRE_SHRINK_SLOPES
    assert served["fg_cover_CAL_COVER_a"] == stats_joint_coefs.CAL_COVER_SHRUNK["a"] == 0.0
    assert served["fg_over_CAL_OVER_a"] == stats_joint_coefs.CAL_OVER_SHRUNK["a"] == 0.0
    assert served["fg_team_total_SEGMENT_CALIBRATION_a"] == 0.0
    assert stats_joint_coefs.CAL_COVER["a"] == pre["fg_cover"]
    assert stats_joint_coefs.CAL_OVER["a"] == pre["fg_over"]
    assert seg.SEGMENT_CALIBRATION[("fg", "team_total")][0] == pre["fg_team_total_mc"]
    assert doc["rule"]["id"] == cs.RULE_ID == stats_joint_coefs.CAL_SHRINK_RULE
    for name, est in doc["estimates"].items():
        assert est["a_shrunk"] == 0.0, name
        assert est["ci95"][0] < 0 < est["ci95"][1], name
    # Rollback values are recorded.
    assert cs.PRE_SHRINK_SLOPES == {
        "fg_cover": 0.31386,
        "fg_over": 0.03268,
        "fg_team_total_mc": 0.1062,
    }
    assert FG_CALIBRATION_METHOD == stats_joint_coefs.CAL_METHOD == "platt_walk_forward_2018_2022"


# --- slope 0 => value prob == market prob, fire 1, no lean ----------------------------------


@pytest.mark.parametrize("market", [0.2, 0.5, 0.6234, 0.97])
@pytest.mark.parametrize("edge_pts", [-14.0, -3.5, 0.5, 7.0, 21.0])
def test_zero_slope_value_prob_is_exactly_the_market(market: float, edge_pts: float) -> None:
    cal = {"a": 0.0, "b": 0.0, "sd": 11.75}
    p_stats = platt_side_prob(edge_pts, cal)
    assert p_stats == 0.5
    value = market_anchored_prob(p_stats, market)
    assert value == market
    edge = value - market
    assert fire(edge) == 1
    assert not sign_consistent(edge_pts > 0, edge, edge_pts)
    assert not has_market_signal(0.0) and has_market_signal(0.1)
    p, _push, raw = calibrated_cover_probs(edge_pts, cal, -3.0)
    assert p == 0.5 and raw != 0.5


def _preview() -> dict[str, Any]:
    game = {
        "game_id": "g1",
        "week": 9,
        "kickoff_utc": "2026-11-02T18:00:00+00:00",
        "home_team_id": "NE",
        "away_team_id": "GB",
    }
    cells: list[dict[str, Any]] = [
        {
            "segment": "FG",
            "market": "spread",
            "line": -3.5,
            "american_price": -125,
            "opposite_american_price": 105,
            "bookmaker": "pinnacle",
        },
        {
            "segment": "FG",
            "market": "total",
            "line": 45.5,
            "american_price": -110,
            "opposite_american_price": -110,
            "bookmaker": "pinnacle",
        },
    ]
    pred = {
        "model_id": "stats_ensemble_v5_joint",
        # A large projected edge (10.5 pts vs the spread, 8.5 vs the total).
        "ensemble": {"home_points": 33.0, "away_points": 19.0, "home_margin": 14.0, "total": 54.0},
        "components": {"joint": {}},
        "market_comparison": {},
        "staking_policy": "PASS_GATE_NOT_MET",
        # Even a market-validated status gets no fire from a zero slope.
        "projection_validation_status": "VALIDATED_VS_MARKET",
    }
    return build_game_preview(game, cells, pred)


@pytest.mark.usefixtures("shrunk_calibration")
def test_live_board_publishes_no_edge_fire_or_lean_with_zero_slopes() -> None:
    row = _preview()
    assert row["spread_edge_pts"] == 10.5 and row["total_edge_pts"] == 8.5
    assert row["spread_calibration_slope"] == 0.0 and row["total_calibration_slope"] == 0.0
    assert row["value_signal_status"] == {
        "spread": NO_SIGNAL_BEYOND_MARKET,
        "total": NO_SIGNAL_BEYOND_MARKET,
        "moneyline": NO_SIGNAL_BEYOND_MARKET,  # since ADR_MODEL_FIXES_ROUND2
    }
    assert row["calibration_method"] == FG_CALIBRATION_METHOD
    assert row["stats_calibrated_home_cover_prob"] == 0.5
    # Value probability == market no-vig probability (conditional on no push).
    assert row["home_cover_prob"] == row["market_home_cover_prob"]
    assert row["over_prob"] == row["market_over_prob"]
    for key in ("home_cover", "away_cover", "over", "under"):
        assert row[f"{key}_edge_prob"] == 0.0
    assert row["best_edge_side"] is None and row["best_edge_prob"] is None
    assert row["fire_rating"] == 1
    assert row["research_fire_rating"] is None
    assert row["lean_vs_market_side"] is None
    assert row["projected_spread_side"] == "home_cover"  # projection side, not a lean
    # The raw Normal is still published, labelled as a diagnostic only.
    assert row["raw_normal_home_cover_prob_diagnostic"] > 0.75

    publish_projection_sides(row)
    publish_canonical_fire(row)
    assert row["spread_best_edge_side_basis"] == "projection_vs_line"
    for market in ("spread", "total"):
        rating = row["fire_ratings"][market]
        assert rating["rating"] is None
        assert rating["official_eligible"] is False
        assert rating["reason"] == NO_SIGNAL_BEYOND_MARKET
        assert rating["label"] == "Not rated: model adds no information beyond the market price"


def test_team_total_no_signal_read_from_flattened_status_next_to_fg_dict() -> None:
    """The FG dict holds spread/total only; team totals use their flattened fields."""
    from gbsv_nfl.pipeline.board_fire import no_market_signal

    row = {
        "value_signal_status": {"spread": NO_SIGNAL_BEYOND_MARKET, "total": "CALIBRATED"},
        "home_team_total_value_signal_status": NO_SIGNAL_BEYOND_MARKET,
        "away_team_total_value_signal_status": "CALIBRATED",
    }
    assert no_market_signal(row, "spread")
    assert not no_market_signal(row, "total")
    assert no_market_signal(row, "home_team_total")
    assert not no_market_signal(row, "away_team_total")
    assert not no_market_signal({"value_signal_status": {}}, "home_team_total")


@pytest.mark.usefixtures("shrunk_calibration")
def test_fg_team_total_block_has_no_edge_with_zero_slope() -> None:
    tt = {
        "line": 24.5,
        "price_a": -120,
        "price_b": 100,
        "prob_a": 0.5217,
        "bookmaker": "pinnacle",
        "books": ["pinnacle"],
        "method": "two_way_no_vig_displayed_book",
    }
    b = seg._block("fg", "home_team_total", [], tt, 31.0, 20.0)
    assert seg.calibration_slope("fg", "home_team_total") == 0.0
    assert b["calibration_slope"] == 0.0
    assert b["calibration_method"] == seg.SHRUNK_CALIBRATION_METHOD
    assert b["value_signal_status"] == NO_SIGNAL_BEYOND_MARKET
    assert b["over_prob"] == b["market_over_prob"]
    assert b["over_edge_prob"] == 0.0
    assert b["best_edge_side"] is None and b["fire_rating"] == 1
    fields = seg.team_total_fields({"home_team_total": b})
    assert fields["home_team_total_value_signal_status"] == NO_SIGNAL_BEYOND_MARKET
    assert fields["home_team_total_fire_rating"] == 1
    # 1H/1Q labels are unchanged (not re-estimated).
    assert seg.calibration_method("1h", "total") == seg.SEGMENT_CALIBRATION_METHOD


@pytest.mark.usefixtures("shrunk_calibration")
def test_card_projection_carries_the_live_slope() -> None:
    preview = {"predicted_home_score": 27.0, "predicted_away_score": 20.0}
    for market in ("spread", "total", "home_team_total", "away_team_total"):
        proj = stats_card_source.stats_projection(preview, "FG", market)
        assert proj is not None and proj["calibration_slope"] == 0.0
    # FG moneyline carries its market-relative slope since ADR_MODEL_FIXES_ROUND2 (0 too).
    assert stats_card_source.live_calibration_slope("FG", "moneyline") == 0.0
    assert stats_card_source.live_calibration_slope("1H", "spread") is None
    assert stats_card_source.live_calibration_slope("1H", "moneyline") is None


def _card_row(prediction_extra: dict[str, Any], market: str) -> dict[str, Any]:
    now = datetime(2026, 9, 21, 18, tzinfo=UTC)
    game = CanonicalGame(
        game_id="g-shrink",
        season=2026,
        season_type="REG",
        week=2,
        scheduled_start_utc=datetime(2026, 9, 22, 0, tzinfo=UTC),
        home_team_id="IND",
        away_team_id="BAL",
        status=GameStatus.SCHEDULED,
        created_at_utc=now,
        updated_at_utc=now,
    )
    if market == "spread":
        sides = (("IND", -3.5, -125), ("BAL", 3.5, 105))
        seg_market = Market.SPREAD
    else:
        sides = (("Over", 44.5, -110), ("Under", 44.5, -110))
        seg_market = Market.TOTAL
    observations = tuple(
        OddsObservation(
            observation_id=f"o-{side}",
            game_id=game.game_id,
            provider="the_odds_api",
            provider_event_id="event",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=seg_market,
            side=side,
            line=line,
            american_price=price,
            decimal_price=2.0,
            implied_probability_raw=0.5,
            provider_timestamp_utc=now,
            ingested_at_utc=now,
            is_live=False,
            raw_payload_ref="raw/test",
        )
        for side, line, price in sides
    )
    config = next(c for c in CELL_CONFIGS if c.segment == "FG" and c.market == market)
    return _build_pick_row(
        cast(NflverseScheduleRecord, SimpleNamespace(game=game)),
        {},
        {
            "game_id": game.game_id,
            "target": config.target,
            "model_kind": "regression",
            "mu": 14.0 if market == "spread" else 54.0,
            "sigma": 11.75,
            "model_quality": "candidate_v1_ridgecv_market_anchor",
            "model_feature_family": "ridgecv_market_anchor_v1",
            "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
            "model_variant": PRODUCTION_VARIANTS[str(config.target)],
            "model_feature_count": 8,
            "clv": None,
            **prediction_extra,
        },
        observations,
        now,
        config=config,
        max_quote_age_hours=8,
        unlock_staking=False,
    )


@pytest.mark.parametrize("market", ["spread", "total"])
def test_card_prices_a_zero_slope_cell_at_the_market(market: str) -> None:
    row = _card_row({"calibration_slope": 0.0}, market)
    assert row["decision"] == "PASS"
    assert row["decision"] not in {"LEAN", "BET"}
    assert row["edge"] == 0.0
    assert row["p_model_pick"] == row["p_market_pick_no_vig"]
    assert row["side"] == ("home" if market == "spread" else "over")  # projection side
    assert row["value_signal_status"] == NO_SIGNAL_BEYOND_MARKET
    assert row["calibration_slope"] == 0.0
    assert row["raw_normal_p_model_pick_diagnostic"] > 0.7
    assert row["staking_policy"] == "PASS"
    # Without a slope (research regression) the raw Normal is still what is priced.
    raw = _card_row({}, market)
    assert raw["edge"] > 0.03
    assert "value_signal_status" not in raw


@pytest.mark.parametrize("market", ["spread", "total"])
def test_card_prices_a_positive_slope_cell_like_the_board(market: str) -> None:
    """With a live slope > 0 the card uses the board's calibrated, market-anchored value,
    not the raw Normal (which stays a diagnostic), so card and board edges agree."""
    from gbsv_nfl.evaluation.picks import _calibrated_stats_signal
    from gbsv_nfl.pipeline.board_pricing import market_anchored_prob

    slope = 0.31386 if market == "spread" else 0.03268
    row = _card_row({"calibration_slope": slope}, market)
    raw = _card_row({}, market)
    assert row["value_signal_status"] == "CALIBRATED"
    assert row["calibration_slope"] == slope
    assert row["probability_combination"] == "market_logit_plus_calibrated_stats_signal"
    # Same side as the projection, a much smaller edge than the raw Normal.
    assert row["side"] == raw["side"] == ("home" if market == "spread" else "over")
    assert 0.0 < row["edge"] < raw["edge"]
    assert row["raw_normal_p_model_pick_diagnostic"] == pytest.approx(raw["p_model_pick"], abs=1e-6)
    # The value probability is exactly the board formula.
    mu, line = row["model_mu"], row["line_used"]
    p_stats = _calibrated_stats_signal(market, slope, mu, line, 0.5)
    expected = market_anchored_prob(p_stats, row["p_market_pick_no_vig"])
    assert row["p_model_pick"] == pytest.approx(expected, abs=1e-4)
