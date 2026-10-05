from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pandas as pd  # type: ignore[import-untyped]

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation.picks import CELL_CONFIGS, _build_pick_row
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
from gbsv_nfl.models.baseline import regression_outcome, walk_forward_regress_predict
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord


def _frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for week in range(1, 6):
        for game in range(16):
            rows.append(
                {
                    "game_id": f"g-{week}-{game}",
                    "season": 2025,
                    "week": week,
                    "home_score": 20 + game % 8,
                    "away_score": 17 + game % 7,
                    "home_score_1h": 10 + game % 5,
                    "away_score_1h": 7 + game % 4,
                    "home_score_1q": 3 + game % 4,
                    "away_score_1q": game % 4,
                    "home_spread_handicap": -2.5,
                    "total_line": 44.5,
                    "away_team_total_line_fg": None,
                    "home_team_total_line_fg": None,
                    "away_team_total_line_1h": None,
                    "home_team_total_line_1h": None,
                    "away_team_total_line_1q": None,
                    "home_team_total_line_1q": None,
                    "rest_diff": 0,
                    "div_game": False,
                    "short_week": False,
                    "market_spread_home_handicap": -2.5,
                    "market_total": 44.5,
                    "market_home_prob_novig": 0.55,
                }
            )
    return pd.DataFrame(rows)


def test_every_market_cell_has_a_dedicated_prediction_target() -> None:
    assert len(CELL_CONFIGS) == 15
    assert len({(cell.segment, cell.market) for cell in CELL_CONFIGS}) == 15
    assert all(cell.target is not None for cell in CELL_CONFIGS)
    assert len({cell.target for cell in CELL_CONFIGS}) == 15


def test_team_total_outcomes_use_direct_team_scores() -> None:
    frame = _frame()
    assert regression_outcome(frame, "home_team_total").equals(
        frame["home_score"].astype(float)
    )
    assert regression_outcome(frame, "away_team_total_1h").equals(
        frame["away_score_1h"].astype(float)
    )
    assert regression_outcome(frame, "home_team_total_1q").equals(
        frame["home_score_1q"].astype(float)
    )


def test_team_total_walk_forward_emits_uncertainty_without_fabricated_line() -> None:
    predictions = walk_forward_regress_predict(_frame(), "away_team_total_1h")

    assert predictions
    row = predictions[0]
    assert row["regression_kind"] == "away_team_total"
    assert row["line_convention"] == "team_total"
    assert row["line_used"] is None
    assert row["p_calibrated"] is None
    assert row["mu"] is not None
    assert row["sigma"] > 0
    assert row["model_feature_family"] == "ridgecv_market_anchor_v2_pit"
    assert row["model_input_policy_version"] == MODEL_INPUT_POLICY_VERSION


def test_team_total_pick_is_priced_at_direct_two_sided_quote() -> None:
    now = datetime(2026, 9, 21, 18, tzinfo=UTC)
    kickoff = datetime(2026, 9, 22, 0, tzinfo=UTC)
    game = CanonicalGame(
        game_id="g-team-total",
        season=2026,
        season_type="REG",
        week=2,
        scheduled_start_utc=kickoff,
        home_team_id="IND",
        away_team_id="BAL",
        status=GameStatus.SCHEDULED,
        created_at_utc=now,
        updated_at_utc=now,
    )
    observations = tuple(
        OddsObservation(
            observation_id=f"tt-{side}",
            game_id=game.game_id,
            provider="the_odds_api",
            provider_event_id="event-tt",
            bookmaker="book",
            segment=Segment.FULL_GAME,
            market=Market.HOME_TEAM_TOTAL,
            side=side,
            line=24.5,
            american_price=-110,
            decimal_price=2.0,
            implied_probability_raw=0.5,
            provider_timestamp_utc=now,
            ingested_at_utc=now,
            is_live=False,
            raw_payload_ref="raw/test",
        )
        for side in ("IND:Over", "IND:Under")
    )
    config = next(
        cell
        for cell in CELL_CONFIGS
        if cell.segment == "FG" and cell.market == "home_team_total"
    )
    row = _build_pick_row(
        cast(NflverseScheduleRecord, SimpleNamespace(game=game)),
        {"home_moneyline": -110, "away_moneyline": 100},
        {
            "game_id": game.game_id,
            "target": "home_team_total",
            "model_kind": "regression",
            "mu": 28.0,
            "sigma": 5.0,
            "model_quality": "candidate_v1_ridgecv_market_anchor",
            "model_feature_family": "ridgecv_market_anchor_v1",
            "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
            "model_variant": PRODUCTION_VARIANTS["home_team_total"],
            "model_feature_count": 8,
            "clv": None,
        },
        observations,
        now,
        config=config,
        max_quote_age_hours=8,
        unlock_staking=False,
    )

    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert (
        row["reason"]
        == "regression model lacks market-relative validation; research lean disabled"
    )
    assert row["side"] == "over"
    assert row["line_used"] == 24.5
    assert row["market_probability_method"] == "consensus_no_vig"
    assert row["model_mu"] == 28.0
