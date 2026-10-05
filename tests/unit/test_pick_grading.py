import json
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.evaluation.grading import GradeResult
from gbsv_nfl.evaluation.pick_grading import (
    DEFAULT_ASSUMED_PRICE_AMERICAN,
    GameOutcome,
    deduplicate_leans,
    grade_pick,
    grade_pick_cards,
    outcomes_from_feature_rows,
)


def _lean(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "game_id": "game-1",
        "generated_at_utc": "2026-09-28T23:41:42+00:00",
        "kickoff_utc": "2026-09-29T00:15:00+00:00",
        "segment": "FG",
        "market": "spread",
        "side": "away",
        "line_used": 3.5,
        "line_convention": "home_handicap",
        "home_moneyline": 164.0,
        "away_moneyline": -198.0,
        "p_model_pick": 0.6,
        "p_market_pick_no_vig": 0.5,
        "edge": 0.1,
        "model_quality": "candidate_v2_ridgecv_market_anchor",
    }
    base.update(overrides)
    return base


# CHI 27 - PHI 7 ; 1H 10-7 ; 1Q 7-0
OUTCOME = GameOutcome(
    game_id="game-1", fg_home=27, fg_away=7, h1_home=10, h1_away=7, q1_home=7, q1_away=0
)


def test_spread_sides_follow_home_handicap_convention() -> None:
    # home +3.5 -> home margin 23.5 -> home covers; away pick loses, home pick wins.
    away = grade_pick(_lean(side="away"), OUTCOME, card_date="2026-09-28")
    home = grade_pick(_lean(side="home"), OUTCOME, card_date="2026-09-28")
    assert away.grade is GradeResult.LOSS and away.units == -1.0
    assert home.grade is GradeResult.WIN
    assert home.price_assumed is True
    assert home.price_american == DEFAULT_ASSUMED_PRICE_AMERICAN
    assert home.price_source == "default_assumption_-110"
    assert home.units is not None and abs(home.units - 100 / 110) < 1e-9


def test_spread_push_and_unsupported_convention() -> None:
    push = grade_pick(_lean(line_used=-20.0), OUTCOME, card_date="d")
    assert push.grade is GradeResult.PUSH and push.units == 0.0
    other = grade_pick(_lean(line_convention="away_handicap"), OUTCOME, card_date="d")
    assert other.grade is GradeResult.UNGRADED
    assert "convention" in other.reason


def test_totals_and_team_totals_by_segment() -> None:
    over = grade_pick(
        _lean(market="total", side="over", line_used=33.5, line_convention="total"),
        OUTCOME,
        card_date="d",
    )
    under_1h = grade_pick(
        _lean(segment="1H", market="total", side="under", line_used=20.5, line_convention="total"),
        OUTCOME,
        card_date="d",
    )
    away_tt_1q_over = grade_pick(
        _lean(
            segment="1Q",
            market="away_team_total",
            side="over",
            line_used=2.5,
            line_convention="team_total",
        ),
        OUTCOME,
        card_date="d",
    )
    home_tt_under = grade_pick(
        _lean(market="home_team_total", side="under", line_used=20.5, line_convention="team_total"),
        OUTCOME,
        card_date="d",
    )
    assert over.grade is GradeResult.WIN  # 34 > 33.5
    assert under_1h.grade is GradeResult.WIN  # 17 < 20.5
    assert away_tt_1q_over.grade is GradeResult.LOSS  # 0 < 2.5
    assert home_tt_under.grade is GradeResult.LOSS  # 27 > 20.5


def test_moneyline_uses_stored_price_not_assumption() -> None:
    away = grade_pick(
        _lean(market="moneyline", side="away", line_used=None, line_convention=None),
        OUTCOME,
        card_date="d",
    )
    home = grade_pick(
        _lean(market="moneyline", side="home", line_used=None, line_convention=None),
        OUTCOME,
        card_date="d",
    )
    assert away.grade is GradeResult.LOSS and away.price_american == -198
    assert away.price_assumed is False and away.units == -1.0
    assert home.grade is GradeResult.WIN
    assert home.price_source == "stored_moneyline_price"
    assert home.units is not None and abs(home.units - 1.64) < 1e-9
    missing = grade_pick(
        _lean(market="moneyline", side="home", home_moneyline=None, line_convention=None),
        OUTCOME,
        card_date="d",
    )
    assert missing.grade is GradeResult.UNGRADED and missing.units is None


def test_moneyline_prefers_current_consensus_reference_over_legacy_stored_price() -> None:
    grade = grade_pick(
        _lean(
            market="moneyline",
            side="home",
            line_used=None,
            line_convention=None,
            selected_price=150,
            selected_price_source="median_consensus_book_price_at_line_used",
        ),
        OUTCOME,
        card_date="d",
    )

    assert grade.grade is GradeResult.WIN
    assert grade.price_american == 150
    assert grade.price_assumed is True
    assert grade.price_source == "median_consensus_book_price_at_line_used"
    assert grade.units == 1.5


def test_consensus_price_reference_beats_default_assumption_without_claiming_execution() -> None:
    grade = grade_pick(
        _lean(
            side="home",
            selected_price=-125,
            selected_price_source="median_consensus_book_price_at_line_used",
        ),
        OUTCOME,
        card_date="d",
    )

    assert grade.grade is GradeResult.WIN
    assert grade.price_american == -125
    assert grade.price_assumed is True
    assert grade.price_source == "median_consensus_book_price_at_line_used"
    assert grade.units is not None and abs(grade.units - 0.8) < 1e-9


def test_missing_scores_stay_ungraded_not_guessed() -> None:
    no_game = grade_pick(_lean(), None, card_date="d")
    assert no_game.grade is GradeResult.UNGRADED
    partial = GameOutcome(game_id="game-1", fg_home=27, fg_away=7)
    q1 = grade_pick(_lean(segment="1Q"), partial, card_date="d")
    assert q1.grade is GradeResult.UNGRADED and "1Q" in q1.reason
    # FG scores never substitute for missing period scores.
    assert q1.home_score is None


def test_outcomes_from_feature_rows_skips_unplayed_and_handles_nan() -> None:
    rows: list[dict[str, object]] = [
        {"game_id": "played", "home_score": 27.0, "away_score": 7.0, "home_score_1h": float("nan")},
        {"game_id": "unplayed", "home_score": None, "away_score": None},
        {"home_score": 1, "away_score": 2},
    ]
    outcomes = outcomes_from_feature_rows(rows)
    assert set(outcomes) == {"played"}
    assert outcomes["played"].h1_home is None and outcomes["played"].fg_home == 27


def test_deduplicate_keeps_latest_emission_per_cell_side() -> None:
    early = _lean(generated_at_utc="2026-09-28T17:00:00+00:00", line_used=2.5)
    late = _lean(generated_at_utc="2026-09-28T23:00:00+00:00", line_used=3.5)
    other_side = _lean(side="home")
    deduped = deduplicate_leans([("a", late), ("a", early), ("b", other_side)])
    assert len(deduped) == 2
    kept = {lean["side"]: lean for _, lean in deduped}
    assert kept["away"]["line_used"] == 3.5


def test_grade_pick_cards_end_to_end(tmp_path: Path) -> None:
    card_dir = tmp_path / "2026-09-28"
    card_dir.mkdir()
    (card_dir / "today_card_a.json").write_text(
        json.dumps(
            {
                "tracking_leans": [
                    _lean(side="away"),
                    _lean(
                        side="home",
                        selected_price=-125,
                        selected_price_source="median_consensus_book_price_at_line_used",
                    ),
                ]
            }
        )
    )
    (card_dir / "today_card_b.json").write_text(
        json.dumps({"tracking_leans": [_lean(side="away")], "official_bets": []})
    )
    rows = [
        {
            "game_id": "game-1",
            "home_score": 27,
            "away_score": 7,
            "home_score_1h": 10,
            "away_score_1h": 7,
            "home_score_1q": 7,
            "away_score_1q": 0,
        }
    ]
    summary, grades = grade_pick_cards(tmp_path, rows)
    assert summary.cards_read == 2
    assert summary.leans_read == 3
    assert summary.leans_deduplicated == 2
    assert (summary.wins, summary.losses, summary.pushes, summary.ungraded) == (1, 1, 0, 0)
    assert summary.win_rate == 0.5
    assert summary.units_moneyline_actual_price == 0.0
    assert summary.units_stored_moneyline_price == 0.0
    assert summary.units_consensus_price_reference == 0.8
    assert summary.units_default_assumption == -1.0
    assert abs(summary.units_assumed_price + 0.2) < 1e-4
    assert summary.price_source_counts == {
        "default_assumption_-110": 1,
        "median_consensus_book_price_at_line_used": 1,
    }
    assert summary.model_logloss is not None and summary.market_logloss is not None
    assert summary.by_segment_market["FG/spread"]["wins"] == 1
    assert {g.segment for g in grades} == {Segment.FULL_GAME}
    assert {g.market for g in grades} == {Market.SPREAD}
