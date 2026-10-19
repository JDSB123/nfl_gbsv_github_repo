"""Tests for bet grading."""

from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.tracking.grading import grade_game_bets
from gbsv_nfl.tracking.ledger import GRADING_METHOD, BetRecord, BetRecordStore


def test_grade_game_bets_spread_winner(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=24,
        fg_away=17,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "win"
    assert graded.won is True
    assert graded.result_home_score == 24
    assert graded.result_away_score == 17


def test_grade_game_bets_spread_loser(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=17,
        fg_away=24,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "loss"
    assert graded.won is False


def test_grade_game_bets_spread_push(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.0,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=24,
        fg_away=21,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "push"
    assert graded.won is None


def test_grade_game_bets_total_over_winner(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="total",
        selection_side="over",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=47.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=28,
        fg_away=24,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "win"
    assert graded.won is True


def test_grade_game_bets_total_under_loser(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="total",
        selection_side="under",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=47.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=28,
        fg_away=24,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "loss"
    assert graded.won is False


def test_grade_game_bets_moneyline_winner(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="moneyline",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=None,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=24,
        fg_away=17,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "win"
    assert graded.won is True


def test_grade_game_bets_first_half_segment(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="1H",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-2.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=24,
        fg_away=17,
        h1_home=14,
        h1_away=10,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert graded_count == 1
    graded = store.all()[0]
    assert graded.result == "win"
    assert graded.won is True
    assert graded.result_segment_home == 14
    assert graded.result_segment_away == 10


def test_grade_game_bets_skips_already_graded(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record = BetRecord(
        bet_id="bet-1",
        game_id="2026_01_PHI_SF",
        season=2026,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2026, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="BET",
        stake_amount=1.0,
        stake_type="paper",
        block_reason=None,
        result="win",
        grading_method=GRADING_METHOD,
        won=True,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )
    store.persist((record,))

    graded_count = grade_game_bets(
        tmp_path,
        game_id="2026_01_PHI_SF",
        fg_home=24,
        fg_away=17,
        graded_at_utc=datetime(2026, 9, 8, 1, 0, tzinfo=UTC),
    )

    assert graded_count == 0
