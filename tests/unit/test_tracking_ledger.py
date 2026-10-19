"""Tests for paper-trading ledger."""

from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.tracking.ledger import (
    CLV_METHOD,
    GRADING_METHOD,
    BetRecord,
    BetRecordStore,
    compute_clv_summary,
    generate_bet_id,
)


def test_generate_bet_id_is_deterministic() -> None:
    game_id = "2026_01_PHI_SF"
    segment = "FG"
    market = "spread"
    published_at = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
    bookmaker = "pinnacle"

    bet_id_1 = generate_bet_id(game_id, segment, market, published_at, bookmaker)
    bet_id_2 = generate_bet_id(game_id, segment, market, published_at, bookmaker)

    assert bet_id_1 == bet_id_2
    assert len(bet_id_1) == 32


def test_bet_record_store_persists_and_deduplicates(tmp_path: Path) -> None:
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )

    inserted_1, duplicate_1 = store.persist((record,))
    inserted_2, duplicate_2 = store.persist((record,))

    assert inserted_1 == 1
    assert duplicate_1 == 0
    assert inserted_2 == 0
    assert duplicate_2 == 1
    assert store.all() == (record,)


def test_bet_record_store_updates_closing_line(tmp_path: Path) -> None:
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    store.persist((record,))

    updated = store.update_closing(
        "bet-1",
        closing_bookmaker="pinnacle",
        closing_line=-3.0,
        closing_american_price=-108,
        closing_implied_probability=0.5190,
        closing_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        closing_selection_side="home",
    )

    assert updated is True
    retrieved = store.all()[0]
    assert retrieved.closing_bookmaker == "pinnacle"
    assert retrieved.closing_line == -3.0
    assert retrieved.closing_american_price == -108
    assert retrieved.clv_points == -0.5
    assert retrieved.clv_probability is None  # Different thresholds cannot compare price CLV.


def test_bet_record_store_updates_result(tmp_path: Path) -> None:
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

    updated = store.update_result(
        "bet-1",
        result="win",
        result_home_score=24,
        result_away_score=17,
        result_segment_home=24,
        result_segment_away=17,
        won=True,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
    )

    assert updated is True
    retrieved = store.all()[0]
    assert retrieved.result == "win"
    assert retrieved.won is True
    assert retrieved.roi is not None
    assert abs(retrieved.roi - (100 / 110)) < 0.01


def test_bet_record_store_filters_by_season(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record_2026 = BetRecord(
        bet_id="bet-2026",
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    record_2027 = BetRecord(
        bet_id="bet-2027",
        game_id="2027_01_PHI_SF",
        season=2027,
        week=1,
        home_team_id="SF",
        away_team_id="PHI",
        kickoff_utc=datetime(2027, 9, 7, 20, 0, tzinfo=UTC),
        segment="FG",
        market="spread",
        selection_side="home",
        published_at_utc=datetime(2027, 9, 7, 12, 0, tzinfo=UTC),
        model_probability=0.55,
        model_family="blend",
        bookmaker="pinnacle",
        line=-3.5,
        american_price=-110,
        implied_probability_book=0.5238,
        edge=0.0262,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    store.persist((record_2026, record_2027))

    assert store.for_season(2026) == (record_2026,)
    assert store.for_season(2027) == (record_2027,)


def test_bet_record_store_filters_by_game(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record_game_1 = BetRecord(
        bet_id="bet-game-1",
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    record_game_2 = BetRecord(
        bet_id="bet-game-2",
        game_id="2026_01_DAL_NYG",
        season=2026,
        week=1,
        home_team_id="NYG",
        away_team_id="DAL",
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    store.persist((record_game_1, record_game_2))

    assert store.for_game("2026_01_PHI_SF") == (record_game_1,)
    assert store.for_game("2026_01_DAL_NYG") == (record_game_2,)


def test_bet_record_store_filters_by_segment_market(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    record_fg_spread = BetRecord(
        bet_id="bet-fg-spread",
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    record_fg_total = BetRecord(
        bet_id="bet-fg-total",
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
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="decision=PASS",
    )
    store.persist((record_fg_spread, record_fg_total))

    assert store.for_segment_market(Segment.FULL_GAME, Market.SPREAD) == (record_fg_spread,)
    assert store.for_segment_market(Segment.FULL_GAME, Market.TOTAL) == (record_fg_total,)


def test_compute_clv_summary_empty_records() -> None:
    summary = compute_clv_summary(())
    assert summary.total_bets == 0
    assert summary.mean_clv_points is None
    assert summary.beat_close_rate is None
    assert summary.win_rate is None
    assert summary.roi is None


def test_compute_clv_summary_with_closing_and_results() -> None:
    record_1 = BetRecord(
        bet_id="bet-1",
        game_id="game-1",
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
        opening_no_vig_probability=0.5,
        clv_method=CLV_METHOD,
        grading_method=GRADING_METHOD,
        closing_bookmaker="pinnacle",
        closing_line=-3.5,
        closing_american_price=-108,
        closing_implied_probability=0.5190,
        closing_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        result="win",
        result_home_score=24,
        result_away_score=17,
        result_segment_home=24,
        result_segment_away=17,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
        clv_points=0.0,
        closing_no_vig_probability=0.4952,
        clv_probability=-0.0048,
        won=True,
        roi=(100 / 110),
    )
    record_2 = BetRecord(
        bet_id="bet-2",
        game_id="game-2",
        season=2026,
        week=1,
        home_team_id="DAL",
        away_team_id="NYG",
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
        opening_no_vig_probability=0.5,
        clv_method=CLV_METHOD,
        grading_method=GRADING_METHOD,
        closing_bookmaker="pinnacle",
        closing_line=-3.5,
        closing_american_price=-112,
        closing_implied_probability=0.5286,
        closing_timestamp_utc=datetime(2026, 9, 7, 19, 30, tzinfo=UTC),
        result="loss",
        result_home_score=17,
        result_away_score=24,
        result_segment_home=17,
        result_segment_away=24,
        graded_at_utc=datetime(2026, 9, 8, 0, 0, tzinfo=UTC),
        clv_points=0.0,
        closing_no_vig_probability=0.5048,
        clv_probability=0.0048,
        won=False,
        roi=-1.0,
    )

    summary = compute_clv_summary((record_1, record_2))
    assert summary.total_bets == 2
    assert summary.bets_with_closing == 2
    assert summary.bets_graded == 2
    assert summary.mean_clv_points == 0.0
    assert summary.beat_close_count == 1
    assert summary.beat_close_rate == 0.5
    assert summary.won_count == 1
    assert summary.lost_count == 1
    assert summary.win_rate == 0.5
