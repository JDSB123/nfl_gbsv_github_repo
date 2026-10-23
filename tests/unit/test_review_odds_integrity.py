"""Test-only synthetic regressions for the October 19 quote and ledger review."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.market_quotes import (
    MarketQuoteUnavailable,
    TwoSidedConsensus,
    consensus_for_cell,
)
from gbsv_nfl.pipeline.board_preview import no_vig
from gbsv_nfl.pipeline.board_preview_segments import _market
from gbsv_nfl.pricing.odds import american_to_decimal
from gbsv_nfl.props.rec_yds_over import (
    CLV_METHOD as PROP_CLV_METHOD,
)
from gbsv_nfl.props.rec_yds_over import (
    PRICING_VERSION,
    attach_matched_clv,
    executable_offer,
    implied,
    median_price,
    summarize,
)
from gbsv_nfl.tracking.closing import attach_closing_lines
from gbsv_nfl.tracking.grading import _grade_bet, grade_game_bets
from gbsv_nfl.tracking.ledger import (
    CLV_METHOD,
    GRADING_METHOD,
    BetRecord,
    BetRecordStore,
    compute_clv_summary,
)

KICKOFF = datetime(2026, 10, 20, 0, 0, tzinfo=UTC)
NOW = KICKOFF - timedelta(hours=1)
CLOSE = KICKOFF - timedelta(minutes=15)


def _obs(
    side: str,
    line: float | None,
    *,
    ts: datetime = CLOSE,
    book: str = "test_book",
    price: int = -110,
    market: Market = Market.SPREAD,
    raw: str = "test-only/raw",
    flags: tuple[str, ...] = (),
) -> OddsObservation:
    decimal = american_to_decimal(price)
    return OddsObservation(
        observation_id=f"test-only:{book}:{side}:{line}:{ts}:{raw}",
        game_id="test-only-game",
        provider="test-only-provider",
        provider_event_id="test-only-event",
        bookmaker=book,
        segment=Segment.FULL_GAME,
        market=market,
        side=side,
        line=line,
        american_price=price,
        decimal_price=decimal,
        implied_probability_raw=1 / decimal,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=False,
        raw_payload_ref=raw,
        source_quality_flags=flags,
    )


def _consensus(observations: list[OddsObservation]) -> TwoSidedConsensus | MarketQuoteUnavailable:
    return consensus_for_cell(
        tuple(observations),
        game_id="test-only-game",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        home_team_id="SEA",
        away_team_id="DEN",
        as_of_utc=CLOSE,
        kickoff_utc=KICKOFF,
        max_quote_age_hours=8,
        line=-3.0,
    )


def _record(**changes: Any) -> BetRecord:
    record = BetRecord(
        bet_id="test-only-bet",
        game_id="test-only-game",
        season=2026,
        week=7,
        home_team_id="SEA",
        away_team_id="DEN",
        kickoff_utc=KICKOFF,
        segment="FG",
        market="spread",
        published_at_utc=KICKOFF - timedelta(hours=24),
        model_probability=0.55,
        model_family="test-only",
        bookmaker="test_book",
        line=-3.0,
        american_price=-110,
        implied_probability_book=110 / 210,
        edge=0.03,
        stake_policy="PASS",
        stake_amount=None,
        stake_type="paper",
        block_reason="test-only",
        selection_side="home",
        opening_no_vig_probability=0.5,
    )
    return replace(record, **changes)


def _attach(tmp_path: Path, observations: list[OddsObservation]) -> int:
    return attach_closing_lines(
        tmp_path,
        observations,
        game_id="test-only-game",
        kickoff_utc=KICKOFF,
        home_team_id="SEA",
        away_team_id="DEN",
    )


def test_mixed_time_sides_are_not_a_current_two_sided_market() -> None:
    assert isinstance(
        _consensus(
            [
                _obs("SEA", -3),
                _obs("DEN", 3, ts=CLOSE - timedelta(hours=5)),
            ]
        ),
        MarketQuoteUnavailable,
    )


@pytest.mark.parametrize("flags", [(), ("MALFORMED_ONE_SIDED_MARKET",)])
def test_latest_one_sided_snapshot_does_not_revive_previous_complete_pair(
    flags: tuple[str, ...],
) -> None:
    old = CLOSE - timedelta(hours=2)
    result = _consensus(
        [
            _obs("SEA", -3, ts=old),
            _obs("DEN", 3, ts=old),
            _obs("SEA", -3, flags=flags),
        ]
    )
    assert isinstance(result, MarketQuoteUnavailable)


def test_same_timestamp_different_raw_responses_do_not_form_a_pair() -> None:
    assert isinstance(
        _consensus(
            [
                _obs("SEA", -3, raw="test-only/a"),
                _obs("DEN", 3, raw="test-only/b"),
            ]
        ),
        MarketQuoteUnavailable,
    )


def test_conflicting_same_side_quotes_do_not_depend_on_input_order() -> None:
    quotes = [_obs("SEA", -3), _obs("SEA", -3, price=-150), _obs("DEN", 3)]
    for observations in (quotes, list(reversed(quotes))):
        assert isinstance(_consensus(observations), MarketQuoteUnavailable)


def test_consensus_freshness_is_oldest_contributor_and_preserves_book_times() -> None:
    older = CLOSE - timedelta(hours=2)
    result = _consensus(
        [
            _obs("SEA", -3, book="a"),
            _obs("DEN", 3, book="a"),
            _obs("SEA", -3, book="b", ts=older),
            _obs("DEN", 3, book="b", ts=older),
        ]
    )
    assert isinstance(result, TwoSidedConsensus)
    assert result.quote_asof_utc == older
    assert dict(result.book_quote_asof_utc) == {"a": CLOSE, "b": older}


def test_preview_does_not_manufacture_vig_from_a_single_price() -> None:
    assert no_vig(-110, None) == (None, None)
    quote = _market(
        [_obs("SEA", -3)],
        Market.SPREAD,
        "SEA",
        "DEN",
        {"line": -3.0, "american_price": -110, "bookmaker": "test_book"},
    )
    assert quote is not None and quote["price_a"] == -110
    assert quote["prob_a"] is None
    assert quote["method"] == "one_sided_quote"


@pytest.mark.parametrize("reverse", [False, True])
def test_closing_spread_keeps_selected_side_and_positive_beat_close(
    tmp_path: Path, reverse: bool
) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(),))
    quotes = [_obs("SEA", -4), _obs("DEN", 4)]
    assert _attach(tmp_path, list(reversed(quotes)) if reverse else quotes) == 1
    record = store.all()[0]
    assert record.closing_line == -4
    assert record.clv_points == 1
    assert record.clv_probability is None  # moved line is not a price-equivalent comparison
    assert record.clv_method == CLV_METHOD


@pytest.mark.parametrize(
    "side,market,line,close_line,quotes",
    [
        ("away", "spread", 4.0, 3.0, [("SEA", -3.0), ("DEN", 3.0)]),
        ("over", "total", 44.0, 45.0, [("Over", 45.0), ("Under", 45.0)]),
        ("under", "total", 45.0, 44.0, [("Over", 44.0), ("Under", 44.0)]),
    ],
)
def test_points_clv_positive_for_better_away_over_and_under_entry(
    tmp_path: Path,
    side: str,
    market: str,
    line: float,
    close_line: float,
    quotes: list[tuple[str, float]],
) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(selection_side=side, market=market, line=line),))
    assert _attach(tmp_path, [_obs(s, value, market=Market(market)) for s, value in quotes]) == 1
    assert store.all()[0].clv_points == 1
    assert store.all()[0].closing_line == close_line


@pytest.mark.parametrize(
    "quotes",
    [
        [_obs("DEN", 3)],
        [_obs("SEA", -3, book="other_book"), _obs("DEN", 3, book="other_book")],
        [_obs("SEA", -3), _obs("DEN", 3, ts=CLOSE - timedelta(minutes=10))],
    ],
)
def test_closing_never_substitutes_a_side_book_or_timestamp(
    tmp_path: Path, quotes: list[OddsObservation]
) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(),))
    assert _attach(tmp_path, quotes) == 0
    assert store.all()[0].clv_probability is None


def test_probability_clv_uses_same_book_two_sided_no_vig_at_same_line(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(),))
    assert _attach(tmp_path, [_obs("SEA", -3, price=-150), _obs("DEN", 3, price=130)]) == 1
    record = store.all()[0]
    expected = (150 / 250) / ((150 / 250) + (100 / 230)) - 0.5
    assert record.clv_probability == pytest.approx(expected)
    assert record.clv_points == 0


def test_legacy_missing_side_stays_explicitly_unavailable(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(selection_side=None, clv_points=7.0, won=True, result="win"),))
    assert _attach(tmp_path, [_obs("SEA", -3), _obs("DEN", 3)]) == 0
    assert grade_game_bets(tmp_path, game_id="test-only-game", fg_home=21, fg_away=17) == 0
    legacy = store.all()[0]
    assert "not recorded" in legacy.to_dict()["clv_unavailable_reason"]
    assert "not recorded" in legacy.to_dict()["grading_unavailable_reason"]
    summary = compute_clv_summary((legacy,))
    assert summary.mean_clv_points is None
    assert summary.win_rate is None


@pytest.mark.parametrize(
    "market,side,line,home,away,expected",
    [
        (Market.SPREAD, "away", 3.0, 20, 21, ("win", True)),
        (Market.MONEYLINE, "away", None, 20, 21, ("win", True)),
        (Market.TOTAL, "under", 42.5, 20, 21, ("win", True)),
        (Market.HOME_TEAM_TOTAL, "under", 20.5, 20, 21, ("win", True)),
        (Market.AWAY_TEAM_TOTAL, "under", 21.5, 20, 21, ("win", True)),
        (Market.TOTAL, "under", 41.0, 20, 21, ("push", None)),
    ],
)
def test_grading_honors_selected_side(
    market: Market,
    side: str,
    line: float | None,
    home: int,
    away: int,
    expected: tuple[str, bool | None],
) -> None:
    assert _grade_bet(market, line, home, away, selection_side=side) == expected


def test_result_update_preserves_side_and_closing_provenance(tmp_path: Path) -> None:
    store = BetRecordStore(tmp_path)
    store.persist((_record(selection_side="away", line=3.0),))
    assert _attach(tmp_path, [_obs("SEA", -3), _obs("DEN", 3)]) == 1
    assert grade_game_bets(tmp_path, game_id="test-only-game", fg_home=20, fg_away=21) == 1
    record = store.all()[0]
    assert record.won is True
    assert record.selection_side == "away"
    assert record.clv_method == CLV_METHOD
    assert record.grading_method == GRADING_METHOD


def test_prop_consensus_crosses_american_sign_boundary_in_probability_space() -> None:
    consensus = median_price([-300, 110])
    assert implied(consensus) == pytest.approx((0.75 + 100 / 210) / 2)
    assert consensus != -100


def test_prop_actionable_price_is_an_offered_book_price() -> None:
    offer = executable_offer(
        {
            "Over": {"40.5": {"a": -300, "b": 110, "one_sided": 500}},
            "Under": {"40.5": {"a": 200, "b": -130}},
        },
        "Over",
        "40.5",
        {"a", "b", "one_sided"},
    )
    assert offer is not None
    assert offer["best_book"] == "b"
    assert offer["price"] == offer["books"]["b"] == 110
    assert offer["consensus_price"] != offer["price"]
    assert "one_sided" not in offer["books"]


def _prop_pick(book: str = "b") -> dict[str, Any]:
    return {
        "side": "Under",
        "player": "Test Only Player",
        "line": 4.5,
        "price": -150,
        "opening_opposite_price": 130,
        "best_book": book,
        "price_method": "book_offer",
        "pricing_version": PRICING_VERSION,
        "priced_at_utc": (KICKOFF - timedelta(hours=24)).isoformat(),
        "kickoff_utc": KICKOFF.isoformat(),
        "implied_prob": 0.6,
        "status": "won",
    }


def _prop_close(line: str = "4.5", *, closed: datetime = CLOSE) -> dict[str, Any]:
    return {
        "close": {
            "snap_utc": closed.isoformat(),
            "lines": {
                "Test Only Player": {"Under": {line: {"b": -150}}, "Over": {line: {"b": 130}}},
            },
        }
    }


def test_prop_book_composition_change_cannot_create_clv() -> None:
    pick = _prop_pick()
    pick["books"] = {"a": -110, "b": -150}  # A disappears; B's pair is unchanged.
    attach_matched_clv(pick, _prop_close())
    assert pick["clv"] == 0
    assert pick["clv_book"] == "b"
    assert pick["clv_method"] == PROP_CLV_METHOD
    disappeared = _prop_pick("a")
    attach_matched_clv(disappeared, _prop_close())
    assert "clv" not in disappeared
    assert disappeared["clv_unavailable_reason"]


@pytest.mark.parametrize("quotes", [_prop_close("5.5"), _prop_close(closed=KICKOFF), {}])
def test_prop_changed_line_post_kickoff_or_missing_close_has_no_clv(quotes: dict[str, Any]) -> None:
    pick = _prop_pick()
    attach_matched_clv(pick, quotes)
    assert "clv" not in pick
    assert pick["clv_unavailable_reason"]


def test_prop_tracker_excludes_legacy_unverified_price_and_clv() -> None:
    legacy = {"status": "won", "implied_prob": 0.5, "clv": 0.9}
    current = _prop_pick()
    attach_matched_clv(current, _prop_close())
    summary = summarize([legacy, current])
    assert summary["graded"] == 1
    assert summary["legacy_graded_excluded"] == 1
    assert summary["clv_count"] == 1
    assert summary["clv_mean"] == 0


def test_prediction_and_publisher_preserve_selected_quote_identity(tmp_path: Path) -> None:
    from gbsv_nfl.domain.models import CanonicalGame, GameStatus
    from gbsv_nfl.evaluation.predictions import build_prediction_cells
    from gbsv_nfl.tracking.publisher import publish_board_to_ledger

    game = CanonicalGame(
        game_id="test-only-game",
        season=2026,
        season_type="REG",
        week=7,
        scheduled_start_utc=KICKOFF,
        home_team_id="SEA",
        away_team_id="DEN",
        status=GameStatus.SCHEDULED,
        created_at_utc=NOW,
        updated_at_utc=NOW,
    )
    quotes = [_obs("SEA", -3, ts=NOW), _obs("DEN", 3, ts=NOW)]
    cells = build_prediction_cells(game, quotes, as_of_utc=NOW)
    spread = next(
        cell for cell in cells if cell.segment is Segment.FULL_GAME and cell.market is Market.SPREAD
    )
    assert spread.selection_side == "home"
    assert spread.opposite_american_price == -110
    assert spread.quote_observation_id == quotes[0].observation_id
    assert spread.provenance == (quotes[0].raw_payload_ref, quotes[0].observation_id)
    payload = {
        "games": [
            {
                "game": {
                    "game_id": game.game_id,
                    "season": game.season,
                    "week": game.week,
                    "home_team_id": "SEA",
                    "away_team_id": "DEN",
                    "kickoff_utc": KICKOFF.isoformat(),
                },
                "cells": [spread.model_dump(mode="json")],
            }
        ]
    }
    assert publish_board_to_ledger(payload, tmp_path, now_utc=NOW) == (1, 0)
    record = BetRecordStore(tmp_path).all()[0]
    assert record.selection_side == "home"
    assert record.opening_no_vig_probability == 0.5
    assert record.quote_observation_id == quotes[0].observation_id
    assert record.quote_timestamp_utc == NOW


def test_prediction_does_not_pair_old_opposite_or_relabel_away_as_home() -> None:
    from gbsv_nfl.domain.models import AvailabilityStatus, CanonicalGame, GameStatus
    from gbsv_nfl.evaluation.predictions import build_prediction_cells

    game = CanonicalGame(
        game_id="test-only-game",
        season=2026,
        season_type="REG",
        week=7,
        scheduled_start_utc=KICKOFF,
        home_team_id="SEA",
        away_team_id="DEN",
        status=GameStatus.SCHEDULED,
        created_at_utc=NOW,
        updated_at_utc=NOW,
    )
    quotes = [_obs("SEA", -3, ts=NOW), _obs("DEN", 3, ts=NOW - timedelta(hours=2))]
    cells = build_prediction_cells(game, quotes, as_of_utc=NOW)
    spread = next(
        cell for cell in cells if cell.segment is Segment.FULL_GAME and cell.market is Market.SPREAD
    )
    assert spread.opposite_american_price is None
    away_only = build_prediction_cells(game, quotes[1:], as_of_utc=NOW)
    spread = next(
        cell
        for cell in away_only
        if cell.segment is Segment.FULL_GAME and cell.market is Market.SPREAD
    )
    assert spread.availability is AvailabilityStatus.UNAVAILABLE
    assert spread.line is None
    assert spread.selection_side is None


def test_prop_repricing_preserves_audit_and_excludes_started_legacy_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gbsv_nfl.props.rec_yds_over import _reprice_unstarted_games, _Store

    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    store = _Store(tmp_path)
    started = {
        "game_id": "started",
        "kickoff_utc": (NOW - timedelta(hours=3)).isoformat(),
        "clv": 0.7,
    }
    upcoming = {"game_id": "upcoming", "kickoff_utc": KICKOFF.isoformat()}
    ledger: dict[str, Any] = {
        "pricing_version": 2,
        "games_priced": {"started": "old", "upcoming": "old"},
        "picks": {"started-pick": started, "upcoming-pick": upcoming},
    }
    assert _reprice_unstarted_games(store, ledger, 2026, NOW)
    audit = store.get("props/rec_yds_over/audit/ledger_2026_pricing_v2.json")
    assert audit is not None
    assert audit["picks"]["started-pick"]["clv"] == 0.7
    assert ledger["picks"]["started-pick"]["legacy_clv"] == 0.7
    assert "clv" not in ledger["picks"]["started-pick"]
    assert "upcoming-pick" in ledger["superseded_v2"]
    assert "upcoming" not in ledger["games_priced"]
    assert ledger["pricing_version"] == PRICING_VERSION


def test_production_card_uses_board_book_line_and_actual_price_not_modal_consensus() -> None:
    from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
    from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
    from gbsv_nfl.evaluation.picks import CellConfig, _build_regression_pick_row
    from gbsv_nfl.evaluation.stats_card_source import STATS_SOURCE
    from gbsv_nfl.models.quality import CLV_CANDIDATE_QUALITY
    from gbsv_nfl.providers.nflverse import NflverseScheduleRecord

    game = CanonicalGame(
        game_id="test-only-game",
        season=2026,
        season_type="REG",
        week=7,
        home_team_id="SEA",
        away_team_id="DEN",
        scheduled_start_utc=KICKOFF,
        status=GameStatus.SCHEDULED,
        created_at_utc=NOW,
        updated_at_utc=NOW,
    )
    record = NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            game_id=game.game_id,
            provider="test-only",
            provider_event_id="test-only-event",
            first_seen_at_utc=NOW,
            last_seen_at_utc=NOW,
            method="test-only",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            venue_id="test-only-venue",
            source="test-only",
            source_venue_id="test-only-venue",
            source_venue_name="Test Venue",
            roof=RoofType.OUTDOORS,
            observed_for_game_id=game.game_id,
            observed_at_utc=NOW,
        ),
        source_gameday="2026-10-19",
        source_gametime="20:00",
        source_timezone="America/New_York",
        is_neutral_site=False,
        home_rest=7,
        away_rest=7,
        div_game=False,
        surface="grass",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="test-only-row",
        raw_payload_ref="test-only/raw",
        source_quality_flags=(),
    )
    prediction = {
        "model_kind": "regression",
        "mu": 8.0,
        "sigma": 10.0,
        "projection_source": STATS_SOURCE,
        "line_used": -3.0,
        "board_quote": {
            "bookmaker": "pinnacle",
            "line": -3.0,
            "primary_price": -150,
            "secondary_price": 130,
            "quote_asof_utc": NOW.isoformat(),
        },
    }
    quotes = [
        _obs("SEA", -3, ts=NOW, book="pinnacle", price=-150),
        _obs("DEN", 3, ts=NOW, book="pinnacle", price=130),
    ]
    for book in ("a", "b", "c"):
        quotes.extend([_obs("SEA", -2.5, ts=NOW, book=book), _obs("DEN", 2.5, ts=NOW, book=book)])
    row = _build_regression_pick_row(
        {},
        record=record,
        feature={},
        prediction=prediction,
        observations=tuple(quotes),
        now=CLOSE,
        config=CellConfig("FG", "spread", "home_cover", "home_away"),
        max_quote_age_hours=8,
        unlock_staking=False,
        model_quality=CLV_CANDIDATE_QUALITY,
    )
    assert row["line_used"] == -3.0
    assert row["line_source"] == "board_displayed_quote"
    assert row["selected_bookmaker"] == "pinnacle"
    assert row["selected_price"] == -150
    assert row["selected_price_source"] == "displayed_book_offer"
    assert row["selected_price_is_executable"] is True
    assert row["market_books"] == ["pinnacle"]
    assert row["p_market_home_no_vig"] == pytest.approx(0.6 / (0.6 + 100 / 230), abs=1e-6)


def test_production_card_blocks_a_board_quote_superseded_by_a_new_snapshot() -> None:
    from types import SimpleNamespace

    from gbsv_nfl.evaluation.picks import CellConfig, _quote_for_prediction
    from gbsv_nfl.evaluation.stats_card_source import STATS_SOURCE

    game = SimpleNamespace(
        game_id="test-only-game",
        home_team_id="SEA",
        away_team_id="DEN",
        scheduled_start_utc=KICKOFF,
    )
    prediction = {
        "projection_source": STATS_SOURCE,
        "board_quote": {
            "bookmaker": "pinnacle",
            "line": -3.0,
            "primary_price": -110,
            "secondary_price": -110,
            "quote_asof_utc": NOW.isoformat(),
        },
    }
    quotes = [
        _obs("SEA", -3, ts=NOW, book="pinnacle"),
        _obs("DEN", 3, ts=NOW, book="pinnacle"),
        _obs("SEA", -3, ts=CLOSE, book="pinnacle", price=-120),
        _obs("DEN", 3, ts=CLOSE, book="pinnacle", price=100),
    ]
    result = _quote_for_prediction(
        tuple(quotes),
        prediction=prediction,
        game=game,
        config=CellConfig("FG", "spread", "home_cover", "home_away"),
        now=CLOSE,
        max_quote_age_hours=8,
        research_line=None,
    )
    assert isinstance(result, MarketQuoteUnavailable)
    assert "newer bookmaker snapshot moved the price" in result.reason


def test_ledger_profit_weights_each_graded_stake_and_excludes_pending_stakes() -> None:
    winner = _record(
        bet_id="winner",
        game_id="winner-game",
        result="win",
        won=True,
        roi=1.0,
        stake_amount=2.0,
        grading_method=GRADING_METHOD,
    )
    loser = _record(
        bet_id="loser",
        game_id="loser-game",
        result="loss",
        won=False,
        roi=-1.0,
        stake_amount=1.0,
        grading_method=GRADING_METHOD,
    )
    pending = _record(bet_id="pending", game_id="pending-game", stake_amount=100.0)
    summary = compute_clv_summary((winner, loser, pending))
    assert summary.total_staked == 3.0
    assert summary.total_profit == 1.0
    assert summary.roi == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "layer_name", ["rec_yds_over", "solo_tackles_under", "tackles_assists_under"]
)
def test_prop_capture_retains_both_sides_and_provider_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer_name: str
) -> None:
    import importlib
    from types import SimpleNamespace

    from gbsv_nfl.props.rec_yds_over import _Store

    layer = importlib.import_module(f"gbsv_nfl.props.{layer_name}")
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    captured = KICKOFF - timedelta(hours=24)
    provider_time = captured - timedelta(minutes=1)
    record = SimpleNamespace(
        game=SimpleNamespace(
            game_id="test-only-game",
            scheduled_start_utc=KICKOFF,
            season=2026,
            week=7,
            home_team_id="SEA",
            away_team_id="DEN",
        )
    )
    payload = {
        "id": "test-only-provider-event",
        "bookmakers": [
            {
                "key": "draftkings",
                "markets": [
                    {
                        "key": layer.MARKET,
                        "last_update": provider_time.isoformat(),
                        "outcomes": [
                            {
                                "description": "Test Player",
                                "name": "Over",
                                "point": 6.5,
                                "price": 1.8,
                            },
                            {
                                "description": "Test Player",
                                "name": "Under",
                                "point": 6.5,
                                "price": 2.0,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    store = _Store(tmp_path)
    assert layer.record_quotes(store, record, payload, captured) == "t24"
    document = store.get(f"{layer.PREFIX}/quotes/test-only-game.json")
    assert document is not None
    snapshot = document["t24"]
    sides = snapshot["lines"]["Test Player"]
    assert sides["Over"]["6.5"]["draftkings"] == -125.0
    assert sides["Under"]["6.5"]["draftkings"] == 100.0
    assert snapshot["provider_event_id"] == payload["id"]
    assert snapshot["book_timestamps_utc"]["draftkings"] == provider_time.isoformat()
    assert snapshot["snap_utc"] == captured.isoformat()
    assert len(snapshot["raw_payload_sha256"]) == 64


def test_prop_fresh_capture_cannot_relabel_stale_provider_odds_as_closing() -> None:
    pick = _prop_pick()
    quotes = _prop_close()
    quotes["close"]["book_timestamps_utc"] = {"b": (KICKOFF - timedelta(hours=24)).isoformat()}
    attach_matched_clv(pick, quotes)
    assert "clv" not in pick
    assert "outside the closing window" in pick["clv_unavailable_reason"]


def test_prop_closing_quote_must_match_original_provider_event() -> None:
    pick = _prop_pick()
    pick["quote_provider_event_id"] = "test-only-original"
    quotes = _prop_close()
    quotes["close"]["provider_event_id"] = "test-only-another-event"
    attach_matched_clv(pick, quotes)
    assert "clv" not in pick
    assert "event differs" in pick["clv_unavailable_reason"]
