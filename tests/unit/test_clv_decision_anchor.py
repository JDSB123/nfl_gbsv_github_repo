"""CLV entry price is the price at the pick's decision time; ties are reported apart."""

from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.clv import ClvResult, clv_outcome, same_book_two_sided_clv
from gbsv_nfl.evaluation.clv_report import GameMeta, build_clv_report

KICKOFF = datetime(2026, 9, 22, 0, tzinfo=UTC)
EARLY = KICKOFF - timedelta(hours=48)  # opener: home 2.20 / away 1.70
DECISION = KICKOFF - timedelta(hours=12)
MID = KICKOFF - timedelta(hours=13)  # price at decision: home 2.00 / away 1.85
CLOSE = KICKOFF - timedelta(minutes=10)  # close: home 2.00 / away 1.85 (unchanged)


def _quote(stamp: datetime, side: str, price: float) -> OddsObservation:
    return OddsObservation(
        observation_id=f"{stamp.isoformat()}:{side}",
        game_id="g1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="book",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side=side,
        line=None,
        american_price=None,
        decimal_price=price,
        implied_probability_raw=1 / price,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw/test",
    )


OBS = (
    _quote(EARLY, "IND", 2.20),
    _quote(EARLY, "BAL", 1.70),
    _quote(MID, "IND", 2.00),
    _quote(MID, "BAL", 1.85),
    _quote(CLOSE, "IND", 2.00),
    _quote(CLOSE, "BAL", 1.85),
)


def _clv(entry: datetime | None, observations: tuple[OddsObservation, ...] = OBS) -> ClvResult:
    return same_book_two_sided_clv(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        bookmaker="book",
        home_team_id="IND",
        away_team_id="BAL",
        kickoff_utc=KICKOFF,
        selection_side="home",
        entry_as_of_utc=entry,
    )


def test_entry_is_latest_snapshot_at_or_before_decision_not_the_opener() -> None:
    legacy = _clv(None)
    anchored = _clv(DECISION)
    # Legacy compares the 48h-old opener with the close: market drift credited as a beat.
    assert legacy.entry_anchor == "earliest_snapshot"
    assert legacy.open_timestamp_utc == EARLY.isoformat()
    assert legacy.clv_outcome == "beat"
    # Anchored: the pick got the 13h price, which is the closing price: a tie.
    assert anchored.entry_anchor == "decision_time"
    assert anchored.open_timestamp_utc == MID.isoformat()
    assert anchored.signed_clv == pytest.approx(0.0, abs=1e-12)
    assert anchored.clv_outcome == "tie" and anchored.beat_close is False


def test_no_snapshot_before_decision_is_unavailable() -> None:
    result = _clv(EARLY - timedelta(hours=1))
    assert result.available is False
    assert result.reason is not None and "at or before the decision time" in result.reason


def test_no_snapshot_after_decision_is_unavailable() -> None:
    result = _clv(CLOSE + timedelta(minutes=5))
    assert result.available is False
    assert result.reason is not None and "no snapshot after the decision time" in result.reason


def test_naive_decision_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="entry_as_of_utc must be timezone-aware"):
        _clv(datetime(2026, 9, 21, 12))


def test_outcome_buckets() -> None:
    assert (clv_outcome(0.01), clv_outcome(0.0), clv_outcome(-0.01)) == ("beat", "tie", "lose")


def test_report_counts_ties_separately_and_records_anchor() -> None:
    predictions = [{"game_id": "g1", "target": "home_win", "side": "home"}]
    anchored = build_clv_report(
        predictions, {"g1": GameMeta("IND", "BAL", KICKOFF, entry_as_of_utc=DECISION)}, OBS
    )
    assert anchored.entry_anchor == "decision_time"
    assert (anchored.beat_close_games, anchored.tie_close_games) == (0, 1)
    assert anchored.lose_close_games == 0 and anchored.beat_rate_excluding_ties is None
    assert anchored.beat_close_rate == 0.0  # pre-registered definition unchanged
    legacy = build_clv_report(predictions, {"g1": GameMeta("IND", "BAL", KICKOFF)}, OBS)
    assert legacy.entry_anchor == "earliest_snapshot" and legacy.beat_close_games == 1


def test_entry_ignores_a_quote_ingested_after_the_decision() -> None:
    # The 13h price was only ingested 1h after the decision: the picker could not see
    # it, so the entry falls back to the opener the picker could see.
    late = tuple(
        q.model_copy(update={"ingested_at_utc": DECISION + timedelta(hours=1)})
        if q.provider_timestamp_utc == MID
        else q
        for q in OBS
    )
    result = _clv(DECISION, late)
    assert result.entry_anchor == "decision_time"
    assert result.open_timestamp_utc == EARLY.isoformat()


def test_cells_record_their_entry_anchor_and_decision_gap_reason() -> None:
    from gbsv_nfl.evaluation.clv_report import REASON_NO_DECISION_SNAPSHOT

    predictions = [{"game_id": "g1", "target": "home_win", "side": "home"}]
    report = build_clv_report(
        predictions, {"g1": GameMeta("IND", "BAL", KICKOFF, entry_as_of_utc=DECISION)}, OBS
    )
    cell = next(c for c in report.cells if c.segment == "FG" and c.market == "moneyline")
    assert cell.entry_anchor == "decision_time"
    gap = build_clv_report(
        predictions,
        {"g1": GameMeta("IND", "BAL", KICKOFF, entry_as_of_utc=EARLY - timedelta(hours=1))},
        OBS,
    )
    assert gap.unavailable_reasons == {REASON_NO_DECISION_SNAPSHOT: 1}


def test_walk_forward_rows_featurized_at_kickoff_keep_the_legacy_measure() -> None:
    from gbsv_nfl.cli import _game_meta_from_feature_rows

    rows: list[dict[str, object]] = [
        {  # historical walk-forward row: feature_as_of == kickoff
            "game_id": "hist",
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "kickoff_utc": KICKOFF.isoformat(),
            "feature_as_of_utc": KICKOFF.isoformat(),
        },
        {  # live row decided 12h before kickoff
            "game_id": "live",
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "kickoff_utc": KICKOFF.isoformat(),
            "feature_as_of_utc": DECISION.isoformat(),
        },
    ]
    meta = _game_meta_from_feature_rows(rows)
    assert meta["hist"].entry_as_of_utc is None
    assert meta["live"].entry_as_of_utc == DECISION
    # The historical game still scores (legacy, labelled), instead of disappearing.
    report = build_clv_report(
        [{"game_id": "hist", "target": "home_win", "side": "home"}], {"hist": meta["hist"]},
        tuple(q.model_copy(update={"game_id": "hist"}) for q in OBS),
    )
    assert report.games_scored == 1 and report.entry_anchor == "earliest_snapshot"


def test_legacy_beat_count_stays_strictly_positive_like_the_promotion_gate() -> None:
    from gbsv_nfl.evaluation.clv_report import _outcome_counts

    legacy, beat, tie, lose, ex_ties = _outcome_counts([5e-10, 0.0, -0.01, 0.02])
    assert legacy == 2  # 5e-10 and 0.02: same predicate as models/quality.py (> 0)
    assert (beat, tie, lose) == (1, 2, 1)  # tolerance split is reporting only
    assert ex_ties == 0.5
