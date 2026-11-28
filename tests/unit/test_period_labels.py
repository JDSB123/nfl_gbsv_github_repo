from datetime import UTC, datetime

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.features.builder import quote_open_close
from gbsv_nfl.models.baseline import _binary_cover, _binary_home_win, _binary_over
from gbsv_nfl.providers.nflverse_pbp import PeriodBoxScore


def test_first_half_labels_do_not_use_full_game_scores() -> None:
    box = PeriodBoxScore(
        provider_game_id="2024_01_NE_SEA",
        season=2024,
        week=1,
        home_team_id="SEA",
        away_team_id="NE",
        home_score_1q=7,
        away_score_1q=3,
        home_score_1h=13,
        away_score_1h=17,
        raw_payload_ref="test",
        source_quality_flags=(),
    )
    fg_home, fg_away = 27, 13
    assert _binary_home_win(box.home_score_1h, box.away_score_1h) == 0
    assert _binary_home_win(fg_home, fg_away) == 1
    assert _binary_home_win(box.home_score_1h, box.away_score_1h) != _binary_home_win(
        fg_home, fg_away
    )


def test_period_ties_are_unlabeled() -> None:
    assert _binary_home_win(10, 10) is None
    assert _binary_cover(10, 7, -3.0) is None
    assert _binary_over(10, 10, 20.0) is None


def test_period_cover_and_total_use_period_lines() -> None:
    assert _binary_cover(13, 10, -2.5) == 1
    assert _binary_cover(13, 10, -3.5) == 0
    assert _binary_over(13, 10, 22.5) == 1
    assert _binary_over(13, 10, 24.5) == 0


def test_quote_open_close_respects_segment() -> None:
    kickoff = datetime(2025, 9, 7, 17, tzinfo=UTC)
    fg = OddsObservation(
        observation_id="fg",
        game_id="game-1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        side="Seattle Seahawks",
        line=None,
        american_price=-150,
        decimal_price=1.67,
        implied_probability_raw=0.6,
        provider_timestamp_utc=kickoff.replace(hour=14),
        ingested_at_utc=kickoff,
        is_live=False,
        raw_payload_ref="test",
    )
    h1_home = fg.model_copy(
        update={
            "observation_id": "h1-home",
            "segment": Segment.FIRST_HALF,
            "decimal_price": 1.91,
            "american_price": -110,
            "implied_probability_raw": 0.52356,
        }
    )
    h1_away = h1_home.model_copy(
        update={
            "observation_id": "h1-away",
            "side": "New England Patriots",
            "decimal_price": 1.91,
            "american_price": -110,
        }
    )
    result = quote_open_close((fg, h1_home, h1_away), "SEA", "NE", segment=Segment.FIRST_HALF)
    assert result["quote_close_book"] == "pinnacle"
    assert result["quote_close_home_ml"] is not None
    fg_only = quote_open_close((fg,), "SEA", "NE", segment=Segment.FIRST_HALF)
    assert fg_only["quote_close_home_ml"] is None
