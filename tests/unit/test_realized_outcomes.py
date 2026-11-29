"""Realized-outcome source for research pick grading (nflverse schedule + pbp).

All games, scores and play-by-play rows below are synthetic TEST FIXTURES. They are not
production data and are never written anywhere outside pytest's tmp_path.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest

from gbsv_nfl.canonical.events import canonical_scheduled_game_id
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.grading import GradeResult
from gbsv_nfl.evaluation.pick_grading import grade_loaded_leans
from gbsv_nfl.evaluation.realized_outcomes import (
    OUTCOME_SOURCE,
    REASON_AMBIGUOUS_PBP,
    REASON_CONFLICTING_SCHEDULE,
    REASON_INCONSISTENT,
    REASON_NO_PBP,
    REASON_NO_Q1_END,
    REASON_PBP_FETCH_FAILED,
    REASON_PBP_TEAMS,
    build_realized_outcomes,
    load_realized_outcomes,
    nfl_season_for_kickoff,
    outcome_join_diagnostics,
    seasons_for_leans,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_pbp import PeriodBoxScore, normalize_pbp_csv

KICKOFF = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)


def _game_id(home: str, away: str, week: int = 5) -> str:
    return canonical_scheduled_game_id(
        season=2026, season_type="REG", week=week, home_team=home, away_team=away
    )


def _schedule(
    home: str,
    away: str,
    *,
    provider_event_id: str,
    home_score: int | None,
    away_score: int | None,
    week: int = 5,
    kickoff: datetime = KICKOFF,
) -> NflverseScheduleRecord:
    """TEST FIXTURE schedule record (only the fields the outcome source reads)."""
    final = home_score is not None and away_score is not None
    game = CanonicalGame(
        game_id=_game_id(home, away, week),
        season=2026,
        season_type="REG",
        week=week,
        scheduled_start_utc=kickoff,
        home_team_id=home,
        away_team_id=away,
        status=GameStatus.FINAL if final else GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
    )
    return cast(
        NflverseScheduleRecord,
        SimpleNamespace(
            game=game,
            provider_mapping=SimpleNamespace(provider_event_id=provider_event_id),
            home_score=home_score,
            away_score=away_score,
            raw_payload_ref="test-fixture/schedule.csv",
        ),
    )


# TEST FIXTURE play-by-play rows: end-of-quarter scores for two synthetic games.
PBP_CSV = (
    b"game_id,season,week,qtr,play_id,total_home_score,total_away_score,"
    b"home_team,away_team,quarter_end\n"
    b"2026_05_PHI_CHI,2026,5,1,40,7,0,CHI,PHI,1\n"
    b"2026_05_PHI_CHI,2026,5,2,90,10,7,CHI,PHI,1\n"
    b"2026_05_PHI_CHI,2026,5,4,300,27,7,CHI,PHI,1\n"
    b"2026_05_DAL_NYG,2026,5,1,30,3,0,NYG,DAL,0\n"
    b"2026_05_DAL_NYG,2026,5,2,80,3,14,NYG,DAL,1\n"
)


def _boxes() -> tuple[PeriodBoxScore, ...]:
    return normalize_pbp_csv(PBP_CSV, season=2026, raw_payload_ref="test-fixture/pbp.csv")


def test_fg_from_schedule_and_periods_from_pbp_keyed_by_canonical_id() -> None:
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)
    realized = build_realized_outcomes([chi], _boxes(), seasons=[2026])
    outcome = realized.outcomes[_game_id("CHI", "PHI")]
    assert (outcome.fg_home, outcome.fg_away) == (27, 7)
    assert (outcome.h1_home, outcome.h1_away) == (10, 7)
    assert (outcome.q1_home, outcome.q1_away) == (7, 0)
    assert realized.source == OUTCOME_SOURCE
    assert realized.segment_available == {"FG": 1, "1H": 1, "1Q": 1}
    assert realized.kickoffs_utc[outcome.game_id] == KICKOFF
    summary = realized.summary()
    assert summary["providers"] == {"FG": "nflverse", "1H": "nflverse_pbp", "1Q": "nflverse_pbp"}
    assert "test-fixture/pbp.csv" in cast(list[str], summary["raw_payload_refs"])


def test_missing_quarter_end_stays_missing_never_filled_from_final() -> None:
    nyg = _schedule("NYG", "DAL", provider_event_id="2026_05_DAL_NYG", home_score=17, away_score=20)
    realized = build_realized_outcomes([nyg], _boxes())
    outcome = realized.outcomes[_game_id("NYG", "DAL")]
    assert (outcome.q1_home, outcome.q1_away) == (None, None)
    assert (outcome.h1_home, outcome.h1_away) == (3, 14)
    assert realized.segment_missing_reasons["1Q"] == {REASON_NO_Q1_END: 1}
    assert realized.segment_missing_reasons["1H"] == {}


def test_no_pbp_team_mismatch_and_ambiguous_boxes_are_reasons() -> None:
    no_box = _schedule("GB", "MIN", provider_event_id="2026_05_MIN_GB", home_score=21, away_score=3)
    # The provider id matches a box whose teams are reversed: never joined.
    swapped = _schedule(
        "PHI", "CHI", provider_event_id="2026_05_PHI_CHI", home_score=7, away_score=27, week=6
    )
    realized = build_realized_outcomes([no_box, swapped], _boxes())
    assert realized.outcomes[_game_id("GB", "MIN")].h1_home is None
    assert realized.outcomes[_game_id("PHI", "CHI", week=6)].q1_home is None
    assert realized.segment_missing_reasons["1H"] == {REASON_NO_PBP: 1, REASON_PBP_TEAMS: 1}

    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)
    doubled = build_realized_outcomes([chi], _boxes() + _boxes())
    assert doubled.segment_missing_reasons["1Q"] == {REASON_AMBIGUOUS_PBP: 1}


def test_period_score_above_final_is_rejected_not_repaired() -> None:
    # Final 9-7 is below the pbp half-time 10-7: the half and quarter are rejected.
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=9, away_score=7)
    realized = build_realized_outcomes([chi], _boxes())
    outcome = realized.outcomes[_game_id("CHI", "PHI")]
    assert outcome.h1_home is None and outcome.fg_home == 9
    assert outcome.q1_home == 7  # 7-0 is still consistent with the final
    assert realized.segment_missing_reasons["1H"] == {REASON_INCONSISTENT: 1}


def test_duplicate_schedule_rows_identical_count_once_conflicting_stay_missing() -> None:
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)
    realized = build_realized_outcomes([chi, chi], _boxes(), seasons=[2026])
    assert realized.schedule_games == 1 and realized.final_games == 1
    assert realized.segment_available == {"FG": 1, "1H": 1, "1Q": 1}

    revised = _schedule(
        "CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=24, away_score=7
    )
    for rows in ([chi, revised], [revised, chi]):
        conflicted = build_realized_outcomes(rows, _boxes(), seasons=[2026])
        game_id = _game_id("CHI", "PHI")
        assert game_id not in conflicted.outcomes
        assert conflicted.game_status[game_id] == "conflicting_schedule_rows"
        assert conflicted.schedule_games == 1 and conflicted.final_games == 0
        for segment in ("FG", "1H", "1Q"):
            assert conflicted.segment_missing_reasons[segment] == {REASON_CONFLICTING_SCHEDULE: 1}


def test_unplayed_game_has_no_outcome_and_join_reports_why() -> None:
    later = _schedule(
        "KC",
        "LV",
        provider_event_id="2026_06_LV_KC",
        home_score=None,
        away_score=None,
        week=6,
        kickoff=datetime(2026, 10, 11, 20, 25, tzinfo=UTC),
    )
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)
    realized = build_realized_outcomes([later, chi], _boxes())
    assert realized.schedule_games == 2 and realized.final_games == 1
    leans = [
        ("2026-10-04", {"game_id": _game_id("CHI", "PHI"), "kickoff_utc": "2026-10-04T17:05Z"}),
        ("2026-10-11", {"game_id": _game_id("KC", "LV", 6), "kickoff_utc": "2026-10-11T20:25Z"}),
        ("2026-10-11", {"game_id": "nfl-unknown", "kickoff_utc": "2026-10-11T20:25Z"}),
    ]
    join = outcome_join_diagnostics(leans, realized)
    assert join["leans_with_outcome"] == 1
    assert join["unjoined_reasons"] == {
        "game not final in schedule (scheduled)": 1,
        "game not in fetched schedule": 1,
    }
    # The card kickoff disagrees with the schedule by 5 minutes: flagged, still joined.
    assert join["kickoff_mismatch_games"] == {_game_id("CHI", "PHI"): 5.0}


def test_load_records_fetch_failures_without_filling() -> None:
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)

    def schedule(season: int) -> Sequence[NflverseScheduleRecord]:
        if season == 2025:
            raise RuntimeError("schedule unavailable (test)")
        return [chi]

    def pbp(season: int) -> Sequence[PeriodBoxScore]:
        raise RuntimeError("pbp unavailable (test)")

    realized = load_realized_outcomes([2026, 2025], fetch_schedule=schedule, fetch_period_boxes=pbp)
    assert realized.seasons == (2025, 2026)
    assert [(e["season"], e["provider"]) for e in realized.source_errors] == [
        (2025, "nflverse"),
        (2026, "nflverse_pbp"),
    ]
    outcome = realized.outcomes[_game_id("CHI", "PHI")]
    assert outcome.fg_home == 27 and outcome.h1_home is None and outcome.q1_home is None
    assert realized.segment_missing_reasons["1H"] == {REASON_PBP_FETCH_FAILED: 1}


def test_season_from_aware_kickoff_in_eastern_time() -> None:
    assert nfl_season_for_kickoff(datetime(2026, 9, 10, 0, 20, tzinfo=UTC)) == 2026
    # 2027-01-03 01:00 UTC is still Jan in Eastern time -> the 2026 season.
    assert nfl_season_for_kickoff(datetime(2027, 1, 3, 1, 0, tzinfo=UTC)) == 2026
    # 2027-03-01 03:00 UTC is still Feb 28 in Eastern time -> the 2026 season.
    assert nfl_season_for_kickoff(datetime(2027, 3, 1, 3, 0, tzinfo=UTC)) == 2026
    with pytest.raises(ValueError):
        nfl_season_for_kickoff(datetime(2026, 9, 10))
    leans = [
        ("d", {"kickoff_utc": "2026-09-10T00:20:00+00:00"}),
        ("d", {"kickoff_utc": "2027-01-03T18:00:00+00:00"}),
        ("d", {"kickoff_utc": "not-a-time"}),
        ("d", {}),
    ]
    assert seasons_for_leans(leans) == (2026,)


def test_grading_with_new_source_grades_1h_and_reports_missing_1q() -> None:
    chi = _schedule("CHI", "PHI", provider_event_id="2026_05_PHI_CHI", home_score=27, away_score=7)
    nyg = _schedule("NYG", "DAL", provider_event_id="2026_05_DAL_NYG", home_score=17, away_score=20)
    realized = build_realized_outcomes([chi, nyg], _boxes())

    def lean(game_id: str, segment: str, side: str, line: float) -> dict[str, object]:
        return {
            "game_id": game_id,
            "generated_at_utc": "2026-10-04T15:00:00+00:00",
            "kickoff_utc": KICKOFF.isoformat(),
            "segment": segment,
            "market": "total",
            "side": side,
            "line_used": line,
        }

    raw = [
        ("2026-10-04", lean(_game_id("CHI", "PHI"), "1H", "over", 16.5)),  # 17 -> win
        ("2026-10-04", lean(_game_id("NYG", "DAL"), "1Q", "under", 6.5)),  # 1Q missing
    ]
    summary, grades = grade_loaded_leans(1, raw, realized.outcomes)
    by_segment = {g.segment.value: g for g in grades}
    assert by_segment["1H"].grade is GradeResult.WIN
    assert by_segment["1Q"].grade is GradeResult.UNGRADED
    assert summary.ungraded_reasons == {"missing 1Q scores": 1}
