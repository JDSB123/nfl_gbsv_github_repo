"""ESPN kickoff reconciliation of stale nflverse kickoffs (2026-11-21 JAX@NYG / PIT@PHI)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from gbsv_nfl.canonical.venues import VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.providers import espn_schedule
from gbsv_nfl.providers.espn_schedule import (
    RECONCILED_FLAG,
    EspnKickoff,
    espn_week_key,
    parse_scoreboard,
    reconcile_kickoffs,
    reconcile_with_espn,
)
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord

NOW = datetime(2026, 11, 22, 2, 9, tzinfo=UTC)  # Sat 8:09 PM CST
T1800 = datetime(2026, 11, 22, 18, 0, tzinfo=UTC)
T2125 = datetime(2026, 11, 22, 21, 25, tzinfo=UTC)


def _record(
    game_id: str,
    home: str,
    away: str,
    kickoff: datetime,
    *,
    status: GameStatus = GameStatus.SCHEDULED,
) -> NflverseScheduleRecord:
    stamp = datetime(2026, 11, 21, tzinfo=UTC)
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=11,
        scheduled_start_utc=kickoff,
        home_team_id=home,
        away_team_id=away,
        status=status,
        created_at_utc=stamp,
        updated_at_utc=stamp,
    )
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="nflverse",
            provider_event_id=game_id,
            game_id=game_id,
            first_seen_at_utc=stamp,
            last_seen_at_utc=stamp,
            method="exact season/type/week/teams",
            confidence=1.0,
            audit_notes="test",
        ),
        venue_observation=VenueRoofObservation(
            venue_id="v",
            source="nflverse",
            source_venue_id="X",
            source_venue_name="X",
            roof=None,
            observed_for_game_id=game_id,
            observed_at_utc=kickoff,
        ),
        source_gameday="2026-11-22",
        source_gametime="13:00",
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
        source_row_sha256="0" * 64,
        raw_payload_ref="ref",
        source_quality_flags=(),
    )


def _event(eid: str, home: str, away: str, date: str) -> dict[str, Any]:
    return {
        "id": eid,
        "date": date,
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": home}},
                    {"homeAway": "away", "team": {"displayName": away}},
                ]
            }
        ],
    }


SCOREBOARD = {
    "events": [
        _event("1", "Philadelphia Eagles", "Pittsburgh Steelers", "2026-11-22T18:00Z"),
        _event("2", "New York Giants", "Jacksonville Jaguars", "2026-11-22T21:25Z"),
        _event("3", "Denver Broncos", "Las Vegas Raiders", "2026-11-22T21:25Z"),
        _event("4", "Los Angeles Rams", "Washington Commanders", "2026-11-23T01:20Z"),
    ]
}


def _schedule() -> tuple[NflverseScheduleRecord, ...]:
    return (
        _record("jax-nyg", "NYG", "JAX", T1800),
        _record("pit-phi", "PHI", "PIT", T2125),
        _record("lv-den", "DEN", "LV", T2125),
    )


def test_parse_scoreboard_resolves_espn_team_names() -> None:
    parsed = parse_scoreboard(SCOREBOARD)
    assert [(k.away_team_id, k.home_team_id) for k in parsed] == [
        ("PIT", "PHI"),
        ("JAX", "NYG"),
        ("LV", "DEN"),
        ("WAS", "LAR"),
    ]
    assert parsed[0].kickoff_utc == T1800


def test_week_key_maps_regular_and_postseason() -> None:
    assert espn_week_key(2026, "REG", 11) == (2026, 2, 11)
    assert espn_week_key(2026, "WC", 19) == (2026, 3, 1)
    assert espn_week_key(2026, "SB", 22) == (2026, 3, 5)
    assert espn_week_key(2026, "PRE", 1) is None


def test_swap_is_reconciled_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    weeks = {(2026, 2, 11): parse_scoreboard(SCOREBOARD)}
    with caplog.at_level(logging.WARNING):
        out = {r.game.game_id: r for r in reconcile_kickoffs(_schedule(), weeks, now_utc=NOW)}
    assert out["pit-phi"].game.scheduled_start_utc == T1800
    assert out["jax-nyg"].game.scheduled_start_utc == T2125
    assert out["pit-phi"].venue_observation.observed_at_utc == T1800
    assert RECONCILED_FLAG in out["pit-phi"].source_quality_flags
    # Unchanged game keeps its record untouched.
    assert out["lv-den"].game.scheduled_start_utc == T2125
    assert RECONCILED_FLAG not in out["lv-den"].source_quality_flags
    assert caplog.text.count("KICKOFF_RECONCILED") == 2


def test_ambiguous_espn_candidates_keep_nflverse_kickoff() -> None:
    dup = (
        EspnKickoff("a", "PHI", "PIT", T1800),
        EspnKickoff("b", "PHI", "PIT", datetime(2026, 11, 23, 18, 0, tzinfo=UTC)),
    )
    out = reconcile_kickoffs(_schedule(), {(2026, 2, 11): dup}, now_utc=NOW)
    assert out[1].game.scheduled_start_utc == T2125


def test_final_or_distant_games_are_not_reconciled() -> None:
    final = _record("pit-phi", "PHI", "PIT", T2125, status=GameStatus.FINAL)
    weeks = {(2026, 2, 11): parse_scoreboard(SCOREBOARD)}
    assert reconcile_kickoffs((final,), weeks, now_utc=NOW)[0].game.scheduled_start_utc == T2125
    later = datetime(2026, 12, 20, tzinfo=UTC)
    assert (
        reconcile_kickoffs(_schedule(), weeks, now_utc=later)[1].game.scheduled_start_utc == T2125
    )


def test_reconcile_with_espn_fetches_week_and_fails_open() -> None:
    espn_schedule.clear_cache()
    seen: list[dict[str, str]] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, json=SCOREBOARD)

    out = reconcile_with_espn(
        _schedule(), httpx.Client(transport=httpx.MockTransport(ok)), now_utc=NOW
    )
    assert seen == [{"seasontype": "2", "week": "11", "dates": "2026"}]
    assert out[1].game.scheduled_start_utc == T1800

    espn_schedule.clear_cache()

    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    kept = reconcile_with_espn(
        _schedule(), httpx.Client(transport=httpx.MockTransport(down)), now_utc=NOW
    )
    assert [r.game.scheduled_start_utc for r in kept] == [T1800, T2125, T2125]
    espn_schedule.clear_cache()
