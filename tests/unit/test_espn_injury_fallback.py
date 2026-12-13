import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from gbsv_nfl.pipeline.board import _espn_injury_fallback, _load_availability_snaps
from gbsv_nfl.providers.nflverse_qb_context import parse_espn_injury_report
from gbsv_nfl.providers.nflverse_snap_counts import SnapShareRow, team_availability

PAYLOAD = json.dumps(
    {
        "injuries": [
            {
                "injuries": [
                    {
                        "status": s,
                        "athlete": {
                            "displayName": n,
                            "position": {"abbreviation": "WR"},
                            "team": {"abbreviation": t},
                        },
                    }
                    for s, n, t in [
                        ("Out", "A Star", "LAR"),
                        ("Questionable", "B Guy", "WSH"),
                        ("Injured Reserve", "C IR", "LAR"),
                        ("Active", "D Ok", "LAR"),
                    ]
                ]
            }
        ]
    }
).encode()


def test_parse_keeps_report_statuses_and_maps_teams() -> None:
    rows = parse_espn_injury_report(PAYLOAD)
    assert [(r["team"], r["full_name"], r["status"]) for r in rows] == [
        ("LA", "A Star", "Out"),
        ("WAS", "B Guy", "Questionable"),
    ]


class _Ctx:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def espn_injury_report(self, *, season: int, week: int) -> tuple[Any, ...]:
        self.calls.append((season, week))
        return (
            SimpleNamespace(
                team="LA", full_name="A Star", report_status="Out", season=season, week=week
            ),
        )


def _t(week: int) -> Any:
    return SimpleNamespace(season=2026, week=week, home="LA", away="BUF")


def test_fallback_fills_current_unpublished_week_only() -> None:
    ctx = _Ctx()
    inj = [SimpleNamespace(season=2026, week=6)]
    rows = _espn_injury_fallback(
        cast(Any, ctx), inj, [_t(6), _t(7), _t(8)], 2026, current_week=7
    )
    assert ctx.calls == [(2026, 7)] and rows[0].week == 7


def test_fallback_noop_when_published() -> None:
    ctx = _Ctx()
    assert (
        _espn_injury_fallback(
            cast(Any, ctx),
            [
                SimpleNamespace(season=2026, week=7, team_id=team)
                for team in ("LA", "BUF")
            ],
            [_t(7), _t(8)],
            2026,
            current_week=7,
        )
        == ()
    )
    assert ctx.calls == []


def test_fallback_never_labels_future_week_when_current_week_finished() -> None:
    ctx = _Ctx()
    assert _espn_injury_fallback(
        cast(Any, ctx), [], [_t(8)], 2026, current_week=7
    ) == ()
    assert ctx.calls == []


def test_espn_rows_feed_team_availability() -> None:
    snaps = [
        SnapShareRow(season=2026, week=6, team="LA", player_key="astar", position="WR", share=0.9)
    ]
    rows = _Ctx().espn_injury_report(season=2026, week=7)
    impact, _ = team_availability(snaps, rows, team="LA", season=2026, week=7)
    assert impact > 0


def test_current_snap_counts_survive_prior_season_failure() -> None:
    row = SnapShareRow(
        season=2026, week=6, team="LA", player_key="astar", position="WR", share=0.9
    )
    missing: list[str] = []
    with patch("gbsv_nfl.pipeline.board.NflverseSnapCounts") as provider:
        provider.return_value.fetch.side_effect = [RuntimeError("prior unavailable"), (row,)]
        rows = _load_availability_snaps(cast(Any, None), 2026, missing)
    assert rows == [row]
    assert missing == ["snap_counts_2025"]


def test_prior_snap_counts_survive_current_season_failure() -> None:
    row = SnapShareRow(
        season=2025, week=18, team="LA", player_key="astar", position="WR", share=0.9
    )
    missing: list[str] = []
    with patch("gbsv_nfl.pipeline.board.NflverseSnapCounts") as provider:
        provider.return_value.fetch.side_effect = [(row,), RuntimeError("current unavailable")]
        rows = _load_availability_snaps(cast(Any, None), 2026, missing)
    assert rows == [row]
    assert missing == ["snap_counts_2026"]


def test_fallback_fills_missing_team_not_another_week() -> None:
    ctx = _Ctx()
    existing = [SimpleNamespace(season=2026, week=7, team_id="BUF")]
    rows = _espn_injury_fallback(
        cast(Any, ctx), existing, [_t(7), _t(8)], 2026, current_week=7
    )
    assert ctx.calls == [(2026, 7)]
    assert len(rows) == 1 and rows[0].team == "LA"
