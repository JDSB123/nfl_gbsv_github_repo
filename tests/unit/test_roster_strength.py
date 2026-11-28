from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from gbsv_nfl.models import roster_strength as rs
from gbsv_nfl.pipeline.board import _espn_roster_status
from gbsv_nfl.providers.nflverse_snap_counts import SnapShareRow


@dataclass
class Inj:
    season: int
    week: int
    team_id: str
    full_name: str
    report_status: str


def _snaps() -> list[SnapShareRow]:
    rows = []
    for w in range(1, 11):
        for name, pos in (("Guard One", "G"), ("Wide Two", "WR"), ("Corner Three", "CB"),
                          ("Line Four", "DT"), ("Qb Five", "QB")):  # fmt: skip
            rows.append(SnapShareRow(2026, w, "IND", name.lower().replace(" ", ""), pos, 1.0))
    rows.append(SnapShareRow(2026, 11, "IND", "guardone", "G", 1.0))  # game-week row: unused
    return rows


ROSTER: list[dict[str, Any]] = [
    {"full_name": "Guard One", "status": "active", "injuries": []},
    {
        "full_name": "Wide Two Jr.",
        "status": "day-to-day",
        "injuries": [{"status": "Injured Reserve"}],
    },
    {"full_name": "Qb Five", "status": "active", "injuries": []},
    {"full_name": "Corner Three", "status": "active", "injuries": [{"status": "Out"}]},
]  # Line Four is no longer on the roster


def test_unavailable_value_counts_injured_reserve_and_departed() -> None:
    inj = [Inj(2026, 11, "IND", "Corner Three", "Out"), Inj(2026, 11, "IND", "Qb Five", "Out")]
    v = rs.unavailable_value(
        _snaps(), inj, rs.roster_status(ROSTER), team="IND", season=2026, week=11
    )
    assert v["injured"] == pytest.approx(0.6)  # CB weight; QB never counts
    assert v["ir"] == pytest.approx(0.5)  # WR on IR (Jr. suffix matched)
    assert v["gone"] == pytest.approx(0.4)  # DT not on current roster
    assert v["value"] == pytest.approx(1.5)
    assert v["base"] == pytest.approx(0.6 + 0.5 + 0.6 + 0.4)


def test_without_espn_roster_only_injury_report_counts() -> None:
    inj = [Inj(2026, 11, "IND", "Corner Three", "Doubtful")]
    v = rs.unavailable_value(_snaps(), inj, None, team="IND", season=2026, week=11)
    assert v["value"] == pytest.approx(0.6) and v["gone"] == 0 and v["ir"] == 0


def test_no_leakage_from_target_week_or_later_snaps() -> None:
    later = [*_snaps(), SnapShareRow(2026, 12, "IND", "newguy", "G", 1.0)]
    status = {"guardone": "on"}
    a = rs.unavailable_value(_snaps(), [], status, team="IND", season=2026, week=11)
    b = rs.unavailable_value(later, [], status, team="IND", season=2026, week=11)
    assert a == b


def test_more_missing_value_lowers_that_teams_margin() -> None:
    assert rs.COEF < 0
    assert rs.margin_adjustment({"value": 2.0}, {"value": 0.0}) < 0
    assert rs.margin_adjustment({"value": 0.0}, {"value": 2.0}) > 0


def test_flag_defaults_on_and_reverts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GBSV_ROSTER_STRENGTH_ENABLED", raising=False)
    assert rs.enabled() and rs.ACCEPTANCE == "FAILED"
    monkeypatch.setenv("GBSV_ROSTER_STRENGTH_ENABLED", "0")
    assert not rs.enabled()
    assert _espn_roster_status(object(), []) is None
