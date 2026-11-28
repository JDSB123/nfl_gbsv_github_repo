from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import pytest

from gbsv_nfl.storage import roster_snapshots as rs

NOW = datetime(2026, 11, 19, 20, 35, 7, tzinfo=UTC)


class ResourceExistsError(Exception):
    pass


class FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.writes = 0

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob_with_etag(self, name: str, data: bytes, etag: str | None) -> None:
        assert etag is None
        if name in self.blobs:
            raise ResourceExistsError(name)
        self.writes += 1
        self.blobs[name] = data

    def list_names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.blobs if n.startswith(prefix))


def _nflverse_csv(teams: tuple[str, ...] = rs.TEAM_IDS, week: int = 11) -> bytes:
    lines = ["season,week,team,status,full_name,position,gsis_id"]
    for team in teams:
        nfl = "LA" if team == "LAR" else team
        lines.append(f"2026,{week - 1},{nfl},ACT,Old {team},WR,00-{team}0")
        lines.append(f"2026,{week},{nfl},RES,Player {team},WR,00-{team}1")
    return ("\n".join(lines) + "\n").encode()


def _espn_roster(team: str) -> bytes:
    item = {
        "id": "1",
        "displayName": f"Player {team}",
        "position": {"abbreviation": "WR"},
        "status": {"type": "active"},
        "injuries": [{"status": "Out", "date": "2026-11-18T00:00Z"}],
    }
    return json.dumps({"athletes": [{"position": "offense", "items": [item]}]}).encode()


INJURIES = json.dumps(
    {
        "injuries": [
            {
                "team": {"abbreviation": "WSH"},
                "injuries": [
                    {
                        "status": "Injured Reserve",
                        "date": "2026-11-17",
                        "athlete": {
                            "id": "9",
                            "displayName": "X Y",
                            "position": {"abbreviation": "CB"},
                        },
                    }
                ],
            }
        ]
    }
).encode()


def make_get(fail: str | None = None, nflverse: bytes | None = None) -> rs.Getter:
    def get(url: str) -> bytes:
        if fail and fail in url:
            raise RuntimeError("503 Service Unavailable")
        if "roster_weekly" in url:
            return nflverse if nflverse is not None else _nflverse_csv()
        if url.endswith("/injuries"):
            return INJURIES
        team = url.rsplit("/teams/", 1)[1].split("/")[0].upper()
        team = {"WSH": "WAS"}.get(team, team)
        return _espn_roster(team)

    return get


def test_blob_name_is_keyed_by_utc_capture_time() -> None:
    local = NOW.astimezone(__import__("zoneinfo").ZoneInfo("America/Chicago"))
    assert rs.snapshot_blob_name(local) == "rosters/snapshots/2026-11-19/203507Z.json"
    assert rs.parse_snapshot_time("rosters/snapshots/2026-11-19/203507Z.json") == NOW
    assert rs.parse_snapshot_time("rosters/snapshots/2026-11-19/latest.json") is None


def test_capture_writes_all_32_teams_and_each_teams_latest_week() -> None:
    c = FakeContainer()
    bye = _nflverse_csv(rs.TEAM_IDS[-1:], week=10).split(b"\n", 1)[1]
    nfl = _nflverse_csv(rs.TEAM_IDS[:-1]) + bye
    res = rs.capture_snapshot(c, make_get(nflverse=nfl), season=2026, now_utc=NOW)
    assert res.status == "written" and res.team_count == 32
    doc = json.loads(c.blobs[res.name or ""])
    assert doc["captured_at_utc"] == "2026-11-19T20:35:07+00:00"
    assert set(doc["espn_team_rosters"]) == set(rs.TEAM_IDS)
    weeks = doc["sources"]["nflverse_weekly_rosters"]["team_weeks"]
    assert weeks["LAR"] == 11 and weeks[rs.TEAM_IDS[-1]] == 10  # bye team keeps its own week
    assert {r["week"] for r in doc["nflverse_weekly_rosters"] if r["team"] == "ARI"} == {11}
    assert doc["espn_injuries"][0]["team"] == "WAS"
    assert doc["espn_injuries"][0]["status"] == "Injured Reserve"


def test_existing_snapshot_is_never_overwritten() -> None:
    c = FakeContainer()
    first = rs.capture_snapshot(c, make_get(), season=2026, now_utc=NOW)
    original = c.blobs[first.name or ""]
    again = rs.capture_snapshot(c, make_get(), season=2026, now_utc=NOW)
    assert again.status == "exists" and c.blobs[first.name or ""] == original and c.writes == 1


def test_create_only_upload_race_is_reported_not_overwritten() -> None:
    name = rs.snapshot_blob_name(NOW)

    class Racing(FakeContainer):
        def download_blob(self, name: str) -> bytes | None:
            return None  # marker check misses a concurrent writer

    r = Racing()
    r.blobs[name] = b"{}"
    res = rs.capture_snapshot(r, make_get(), season=2026, now_utc=NOW)
    assert res.status == "exists" and r.blobs[name] == b"{}" and r.writes == 0


@pytest.mark.parametrize("fail", ["roster_weekly", "/teams/kc/roster", "/injuries"])
def test_source_outage_skips_and_writes_nothing(
    fail: str, caplog: pytest.LogCaptureFixture
) -> None:
    c = FakeContainer()
    with caplog.at_level(logging.WARNING):
        res = rs.capture_snapshot(c, make_get(fail=fail), season=2026, now_utc=NOW)
    assert res.status == "skipped" and res.name is None
    assert c.blobs == {} and c.writes == 0
    assert "ROSTER_SNAPSHOT skipped" in caplog.text


def test_incomplete_source_is_treated_as_outage() -> None:
    c = FakeContainer()
    res = rs.capture_snapshot(
        c, make_get(nflverse=_nflverse_csv(rs.TEAM_IDS[:30])), season=2026, now_utc=NOW
    )
    assert res.status == "skipped" and "missing teams" in (res.reason or "") and c.blobs == {}


def test_empty_espn_team_roster_is_an_outage() -> None:
    def get(url: str) -> bytes:
        if "/teams/den/" in url:
            return b'{"athletes": []}'
        return make_get()(url)

    c = FakeContainer()
    assert rs.capture_snapshot(c, get, season=2026, now_utc=NOW).status == "skipped"
    assert c.blobs == {}


def _store(times: list[datetime]) -> FakeContainer:
    c = FakeContainer()
    for t in times:
        assert rs.capture_snapshot(c, make_get(), season=2026, now_utc=t).status == "written"
    return c


def test_as_of_lookup_returns_latest_at_or_before() -> None:
    t1, t2, t3 = NOW - timedelta(days=2), NOW - timedelta(hours=3), NOW
    c = _store([t1, t2, t3])

    def captured(at: datetime) -> str | None:
        doc = rs.load_snapshot_as_of(c.download_blob, c.list_names, at)
        return None if doc is None else str(doc["captured_at_utc"])

    assert captured(t3) == t3.isoformat()
    assert captured(t3 - timedelta(seconds=1)) == t2.isoformat()
    assert captured(t2 - timedelta(hours=1)) == t1.isoformat()
    assert captured(t1 - timedelta(seconds=1)) is None
    assert captured(t1 + timedelta(days=30)) is None  # beyond lookback: no stale data


def test_as_of_lookup_never_returns_future_snapshot() -> None:
    c = _store([NOW])
    name = rs.snapshot_blob_name(NOW)
    earlier = rs.snapshot_blob_name(NOW - timedelta(hours=1))
    c.blobs[earlier] = c.blobs.pop(name)  # misnamed blob: content captured later than name
    with pytest.raises(ValueError):
        rs.load_snapshot_as_of(c.download_blob, c.list_names, NOW - timedelta(minutes=30))


def test_schedule_daily_once_and_prekick() -> None:
    kick = NOW + timedelta(minutes=40)
    assert rs.capture_due(NOW, [], []) == "daily"
    today = [rs.snapshot_blob_name(NOW - timedelta(hours=5))]
    assert rs.capture_due(NOW, [], today) is None
    assert rs.capture_due(NOW, [kick], today) == "prekick"
    assert rs.capture_due(NOW, [NOW + timedelta(minutes=20)], today) is None
    assert rs.capture_due(NOW, [NOW + timedelta(minutes=90)], today) is None
    # hourly runs: each kickoff is in exactly one run's 30-90 min window
    for minute in range(0, 60, 5):
        k = datetime(2026, 11, 22, 18, minute, tzinfo=UTC)
        runs = [datetime(2026, 11, 22, h, 35, tzinfo=UTC) for h in range(14, 20)]
        done = ["rosters/snapshots/2026-11-22/000000Z.json"]
        assert sum(rs.capture_due(r, [k], done) == "prekick" for r in runs) == 1


def test_scheduled_capture_end_to_end() -> None:
    c = FakeContainer()
    out = rs.run_scheduled_capture(
        c, make_get(), c.list_names, season=2026, kickoffs_utc=[], now_utc=NOW
    )
    assert out["due"] == "daily" and out["status"] == "written" and out["team_count"] == 32
    later = NOW + timedelta(hours=1)
    assert rs.run_scheduled_capture(
        c, make_get(), c.list_names, season=2026, kickoffs_utc=[], now_utc=later
    ) == {"status": "not_due"}
