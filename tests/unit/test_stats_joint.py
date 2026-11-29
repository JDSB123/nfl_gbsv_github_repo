import gzip
import json
from typing import Any

import pytest

from gbsv_nfl.models import stats_joint
from gbsv_nfl.models.stats_ensemble import GameRow, predict
from gbsv_nfl.models.stats_joint import (
    JointInputs,
    depth_changes,
    qb_change_flags,
    qb_epa_key,
    unit_matchups,
)
from gbsv_nfl.models.stats_joint_coefs import ENET_COEFS, STACK, TOTAL_V3
from gbsv_nfl.providers import aggregate_cache
from gbsv_nfl.providers.nflverse_pbp_efficiency import (
    QbGameEfficiency,
    TeamGameEfficiency,
    UnitGameEfficiency,
    aggregate_pbp_all,
)
from gbsv_nfl.providers.nflverse_qb_context import (
    DepthStarters,
    parse_depth_csv,
    parse_ngs_csv,
    parse_qbr_csv,
)

PBP = (
    "game_id,season,week,posteam,defteam,play_type,epa,success,passer_player_name,qb_epa,"
    "qb_dropback,yards_gained,interception,fumble_lost,sack,third_down_converted,"
    "third_down_failed,yardline_100,drive,touchdown,td_team,down\n"
    "g,2026,1,AAA,BBB,pass,0.5,1,A.Qb,0.5,1,25,0,0,0,1,0,40,1,0,NA,3\n"
    "g,2026,1,AAA,BBB,run,-0.1,0,NA,NA,0,3,0,1,0,0,0,15,2,0,NA,1\n"
    "g,2026,1,AAA,BBB,pass,2.0,1,A.Qb,2.0,1,15,0,0,0,0,0,15,2,1,AAA,2\n"
    "g,2026,1,AAA,BBB,punt,-0.3,0,NA,NA,0,0,0,0,0,0,0,60,3,0,NA,4\n"
    "g,2026,1,BBB,AAA,pass,-0.4,0,B.Qb,-0.4,1,-7,0,0,1,0,1,70,4,0,NA,3\n"
)


def test_unit_aggregation_matches_research_definitions() -> None:
    teams, qbs, units = aggregate_pbp_all(gzip.compress(PBP.encode()))
    u = {(x.offense, x.defense): x for x in units}[("AAA", "BBB")]
    assert u.expl == pytest.approx(1 / 3)  # 25-yd pass only (15-yd pass < 20)
    assert u.to == pytest.approx(1 / 3)
    assert u.third == 1.0
    assert u.rz_td == 1.0  # one red-zone drive, scored
    assert u.st_epa == pytest.approx(-0.3)
    assert u.pass_epa == pytest.approx(1.25) and u.rush_epa == pytest.approx(-0.1)
    b = {(x.offense, x.defense): x for x in units}[("BBB", "AAA")]
    assert b.sack == 1.0 and b.third == 0.0 and b.rz_td is None
    assert len(teams) == 2 and {q.passer for q in qbs} == {"A.Qb", "B.Qb"}


def test_qb_keys_and_change_flags() -> None:
    assert qb_epa_key("Michael Penix Jr.") == "michaelpenix"
    assert qb_epa_key("M.Penix Jr.") == "mpenix"
    assert qb_epa_key("Josh Allen") != qb_epa_key("Kyle Allen")
    assert qb_epa_key("J.Allen") != qb_epa_key("K.Allen")
    hist = [
        GameRow(f"g{i}", 2026, i, "AAA", "BBB", 20, 10, home_qb="Al Starter", away_qb="Bo Other")
        for i in range(1, 6)
    ]
    tgt = [GameRow("t", 2026, 6, "AAA", "BBB", home_qb="Cy Backup", away_qb="Bo Other")]
    flags, hist_flags = qb_change_flags(hist, tgt)
    assert flags["t"] == (1, 0)
    assert all(f == (0, 0) for f in hist_flags)


def test_depth_changes_counts_new_starters() -> None:
    snaps = [
        DepthStarters("2026-09-01", "AAA", ("a", "b", "c")),
        DepthStarters("2026-09-12", "AAA", ("a", "b", "d")),
    ]
    change = depth_changes(snaps, {(2026, 1): "2026-09-10", (2026, 2): "2026-09-17"})
    assert change(2026, 2, "AAA") == 1
    assert change(2026, 1, "AAA") == 0
    assert change(2026, 2, "ZZZ") == 0


def test_parsers() -> None:
    qbr = (
        "season,season_type,game_week,team_abb,name_display,qbr_total,qb_plays\n"
        "2026,Regular,1,WSH,Jayden Daniels,70.0,40\n2026,Playoffs,1,WSH,X Y,1,1\n"
    )
    rows = parse_qbr_csv(qbr.encode(), min_season=2025)
    assert [(r.team, r.name_key) for r in rows] == [("WAS", "jaydendaniels")]
    ngs = (
        "season,week,player_display_name,avg_time_to_throw,attempts\n"
        "2026,0,Season Row,2.9,300\n2026,1,C.J. Stroud,3.0,30\n"
    )
    assert [r.name_key for r in parse_ngs_csv(ngs.encode())] == ["cjstroud"]
    depth = (
        "dt,team,gsis_id,pos_grp,pos_rank\n"
        "2026-09-01T10:00:00Z,LAR,p1,3WR 1TE,1\n2026-09-01T10:00:00Z,LAR,p2,3WR 1TE,2\n"
        "2026-09-01T10:00:00Z,LAR,p3,Base 4-3 D,1\n"
    )
    assert parse_depth_csv(depth.encode()) == (DepthStarters("2026-09-01", "LA", ("p1",)),)


def test_serialized_coefficients_shape() -> None:
    assert len(ENET_COEFS) == 27
    assert set(STACK) == {"intercept", "enet", "v4"}
    assert "epa_t" in TOTAL_V3 and "qb_epa_s" in TOTAL_V3


def _league() -> tuple[list[GameRow], list[Any], list[Any], list[Any]]:
    teams = ["AAA", "BBB", "CCC", "DDD"]
    hist, eff, qb, units = [], [], [], []
    for wk in range(1, 30):
        for h, a, hs, as_ in (("AAA", "BBB", 30, 10), ("CCC", "DDD", 17, 20)):
            hist.append(
                GameRow(f"{h}{wk}", 2026, wk, h, a, hs, as_, home_qb=f"{h} Qb", away_qb=f"{a} Qb")
            )
        for o in teams:
            d = {"AAA": "BBB", "BBB": "AAA", "CCC": "DDD", "DDD": "CCC"}[o]
            e = {"AAA": 0.2, "BBB": -0.2}.get(o, 0.0)
            eff.append(TeamGameEfficiency(2026, wk, o, d, e, 0.45 + e / 2, 60))
            qb.append(QbGameEfficiency(2026, wk, o, f"{o[0]}.Qb", 6.0 if o == "AAA" else -1.0, 35))
            units.append(
                UnitGameEfficiency(
                    2026, wk, o, d, e, 0.45 + e / 2, e, e, 0.1, 0.02, 0.06, 0.4, 0.5, 0.0
                )
            )
    return hist, eff, qb, units


def test_predict_joint_and_fallback() -> None:
    hist, eff, qb, units = _league()
    tgt = [
        GameRow("t1", 2026, 30, "AAA", "BBB", home_qb="AAA Qb", away_qb="BBB Qb"),
        GameRow("t2", 2026, 31, "CCC", "DDD"),
    ]
    joint = JointInputs(units=units)
    p = predict(tgt, hist, sims=300, team_eff=eff, qb_eff=qb, joint=joint)
    assert [x["game_id"] for x in p] == ["t1", "t2"]  # per-week fits keep input order
    j = p[0]["components"]["joint"]
    assert j is not None and p[0]["model_id"] == "stats_ensemble_v5_joint"
    assert p[0]["ensemble"]["home_margin"] == pytest.approx(j["qb_adjust"]["margin"], abs=0.01)
    assert j["pre_qb_adjust_margin"] == pytest.approx(j["stacked_margin"], abs=0.001)
    rc = j["total_recal"]
    assert rc["total"] == pytest.approx(j["qb_adjust"]["total"] + rc["offset"], abs=0.02)
    assert p[0]["ensemble"]["total"] == pytest.approx(rc["total"], abs=0.1)
    assert j["stacked_margin"] > 0 and j["v3_total"] > 0
    assert set(stats_joint.UNIT_FEATURES) <= {k.rsplit("_", 1)[0] for k in j["features"]}
    assert p[1]["components"]["joint"]["qb_names"] == ["CCC Qb", "DDD Qb"]  # last starter
    # sources missing -> v4/v3 path, joint block absent
    q = predict(tgt[:1], hist, sims=300, team_eff=eff, qb_eff=qb, joint=JointInputs())
    assert q[0]["components"]["joint"] is None
    assert q[0]["model_id"] == "stats_ensemble_v4"
    assert unit_matchups(units[:10], {(2026, 1): 0}, 1, ["AAA", "BBB"]) is None


class _FakeContainer:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.blobs[name] = data


def test_aggregate_cache_memory_and_blob(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeContainer()
    monkeypatch.setattr(aggregate_cache, "_container", lambda: fake)
    aggregate_cache.clear_memory_cache()
    calls: list[int] = []

    def build() -> list[int]:
        calls.append(1)
        return [1, 2, 3]

    assert aggregate_cache.cached_aggregate("x", 2026, build, final=False) == [1, 2, 3]
    assert aggregate_cache.cached_aggregate("x", 2026, build, final=False) == [1, 2, 3]
    assert len(calls) == 1
    blob = fake.blobs["cache/stats_joint/x_2026.json.gz"]
    assert json.loads(gzip.decompress(blob))["data"] == [1, 2, 3]
    aggregate_cache.clear_memory_cache()  # new process: served from blob
    assert aggregate_cache.cached_aggregate("x", 2026, build, final=False) == [1, 2, 3]
    assert len(calls) == 1
    aggregate_cache.clear_memory_cache()
    assert aggregate_cache.cached_aggregate("x", 2026, build, ttl_seconds=0, final=False) == [
        1,
        2,
        3,
    ]
    assert len(calls) == 2  # stale -> rebuilt


def test_qb_out_override_uses_depth_backup() -> None:
    from dataclasses import dataclass

    from gbsv_nfl.models.stats_joint import nflverse_qb_out, resolve_qb
    from gbsv_nfl.providers.nflverse_qb_context import parse_depth_all, parse_espn_qb_injuries

    @dataclass(frozen=True)
    class Inj:
        season: int
        week: int
        team_id: str
        position: str
        report_status: str
        full_name: str

    rows = [
        Inj(2026, 4, "BAL", "QB", "Out", "Lamar Jackson"),
        Inj(2026, 5, "BAL", "QB", "Out", "Lamar Jackson"),
        Inj(2026, 5, "CHI", "QB", "Questionable", "Caleb Williams"),
        Inj(2026, 7, "BAL", "QB", "Out", "Future Guy"),
    ]
    out = nflverse_qb_out(rows, season=2026, week=6)
    assert out == {"BAL": frozenset({"lamarjackson"})}
    espn = parse_espn_qb_injuries(
        json.dumps(
            {
                "injuries": [
                    {
                        "injuries": [
                            {
                                "status": "Doubtful",
                                "athlete": {
                                    "displayName": "Jayden Daniels",
                                    "position": {"abbreviation": "QB"},
                                    "team": {"abbreviation": "WSH"},
                                },
                            },
                            {
                                "status": "Out",
                                "athlete": {
                                    "displayName": "A Back",
                                    "position": {"abbreviation": "RB"},
                                    "team": {"abbreviation": "WSH"},
                                },
                            },
                        ]
                    }
                ]
            }
        ).encode()
    )
    assert espn == {"WAS": ["jaydendaniels"]}
    depth_csv = (
        "dt,team,gsis_id,pos_grp,pos_abb,player_name,pos_rank\n"
        "2026-10-01T00:00:00Z,BAL,x,3WR 1TE,QB,Old Order,1\n"
        "2026-10-12T00:00:00Z,BAL,a,3WR 1TE,QB,Lamar Jackson,1\n"
        "2026-10-12T00:00:00Z,BAL,b,3WR 1TE,QB,Tyler Huntley,2\n"
    )
    _, qbs = parse_depth_all(depth_csv.encode())
    assert qbs["BAL"] == ("Lamar Jackson", "Tyler Huntley")
    assert resolve_qb("BAL", "Lamar Jackson", out, qbs) == ("Tyler Huntley", "Lamar Jackson")
    assert resolve_qb("CLE", "Deshaun Watson", out, qbs) == ("Deshaun Watson", None)

    hist, eff, qb, units = _league()
    tgt = [GameRow("t1", 2026, 30, "AAA", "BBB", home_qb="AAA Qb", away_qb="BBB Qb")]
    qb.extend(QbGameEfficiency(2026, w, "AAA", "J.Backup", -8.0, 35) for w in range(1, 30))
    base = predict(tgt, hist, sims=200, team_eff=eff, qb_eff=qb, joint=JointInputs(units=units))
    hurt = predict(
        tgt,
        hist,
        sims=200,
        team_eff=eff,
        qb_eff=qb,
        joint=JointInputs(
            units=units,
            qb_out={"AAA": frozenset({"aaaqb"})},
            depth_qbs={"AAA": ("AAA Qb", "Joe Backup")},
        ),
    )
    j = hurt[0]["components"]["joint"]
    assert j["qb_names"][0] == "Joe Backup"
    assert j["qb_overrides"] == ["AAA: AAA Qb OUT -> Joe Backup"]
    assert j["features"]["qb_h"] == 1.0
    assert hurt[0]["ensemble"]["home_margin"] < base[0]["ensemble"]["home_margin"]


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_calibrated_probabilities_are_shrunk() -> None:
    from gbsv_nfl.models.stats_ensemble import attach_market_comparison

    hist, eff, qb, units = _league()
    tgt = [GameRow("t1", 2026, 30, "AAA", "BBB", home_qb="AAA Qb", away_qb="BBB Qb")]
    p = predict(tgt, hist, sims=500, team_eff=eff, qb_eff=qb, joint=JointInputs(units=units))[0]
    
    # Compute raw Monte Carlo probability from margins BEFORE attach_market_comparison
    margins = p.get("_margins", [])
    raw_cover = sum(m + (-1.0) > 0 for m in margins) / len(margins) if margins else 0.5
    
    c = attach_market_comparison(p, -1.0, 40.0)["market_comparison"]
    
    # Raw probabilities not published in market_comparison
    assert "home_cover_prob" not in c, "Raw probability should not be published"
    assert "over_prob" not in c, "Raw probability should not be published"
    
    # Platt probs are diagnostics only; calibrated aliases platt_diagnostics for older readers.
    assert "platt_diagnostics" in c, f"platt_diagnostics not in c; keys: {list(c.keys())}"
    assert c["calibrated"] is c["platt_diagnostics"]
    assert c["platt_diagnostics"].get("role") == "diagnostics_only"
    assert "home_cover_prob" in c["calibrated"], (
        f"home_cover_prob not in calibrated; keys: {list(c['calibrated'].keys())}"
    )
    cal = c["calibrated"]["home_cover_prob"]
    assert raw_cover > 0.6, "Raw probability should show strong edge"
    assert 0.5 < cal < raw_cover, f"Calibrated {cal} should be shrunk from raw {raw_cover}"
    assert 0.4 < c["calibrated"]["over_prob"] < 0.6
    q = predict(tgt, hist, sims=200, team_eff=eff, qb_eff=qb)[0]
    assert "calibrated" not in attach_market_comparison(q, -1.0, 40.0)["market_comparison"]


def test_unavailable_qb_without_backup_never_retained() -> None:
    from gbsv_nfl.models.stats_joint import resolve_qb

    assert resolve_qb(
        "PHI",
        "Jalen Hurts",
        {"PHI": frozenset({"jalenhurts"})},
        {"PHI": ("Jalen Hurts",)},
    ) == (None, "Jalen Hurts")


def test_current_week_qb_status_does_not_inherit_prior_week() -> None:
    from dataclasses import dataclass

    from gbsv_nfl.models.stats_joint import nflverse_qb_out

    @dataclass(frozen=True)
    class Injury:
        season: int
        week: int
        team: str
        position: str
        report_status: str
        full_name: str

    previous = [Injury(2026, 7, "BAL", "QB", "Out", "Lamar Jackson")]
    assert nflverse_qb_out(previous, season=2026, week=8, require_exact_week=True) == {}
    assert nflverse_qb_out(previous, season=2026, week=8) == {
        "BAL": frozenset({"lamarjackson"})
    }


def test_espn_ir_qb_status_uses_parent_team_abbreviation() -> None:
    from gbsv_nfl.providers.nflverse_qb_context import (
        QB_IR_STATUSES,
        parse_espn_qb_injuries,
    )

    payload = json.dumps(
        {
            "injuries": [
                {
                    "team": {"abbreviation": "PHI"},
                    "injuries": [
                        {
                            "status": "Injured Reserve",
                            "athlete": {
                                "displayName": "Jalen Hurts",
                                "position": {"abbreviation": "QB"},
                            },
                        },
                        {
                            "status": "Questionable",
                            "athlete": {
                                "displayName": "Backup QB",
                                "position": {"abbreviation": "QB"},
                            },
                        },
                    ],
                }
            ]
        }
    ).encode()
    assert parse_espn_qb_injuries(payload) == {"PHI": ["jalenhurts"]}
    assert parse_espn_qb_injuries(payload, statuses=QB_IR_STATUSES) == {
        "PHI": ["jalenhurts"]
    }


def test_qb_reports_distinguish_future_week_from_current_out() -> None:
    from gbsv_nfl.models.stats_joint import JointInputs

    hist, eff, qb, units = _league()
    targets = [
        GameRow("wk30", 2026, 30, "AAA", "BBB", home_qb="AAA Qb", away_qb="BBB Qb"),
        GameRow("wk31", 2026, 31, "AAA", "BBB", home_qb="AAA Qb", away_qb="BBB Qb"),
    ]
    result = predict(
        targets,
        hist,
        sims=50,
        team_eff=eff,
        qb_eff=qb,
        joint=JointInputs(
            units=units,
            qb_out_by_week={30: {"AAA": frozenset({"aaaqb"})}, 31: {}},
            depth_qbs={"AAA": ("AAA Qb", "Joe Backup")},
            qb_source_week=30,
        ),
    )
    names = {p["game_id"]: p["components"]["joint"]["qb_names"] for p in result}
    assert names["wk30"][0] == "Joe Backup"
    assert names["wk31"][0] == "AAA Qb"



def test_current_week_depth_qb1_replaces_stale_schedule_for_projection() -> None:
    """Test-only PHI-like discrepancy: score uses live depth QB1, edge stays blocked."""
    hist, eff, qb, units = _league()
    targets = [
        GameRow("stale_starter", 2026, 30, "AAA", "BBB",
                home_qb="AAA Qb", away_qb="BBB Qb")
    ]
    result = predict(
        targets,
        hist,
        sims=50,
        team_eff=eff,
        qb_eff=qb,
        joint=JointInputs(
            units=units,
            depth_qbs={"AAA": ("Current Starter", "AAA Qb")},
            qb_out_by_week={30: {}},
            qb_source_week=30,
            qb_status_available=True,
        ),
    )
    actual = result[0]["components"]["joint"]
    assert actual["qb_names"][0] == "Current Starter"
    assert actual["qb_blockers"] == [
        "AAA: scheduled QB conflicts with current depth QB1"
    ]
    assert "schedule QB AAA Qb -> depth QB1 Current Starter" in actual["qb_overrides"][0]
    assert "starter unconfirmed" in actual["qb_overrides"][0]
    assert actual["qb_identity"][0]["method"] != "gsis_id"


def test_unavailable_depth_qb1_is_discarded_and_healthy_schedule_qb_resolves() -> None:
    """Depth QB1 is listed unavailable: discard it; the healthy scheduled QB stands."""
    hist, eff, qb, units = _league()
    targets = [
        GameRow("unsafe_depth", 2026, 30, "AAA", "BBB",
                home_qb="AAA Qb", away_qb="BBB Qb")
    ]
    result = predict(
        targets,
        hist,
        sims=50,
        team_eff=eff,
        qb_eff=qb,
        joint=JointInputs(
            units=units,
            depth_qbs={"AAA": ("Unfit QB", "AAA Qb")},
            qb_out_by_week={30: {"AAA": frozenset({"unfitqb"})}},
            qb_source_week=30,
        ),
    )
    actual = result[0]["components"]["joint"]
    assert actual["qb_names"][0] == "AAA Qb"
    assert actual["qb_overrides"] == []
    assert actual["qb_blockers"] == []
    assert actual["qb_resolution_method"]["AAA"] == "nflverse_schedule_depth_qb1_unavailable"
    assert actual["qb_sources_discarded"] == [
        {"team": "AAA", "source": "depth_chart", "qb": "Unfit QB", "reason": ["listed unavailable"]}
    ]


def _resolve(joint: JointInputs, home_qb: str | None = "AAA Qb") -> dict[str, Any]:
    hist, eff, qb, units = _league()
    targets = [GameRow("g30", 2026, 30, "AAA", "BBB", home_qb=home_qb, away_qb="BBB Qb")]
    joint = JointInputs(
        units=units,
        depth_qbs=joint.depth_qbs,
        qb_out_by_week=joint.qb_out_by_week,
        qb_source_week=30,
        qb_status_sources=joint.qb_status_sources,
    )
    out: dict[str, Any] = predict(targets, hist, sims=50, team_eff=eff, qb_eff=qb, joint=joint)[
        0
    ]["components"]["joint"]
    return out


def test_ir_scheduled_qb_discarded_and_healthy_depth_qb1_used() -> None:
    """BAL-like: schedule names an IR QB; healthy depth QB1 resolves, no block."""
    actual = _resolve(
        JointInputs(
            depth_qbs={"AAA": ("Healthy Starter", "AAA Qb")},
            qb_out_by_week={30: {"AAA": frozenset({"aaaqb"})}},
            qb_status_sources={"AAA": {"aaaqb": ("espn_roster:injured reserve",)}},
        )
    )
    assert actual["qb_names"][0] == "Healthy Starter"
    assert actual["qb_blockers"] == []
    assert actual["qb_resolution_method"] == {
        "AAA": "depth_chart_healthy_qb_after_unavailable_nflverse_schedule",
        "BBB": "nflverse_schedule",
    }
    assert actual["qb_sources_discarded"] == [
        {
            "team": "AAA",
            "source": "nflverse_schedule",
            "qb": "AAA Qb",
            "reason": ["espn_roster:injured reserve"],
        }
    ]
    assert actual["qb_identity"][0]["method"] != "gsis_id"


def test_two_healthy_conflicting_qbs_stay_blocked() -> None:
    actual = _resolve(
        JointInputs(depth_qbs={"AAA": ("Other Healthy", "AAA Qb")}, qb_out_by_week={30: {}})
    )
    assert actual["qb_blockers"] == ["AAA: scheduled QB conflicts with current depth QB1"]
    assert actual["qb_resolution_method"]["AAA"] == "blocked_healthy_qb_conflict"
    assert actual["qb_sources_discarded"] == []


def test_all_sources_injured_stays_blocked() -> None:
    actual = _resolve(
        JointInputs(
            depth_qbs={"AAA": ("Hurt One", "AAA Qb", "Hurt Two")},
            qb_out_by_week={30: {"AAA": frozenset({"aaaqb", "hurtone", "hurttwo"})}},
        )
    )
    assert actual["qb_blockers"] == ["AAA: unavailable QB has no cleared replacement"]
    assert actual["qb_resolution_method"]["AAA"] == "unresolved_no_healthy_qb"
    assert {row["qb"] for row in actual["qb_sources_discarded"]} == {
        "AAA Qb",
        "Hurt One",
        "Hurt Two",
    }


def test_espn_roster_parser_marks_ir_pup_suspended_and_out() -> None:
    from gbsv_nfl.providers.nflverse_qb_context import parse_espn_roster_qb_status

    def athlete(name: str, status: str, injuries: list[str], pos: str = "QB") -> dict[str, Any]:
        return {
            "displayName": name,
            "position": {"abbreviation": pos},
            "status": {"type": status},
            "injuries": [{"status": s} for s in injuries],
        }

    payload = json.dumps(
        {
            "athletes": [
                {
                    "items": [
                        athlete("Jacoby Brissett", "active", []),
                        athlete("Tyler Huntley", "day-to-day", ["Injured Reserve"]),
                        athlete("Pup Guy", "active", ["PUP"]),
                        athlete("Banned Guy", "suspended", []),
                        athlete("Week Out", "active", ["Out"]),
                        athlete("Maybe Guy", "active", ["Questionable"]),
                        athlete("Not Qb", "active", ["Injured Reserve"], pos="WR"),
                    ]
                }
            ]
        }
    ).encode()
    assert parse_espn_roster_qb_status(payload) == {
        "tylerhuntley": {"status": "Injured Reserve", "scope": "long"},
        "pupguy": {"status": "PUP", "scope": "long"},
        "bannedguy": {"status": "suspended", "scope": "long"},
        "weekout": {"status": "Out", "scope": "week"},
    }
