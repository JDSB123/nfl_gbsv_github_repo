from types import SimpleNamespace as NS
from typing import Any

from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.providers.nflverse_pbp_efficiency import QbGameEfficiency, aggregate_pbp_all
from gbsv_nfl.providers.nflverse_snap_counts import player_key


def _q(week: int, cp: float, epa: float, n: int = 30) -> QbGameEfficiency:
    return QbGameEfficiency(2026, week, "AAA", "J.Starter", epa * n, n, "00-1", cp * n, n)


def test_qb_form_uses_only_prior_games_and_skips_tiny_samples() -> None:
    qe = [_q(1, 2.0, 0.1), _q(2, 4.0, 0.3), _q(3, 50.0, 1.0, n=5), _q(4, 99.0, 9.0)]
    wi = {(2026, w): w for w in range(1, 6)}
    cp, epa, n = R.qb_form(qe, wi, 4)("J.Starter", "00-1")
    decay = 0.5 ** (1 / R.QB_HALFLIFE_GAMES)
    assert abs(cp - (2.0 * decay + 4.0) / (decay + 1)) < 1e-9
    assert n == 60.0 and epa is not None


def test_group_absences_weight_out_and_doubtful_by_prior_snap_share() -> None:
    snaps = [NS(season=2026, week=w, team="AAA", player_key="bigtackle", share=0.9) for w in (1, 2)]
    snaps.append(NS(season=2026, week=3, team="AAA", player_key="bigtackle", share=0.0))
    inj = [
        NS(
            season=2026,
            week=3,
            team_id="AAA",
            report_status="Out",
            position="T",
            full_name="Big Tackle",
        ),
        NS(
            season=2026,
            week=3,
            team_id="AAA",
            report_status="Questionable",
            position="CB",
            full_name="X",
        ),
    ]
    out = R.group_absences(snaps, inj, team="AAA", season=2026, week=3)
    assert out["ol"] == 0.9 and out["db"] == 0.0


def test_apply_shifts_margin_only() -> None:
    pred: dict[str, Any] = {
        "ensemble": {"home_margin": 3.0, "home_points": 24.0, "away_points": 21.0, "total": 45.0},
        "_margins": [3.0],
    }
    R.apply_to_prediction(pred, 1.0, {"qcp": 0.1}, lambda m: 0.5 + m / 100)
    ens = pred["ensemble"]
    assert ens["home_margin"] == 4.0 and ens["home_spread"] == -4.0 and ens["total"] == 45.0
    assert ens["home_points"] + ens["away_points"] == 45.0 and pred["_margins"] == [4.0]
    assert ens["home_win_prob"] == 0.54


def test_coefficients_cover_every_feature() -> None:
    assert R.COEFS is not None
    for k in R.FEATURES:
        assert k in R.COEFS["beta"] and R.COEFS["sd"][k] > 0
    zero = dict(R.COEFS["mu"])
    assert abs(R.margin_adjustment(zero)) < 1e-9


def test_pbp_aggregate_carries_qb_cpoe() -> None:
    header = (
        "season,week,posteam,defteam,play_type,epa,success,"
        "passer_player_name,passer_player_id,qb_dropback,qb_epa,cpoe\n"
    )
    rows = (
        "2026,1,AAA,BBB,pass,0.5,1,J.Starter,00-1,1,0.5,10\n"
        "2026,1,AAA,BBB,pass,-0.5,0,J.Starter,00-1,1,-0.5,\n"
    )
    _, qbs, _ = aggregate_pbp_all((header + rows).encode())
    assert qbs[0].dropbacks == 2 and qbs[0].cpoe_sum == 10.0 and qbs[0].cpoe_n == 1


# --- absence sign policy (2026-11-19) -------------------------------------------------------


def test_production_coefficients_respect_absence_upper_bounds() -> None:
    raw = R.raw_coefficients()
    for group in R.GROUPS:
        assert raw[group] <= R.ABSENCE_UPPER_BOUNDS[group] + 1e-12, group


def test_upper_bounds_are_the_smallest_base_penalty_in_each_group() -> None:
    base = R.BASE_INJURY_POINTS_PER_UNIT
    assert 1.0 < base < 1.1  # 0.807 x 1.185 + 0.212 x 0.379
    assert abs(R.ABSENCE_UPPER_BOUNDS["ol"] - base * 0.85 * 0.6) < 1e-12
    assert abs(R.ABSENCE_UPPER_BOUNDS["db"] - base * 0.85 * 0.4) < 1e-12
    assert R.ABSENCE_UPPER_BOUNDS["dep"] == 0.0


def test_opponent_missing_players_never_help_the_opponent() -> None:
    from gbsv_nfl.providers.nflverse_snap_counts import POSITION_WEIGHTS, STATUS_WEIGHTS

    for pos, group in R._GROUP_OF.items():
        for status in R.ABSENT_STATUSES:
            share = 0.9  # away starter Out/Doubtful
            inj_d = -STATUS_WEIGHTS[status] * POSITION_WEIGHTS.get(pos, 0.3) * share
            feats = {k: 0.0 for k in R.FEATURES}
            feats[group] = -share
            terms = R.absence_terms(feats, inj_d)
            assert terms["net_absence_margin"] is not None
            assert terms["net_absence_margin"] >= 0.0, (pos, status, terms)


def test_absence_terms_split_base_and_residual() -> None:
    feats = {k: 0.0 for k in R.FEATURES}
    feats["ol"] = -1.72
    terms = R.absence_terms(feats, -1.228)
    raw = R.raw_coefficients()
    assert terms["residual_absence_margin"] == round(raw["ol"] * -1.72, 3)
    assert terms["base_injury_margin"] == round(R.BASE_INJURY_POINTS_PER_UNIT * 1.228, 3)
    assert R.absence_terms(feats, None)["net_absence_margin"] is None


# --- research-only roster departures --------------------------------------------------------


def _roster(week: int, team: str, name: str, status: str = "ACT") -> Any:
    return NS(season=2026, week=week, team=team, status=status, full_name=name)


def _filler(team: str, weeks: range) -> list[Any]:
    return [_roster(w, team, f"Depth Guy{i}") for w in weeks for i in range(R.MIN_ROSTER_SIZE)]


def _snap(week: int, name: str, pos: str = "WR", share: float = 0.8, team: str = "IND") -> Any:
    return NS(season=2026, week=week, team=team, player_key=player_key(name), position=pos,
              share=share)  # fmt: skip


def test_departures_counts_traded_player_valued_like_injury_impact() -> None:
    rows = _filler("IND", range(1, 12)) + _filler("KC", range(1, 12))
    rows += [_roster(w, "IND", "Josh Downs") for w in range(1, 10)]
    rows += [_roster(w, "KC", "Josh Downs") for w in (10, 11)]
    snaps = [_snap(w, "Josh Downs") for w in range(4, 10)]
    value, gone = R.departures(snaps, R.RosterIndex(rows), [], team="IND", season=2026, week=11)
    assert gone and gone[0]["player"] == "joshdowns"
    assert value is not None and abs(value - 0.5 * 0.8) < 1e-9  # WR weight 0.5 x share


def test_departures_ignores_reserve_data_gaps_injured_and_ambiguous_names() -> None:
    rows = _filler("IND", range(1, 12)) + _filler("SF", range(1, 12))
    rows += [_roster(w, "IND", "On Reserve", "RES" if w > 8 else "ACT") for w in range(1, 12)]
    rows += [_roster(w, "IND", "Data Gap") for w in range(1, 8)]  # rows stop: no evidence
    rows += [_roster(w, "IND", "Hurt Guy") for w in range(1, 10)]
    rows += [_roster(w, "SF", "Hurt Guy") for w in (10, 11)]
    rows += [_roster(w, "IND", "Same Name") for w in range(1, 12)]
    rows += [_roster(w, "SF", "Same Name") for w in range(1, 12)]
    snaps = [_snap(w, n) for w in range(4, 10) for n in ("On Reserve", "Data Gap", "Hurt Guy")]
    snaps += [_snap(w, "Same Name") for w in range(4, 10)]
    inj = [NS(season=2026, week=11, team_id="IND", report_status="Out", full_name="Hurt Guy")]
    value, gone = R.departures(snaps, R.RosterIndex(rows), inj, team="IND", season=2026, week=11)
    assert value == 0.0 and gone == []


def test_departures_counts_release_with_cut_status() -> None:
    rows = _filler("IND", range(1, 12))
    rows += [_roster(w, "IND", "Germaine Pratt") for w in range(1, 8)]
    rows.append(_roster(8, "IND", "Germaine Pratt", "CUT"))
    snaps = [_snap(w, "Germaine Pratt", "LB", 0.6) for w in range(2, 8)]
    value, gone = R.departures(snaps, R.RosterIndex(rows), [], team="IND", season=2026, week=9)
    assert [g["player"] for g in gone] == ["germainepratt"]
    assert value is not None and abs(value - 0.3 * 0.6) < 1e-9


def test_departures_use_only_point_in_time_rosters_and_prior_snaps() -> None:
    # Traded after week 9's game: a week-9 feature must not see the week-10 roster move, and
    # snaps from the target week itself are never read.
    rows = _filler("IND", range(1, 12)) + _filler("KC", range(1, 12))
    rows += [_roster(w, "IND", "Josh Downs") for w in range(1, 10)]
    rows += [_roster(w, "KC", "Josh Downs") for w in (10, 11)]
    snaps = [_snap(w, "Josh Downs") for w in range(4, 9)] + [_snap(9, "Josh Downs", share=0.0)]
    idx = R.RosterIndex(rows)
    assert R.departures(snaps, idx, [], team="IND", season=2026, week=9) == (0.0, [])
    late = [*snaps, _snap(10, "Josh Downs", share=0.99, team="IND")]
    v10, _ = R.departures(late, idx, [], team="IND", season=2026, week=10)
    assert v10 is not None and abs(v10 - 0.5 * (5 * 0.8) / 6) < 1e-9  # week-10 0.99 unused
    assert R.departures(snaps, None, [], team="IND", season=2026, week=10) == (None, [])


def test_features_add_dep_only_for_research() -> None:
    fill = R.COEFS_V1["fill"]
    q = (None, None, 0.0)
    assert "dep" not in R.features(q, q, None, None, {}, {}, fill)
    assert R.features(q, q, None, None, {}, {}, fill, 0.2, 1.0)["dep"] == -0.8


def test_parse_weekly_roster_csv_keeps_membership_fields() -> None:
    from gbsv_nfl.providers.nflverse_rosters import parse_weekly_roster_csv

    payload = (
        b"season,team,position,status,full_name,pfr_id,week\n"
        b"2026,LAR,WR,ACT,Puka Nacua,NacuPu00,11\n"
        b"2026,IND,LB,CUT,Germaine Pratt,,8\n"
        b"x,IND,LB,ACT,Bad Row,,8\n"
    )
    rows = parse_weekly_roster_csv(payload)
    assert [(r.team, r.status, r.week) for r in rows] == [("LA", "ACT", 11), ("IND", "CUT", 8)]
    assert rows[0].pfr_id == "NacuPu00" and rows[1].pfr_id is None
