from types import SimpleNamespace as NS
from typing import Any

from gbsv_nfl.models import stats_residual as R
from gbsv_nfl.providers.nflverse_pbp_efficiency import QbGameEfficiency, aggregate_pbp_all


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
