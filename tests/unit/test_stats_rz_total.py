"""Red-zone TD-rate total residual (docs/audits/FEATURE_TEST_2026-10-22.md)."""

from __future__ import annotations

from typing import Any

from gbsv_nfl.models import stats_rz_total as rz
from gbsv_nfl.providers.nflverse_pbp_efficiency import UnitGameEfficiency, aggregate_pbp_all


def _u(season: int, week: int, off: str, dfn: str, rate: float, drives: int) -> UnitGameEfficiency:
    return UnitGameEfficiency(
        season, week, off, dfn, 0.0, 0.5, 0.0, 0.0, 0.1, 0.01, 0.06, 0.4, rate, 0.0, drives
    )


def test_pools_prior_games_only_weighted_by_drives() -> None:
    units = [
        _u(2025, 18, "KC", "LV", 1.0, 4),
        _u(2026, 1, "KC", "BUF", 0.5, 2),
        _u(2026, 2, "KC", "NYJ", 0.0, 6),  # target week: excluded (no leakage)
    ]
    off, dfn = rz.team_rates(units, 2026, 2)
    assert off["KC"] == (5.0, 6.0)
    assert dfn["LV"] == (4.0, 4.0) and "NYJ" not in dfn
    lg = 0.5
    assert abs(rz.shrunk(off["KC"], lg) - ((5 + 20 * lg) / 26 - lg)) < 1e-12
    assert rz.shrunk(None, lg) == 0.0


def test_window_keeps_last_games() -> None:
    units = [_u(2026, w, "KC", "X", 1.0, 1) for w in range(1, 18)] + [
        _u(2025, 1, "KC", "X", 0.0, 50)
    ]
    off, _ = rz.team_rates(units, 2026, 18)
    assert off["KC"] == (16.0, 16.0)


def test_apply_shifts_total_not_margin() -> None:
    pred: dict[str, Any] = {
        "ensemble": {"total": 44.0, "home_points": 23.0, "away_points": 21.0, "home_margin": 2.0},
        "_totals": [40.0, 48.0],
    }
    rz.apply_to_prediction(pred, 1.0, 0.2)
    ens = pred["ensemble"]
    assert ens["total"] == 45.0 and ens["home_margin"] == 2.0
    assert ens["home_points"] - ens["away_points"] == 2.0
    assert pred["_totals"] == [41.0, 49.0]
    assert pred["components"]["rz_total_residual"]["total_adjustment"] == 1.0


def test_old_cache_rows_disable_feature() -> None:
    old = UnitGameEfficiency(2026, 1, "KC", "LV", 0.0, 0.5, 0.0, 0.0, 0.1, 0.0, 0.1, 0.4, 0.5, 0.0)
    assert old.rz_drives == 0 and not rz.has_drive_counts([old])
    assert rz.has_drive_counts([old, _u(2026, 1, "A", "B", 0.5, 2)])


def test_coefficients_present_and_positive() -> None:
    assert rz.COEFS is not None and rz.COEFS["beta"] > 0
    assert rz.total_adjustment(float(rz.COEFS["mu"])) == 0.0


def test_provider_counts_red_zone_drives() -> None:
    header = (
        "season,week,posteam,defteam,play_type,epa,success,"
        "yardline_100,down,drive,touchdown,td_team,yards_gained"
    )
    rows = [
        "2026,1,KC,LV,run,0.1,1,15,1,1,0,,3",
        "2026,1,KC,LV,pass,1.0,1,8,2,1,1,KC,8",
        "2026,1,KC,LV,run,-0.2,0,18,1,2,0,,0",
        "2026,1,KC,LV,run,0.0,0,40,1,3,0,,2",
    ]
    _, _, units = aggregate_pbp_all("\n".join([header, *rows]).encode())
    (u,) = units
    assert u.rz_drives == 2 and u.rz_td == 0.5
