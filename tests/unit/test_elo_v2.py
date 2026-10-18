from dataclasses import replace

import pytest

from gbsv_nfl.models import elo, stats_joint
from gbsv_nfl.models.stats_ensemble import GameRow


def _g(i: int, home: str, away: str, hs: int | None, as_: int | None, **kw: object) -> GameRow:
    base = dict(
        game_id=f"g{i}",
        season=2024,
        week=i,
        home=home,
        away=away,
        home_score=hs,
        away_score=as_,
        gameday=f"2024-09-{10 + i:02d}",
    )
    base.update(kw)
    return GameRow(**base)  # type: ignore[arg-type]


HIST = [
    _g(1, "KC", "BAL", 27, 20, venue="KAN00"),
    _g(2, "BAL", "KC", 17, 24, venue="BAL00"),
    _g(3, "SEA", "KC", 10, 31, venue="SEA00"),
    _g(4, "KC", "SEA", 20, 23, venue="KAN00"),
]


def test_v1_params_match_legacy_elo_with_qb() -> None:
    _, flags = stats_joint.qb_change_flags(HIST, [])
    legacy = stats_joint.elo_with_qb(HIST, flags, k=20, hfa=35, revert=0.5)
    fitted = elo.fit(HIST, flags, elo.ELO_V1).ratings
    assert fitted == pytest.approx(legacy)


def test_projection_is_pregame_and_has_spread_and_win_prob() -> None:
    model = elo.fit(HIST, [(0, 0)] * len(HIST))
    target = _g(5, "KC", "BAL", None, None, venue="KAN00")
    proj = model.project(target)
    assert proj.home_spread_points == pytest.approx(
        (proj.home_elo - proj.away_elo + proj.adjustment) / elo.ELO_PER_POINT
    )
    assert 0.0 < proj.home_win_prob < 1.0
    assert (proj.home_win_prob > 0.5) == (proj.home_spread_points > 0)
    # A result for the target must not change its own pregame projection.
    scored = replace(target, home_score=0, away_score=50)
    assert model.project(scored).home_spread_points == proj.home_spread_points
    d = proj.as_dict()
    assert {"home_margin", "home_spread", "home_win_prob", "adjustment_elo"} <= set(d)


def test_rest_travel_qb_and_neutral_terms() -> None:
    params = elo.EloParams(hfa=40, qb=60, rest=5, travel=10, tz=8)
    model = elo.fit(HIST, [(0, 0)] * len(HIST), params)
    base = _g(5, "KC", "SEA", None, None, venue="KAN00", home_rest=7, away_rest=7)
    p0 = model.project(base)
    assert p0.parts["hfa"] == 40
    assert p0.parts["travel"] > 0  # Seattle travels ~1,500 miles to Kansas City
    assert p0.parts["tz"] == pytest.approx(8 * 2)  # Pacific -> Central
    rested = model.project(replace(base, home_rest=14, away_rest=6))
    assert rested.parts["rest"] == pytest.approx(5 * 7)  # clipped to 7 days
    qb = model.project(base, (1, 0))
    assert qb.parts["qb"] == -60
    neutral = model.project(replace(base, neutral=True, venue="LON02"))
    assert neutral.parts["hfa"] == 0
    # Both teams travel to London; Seattle travels farther and shifts 8h vs Kansas City's 6h.
    assert neutral.parts["travel"] > 0
    assert neutral.parts["tz"] == pytest.approx(8 * 2)


def test_offseason_regression_toward_mean() -> None:
    model = elo.fit(HIST, [(0, 0)] * len(HIST), elo.EloParams(revert=0.4))
    before = dict(model.ratings)
    nxt = _g(1, "KC", "BAL", None, None, season=2025, venue="KAN00")
    proj = model.project(nxt)
    assert proj.home_elo - elo.ELO_MEAN == pytest.approx((before["KC"] - elo.ELO_MEAN) * 0.6)


def test_unknown_venue_or_bad_timezone_is_zero_travel() -> None:
    model = elo.fit(HIST, [(0, 0)] * len(HIST))
    proj = model.project(_g(5, "KC", "SEA", None, None, venue="NOPE99"))
    assert proj.parts["travel"] == 0 and proj.parts["tz"] == 0
    # FRA00 is stored with a non-IANA zone name; it must still resolve.
    fra = model.project(_g(6, "KC", "SEA", None, None, neutral=True, venue="FRA00"))
    assert fra.parts["tz"] != 0 or elo.ELO_V2.tz == 0
