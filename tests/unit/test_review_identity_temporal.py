"""Point-in-time identity regressions using synthetic, test-only player identities."""

from dataclasses import replace
from typing import Any

import pytest

from gbsv_nfl.models.qb_identity import QbIdentityIndex
from gbsv_nfl.models.stats_ensemble import GameRow, _joint_context
from gbsv_nfl.models.stats_joint import JointInputs, qb_change_flags, qbr_trailing
from gbsv_nfl.providers.nflverse_pbp_efficiency import QbGameEfficiency, UnitGameEfficiency
from gbsv_nfl.providers.nflverse_qb_context import QbrWeekRow


def test_future_qbr_team_row_cannot_disable_prior_cross_team_history() -> None:
    prior = QbrWeekRow(2026, 1, "OLD", "johntest", 90, 100)
    future = QbrWeekRow(2026, 3, "NEW", "johntest", 10, 100)
    wi = {(2026, 1): 1, (2026, 2): 2, (2026, 3): 3}
    before = qbr_trailing([prior], wi, 2)("NEW", "John Test")
    after = qbr_trailing([prior, future], wi, 2)("NEW", "John Test")
    assert before == pytest.approx(66.0)
    assert after == before


def test_future_identities_cannot_rewrite_historical_qb_change_flags() -> None:
    history = [
        GameRow(f"test-{w}", 2026, w, "AAA", "BBB", 24, 17, home_qb="J.Test") for w in range(1, 5)
    ]
    history.append(GameRow("changed", 2026, 5, "AAA", "BBB", 24, 17, home_qb="New Starter"))
    target = GameRow("target", 2026, 6, "AAA", "BBB", home_qb="John Test", home_qb_id="test-john")
    future = GameRow("future", 2026, 7, "CCC", "DDD", home_qb="Jack Test", home_qb_id="test-jack")
    historical = qb_change_flags(history, [target])[1]
    assert historical[-1] == (1, 0)
    assert qb_change_flags(history, [target, future])[1] == historical
    completed_future = replace(future, home_score=24, away_score=17)
    assert qb_change_flags([*history, completed_future], [])[1][: len(history)] == historical
    # The joint model supplies a richer current index; it must not rewrite old flags.
    current_index = QbIdentityIndex([("John Test", "test-john"), ("Jack Test", "test-jack")])
    assert qb_change_flags(history, [target], identity=current_index)[1] == historical


def test_future_target_week_cannot_change_an_earlier_target_qb_flag() -> None:
    history = [
        GameRow(f"test-{w}", 2026, w, "AAA", "BBB", 24, 17, home_qb="J.Test") for w in range(1, 5)
    ]
    target = GameRow("target", 2026, 5, "AAA", "BBB", home_qb="New Starter")
    later = [
        GameRow("later-one", 2026, 6, "CCC", "DDD", home_qb="John Test", home_qb_id="test-john"),
        GameRow("later-two", 2026, 7, "CCC", "DDD", home_qb="Jack Test", home_qb_id="test-jack"),
    ]
    assert qb_change_flags(history, [target])[0]["target"] == (1, 0)
    assert qb_change_flags(history, [target, *later])[0]["target"] == (1, 0)


@pytest.mark.parametrize(
    "target_id,injured,expected_name,expected_id",
    [
        ("test-john", True, "Kelly Backup", None),
        ("test-john", False, "John Test", "test-john"),
        ("test-unknown", True, None, "test-unknown"),
    ],
)
def test_id_only_target_resolves_known_name_before_supplied_injury_override(
    monkeypatch: pytest.MonkeyPatch,
    target_id: str,
    injured: bool,
    expected_name: str | None,
    expected_id: str | None,
) -> None:
    history = [
        GameRow(
            f"test-{w}",
            2026,
            w,
            "AAA",
            "BBB",
            24,
            17,
            home_qb="John Test",
            home_qb_id="test-john",
        )
        for w in range(1, 5)
    ]
    target = GameRow("target", 2026, 5, "AAA", "BBB", home_qb_id=target_id)
    qbs = [
        QbGameEfficiency(2026, 4, "AAA", "J.Test", 10, 50, "test-john"),
        QbGameEfficiency(2026, 4, "AAA", "K.Backup", -5, 25, "test-kelly"),
    ]
    units = [
        UnitGameEfficiency(
            2026, 4, "AAA", "BBB", 0.1, 0.45, 0.1, 0.1, 0.1, 0.02, 0.06, 0.4, 0.5, 0.0
        )
    ]
    joint = JointInputs(
        units=units,
        qb_out={"AAA": frozenset({"johntest"})} if injured else {},
        depth_qbs={"AAA": ("John Test", "Kelly Backup")},
    )
    monkeypatch.setattr("gbsv_nfl.models.stats_joint.unit_matchups", lambda *_args: {})
    eff: tuple[Any, dict[tuple[int, int], int], int] = (
        None,
        {(2026, w): w for w in range(1, 6)},
        5,
    )
    context = _joint_context(joint, eff, history, [target], ["AAA", "BBB"], qbs, 2026)
    assert context is not None
    assert context["names"]["target"][0] == expected_name
    assert context["ids"]["target"][0] == expected_id
    assert bool(context["overrides"]) is (target_id == "test-john" and injured)


def test_id_name_lookup_requires_a_unique_documented_full_name() -> None:
    index = QbIdentityIndex(
        [("John Test", "test-john"), ("J.Test", "test-john"), ("K.Backup", "test-kelly")]
    )
    assert index.full_name_for_id("test-john") == "John Test"
    assert index.full_name_for_id("test-kelly") is None
    assert index.full_name_for_id("test-unknown") is None
    conflicting = QbIdentityIndex([("John Test", "test-id"), ("Jack Test", "test-id")])
    assert conflicting.full_name_for_id("test-id") is None
