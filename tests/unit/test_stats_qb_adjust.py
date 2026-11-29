from __future__ import annotations

from dataclasses import dataclass

import pytest

from gbsv_nfl.models import stats_qb_adjust as qa


@dataclass
class _Q:
    season: int
    week: int
    team: str
    passer: str
    qb_epa_sum: float
    dropbacks: int


@dataclass
class _G:
    home: str
    away: str
    home_qb: str | None
    away_qb: str | None
    completed: bool = True


def test_qb_value_shrinks_and_uses_only_prior_games() -> None:
    wi = {(2026, w): w for w in range(1, 6)}
    rows = [_Q(2026, w, "AAA", "J.Good", 0.3 * 40, 40) for w in range(1, 6)]
    v = qa.qb_value_fn(rows, wi, now=3, halflife=16)
    # two prior games of 0.3 EPA/db, 80 dropbacks, shrunk to -0.05 with 50 pseudo-dropbacks
    w = 0.5 ** (1 / 16)
    exp = (12 * w + 12 - 50 * 0.05) / (40 * w + 40 + 50)
    assert v("Jake Good") == pytest.approx(exp)
    assert v("Unknown Rookie") == pytest.approx(qa.REPLACEMENT_EPA)


def test_recent_games_weigh_more_with_short_halflife() -> None:
    wi = {(2026, w): w for w in range(1, 10)}
    rows = [_Q(2026, w, "AAA", "J.Up", (0.4 if w >= 7 else -0.2) * 35, 35) for w in range(1, 9)]
    assert qa.qb_value_fn(rows, wi, 9, 4)("J Up") > qa.qb_value_fn(rows, wi, 9, 16)("J Up")


def test_backup_flag() -> None:
    hist = [_G("AAA", "BBB", "Al Starter", "Bo Other") for _ in range(6)]
    hist += [_G("AAA", "BBB", "Cy Backup", "Bo Other")]
    flag = qa.backup_fn(hist)
    assert flag("AAA", "Cy Backup") == 1.0
    assert flag("AAA", "Al Starter") == 0.0
    assert flag("ZZZ", "Anyone") == 0.0


def test_adjust_is_the_identity_since_round2_but_still_reports_qb_inputs() -> None:
    # ADR_MODEL_FIXES_ROUND2: both stacks dropped; served values are the base projection.
    m1, t1, f = qa.adjust(3.0, 45.0, qb_margin=(0.2, 0.0), qb_total=(0.1, 0.1), backup=(1, 0))
    assert (m1, t1) == (3.0, 45.0)
    assert f == {
        "qb_value_diff": pytest.approx(0.2),
        "qb_value_sum": pytest.approx(0.2),
        "backup_sum": 1.0,
    }
    assert qa.STACK_STATUS == "STACK_DROPPED_NO_OUT_OF_FOLD_EVIDENCE"


def test_adjust_direction_with_rollback_stacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        qa, "MARGIN_STACK", {"intercept": 0.644964, "margin": 0.954268, "qb_diff": 6.230461}
    )
    monkeypatch.setattr(
        qa,
        "TOTAL_STACK",
        {"intercept": 26.882434, "total": 0.406899, "qb_sum": 9.836012, "backup_sum": -2.159153},
    )
    m0, t0, _ = qa.adjust(3.0, 45.0, qb_margin=(0.0, 0.0), qb_total=(0.0, 0.0), backup=(0, 0))
    m1, _t1, f = qa.adjust(3.0, 45.0, qb_margin=(0.2, 0.0), qb_total=(0.1, 0.1), backup=(1, 0))
    assert m1 > m0 and f["qb_value_diff"] == pytest.approx(0.2)
    _m2, t2, _ = qa.adjust(3.0, 45.0, qb_margin=(0.0, 0.0), qb_total=(0.0, 0.0), backup=(1, 0))
    assert t2 < t0
