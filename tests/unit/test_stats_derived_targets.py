"""The five stub-quality targets: validated stats derivation, never a lean or a stake."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.evaluation import picks
from gbsv_nfl.evaluation.market_quotes import TwoSidedConsensus
from gbsv_nfl.evaluation.stats_card_source import (
    STATS_DERIVED_QUALITY,
    STATS_DERIVED_STATUS,
    STATS_DERIVED_TARGETS,
    STATS_UNVALIDATED_QUALITY,
)


def test_derived_target_set_matches_backtest_outcome() -> None:
    # over_1q failed the 2026 holdout vs the training mean, so it stays a stub.
    assert {
        "home_win",
        "fg_home_win",
        "home_win_1h",
        "home_win_1q",
        "away_team_total_1q",
        # 2026-10-23 revalidation after the QB identity correction
        "home_cover",
        "over",
        "away_team_total",
        "over_1h",
        "home_team_total_1h",
        "away_team_total_1h",
        "home_team_total_1q",
        # 2026-11-19 revalidation artifact (2026 holdout weeks 1-10)
        "home_team_total",
        "home_cover_1h",
        "home_cover_1q",
    } == STATS_DERIVED_TARGETS
    # Still fails the revalidation gate: stays a stub (blocked).
    assert "over_1q" not in STATS_DERIVED_TARGETS
    assert not STATS_DERIVED_QUALITY.endswith("_stub")
    assert STATS_UNVALIDATED_QUALITY.endswith("_stub")


def _quote() -> TwoSidedConsensus:
    return TwoSidedConsensus(
        p_primary=0.40,
        p_secondary=0.60,
        primary_side="home",
        secondary_side="away",
        line=None,
        book_count=3,
        books=("a", "b", "c"),
        quote_asof_utc=datetime(2026, 10, 22, 22, 0, tzinfo=UTC),
        primary_price_american=150,
        secondary_price_american=-170,
    )


@pytest.mark.parametrize(
    ("segment", "market", "target", "mode", "kind"),
    [
        ("FG", "moneyline", "home_win", "home_away", "classification"),
        ("1H", "moneyline", "home_win_1h", "home_away", "classification"),
        ("1Q", "moneyline", "home_win_1q", "home_away", "classification"),
        ("1Q", "away_team_total", "away_team_total_1q", "over_under", "regression"),
    ],
)
def test_large_edge_on_derived_target_is_pass_not_lean(
    segment: str, market: str, target: str, mode: str, kind: str
) -> None:
    prediction: dict[str, Any] = {
        "model_kind": kind,
        "projection_validation_status": STATS_DERIVED_STATUS,
    }
    try:
        row = picks._score_row(
            {},
            game=SimpleNamespace(home_team_id="CHI", away_team_id="NE"),
            feature={},
            prediction=prediction,
            quote=_quote(),
            p_home=0.70,  # +30pt edge on home: would be a LEAN for any promotable model
            model_quality=STATS_DERIVED_QUALITY,
            config=picks.CellConfig(segment, market, target, mode),
            unlock_staking=False,
        )
    except (KeyError, TypeError) as error:  # pragma: no cover - signature guard
        pytest.fail(f"_score_row signature changed: {error}")
    assert row["decision"] == "PASS"
    assert "not proven against the line" in row["reason"]
    assert row.get("edge") is not None  # the edge is still shown as research


def test_revalidation_artifact_fails_closed(tmp_path: Any) -> None:
    from gbsv_nfl.evaluation.stats_card_source import revalidated_targets

    assert revalidated_targets(tmp_path / "missing.json") == frozenset()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert revalidated_targets(bad) == frozenset()
    # a target listed as passed without a passing gate entry validates nothing
    doc = tmp_path / "doc.json"
    doc.write_text(
        '{"passed": ["over_1q", "home_cover_1q"], "gate": {"over_1q": {"passed": false},'
        ' "home_cover_1q": {"passed": true}}}',
        encoding="utf-8",
    )
    assert revalidated_targets(doc) == frozenset({"home_cover_1q"})


def test_shipped_artifact_matches_its_results_file() -> None:
    import hashlib
    import json
    from pathlib import Path

    from gbsv_nfl.evaluation.stats_card_source import REVALIDATION_ARTIFACT

    art = json.loads(REVALIDATION_ARTIFACT.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    raw = (root / art["results_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == art["results_sha256"]
    res = json.loads(raw)
    assert sorted(res["passed"]) == art["passed"] and "over_1q" in art["failed"]
