"""Blank pre-game roof at a retractable-roof stadium is served as closed (2026-11-21).

docs/audits/ROOF_RULE_RESEARCH_2026-11-21.md
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gbsv_nfl.canonical.venues import (
    RETRACTABLE_ROOF_STADIUM_IDS,
    RoofType,
    pregame_roof_value,
    resolve_venue,
)
from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.models import stats_joint
from gbsv_nfl.models.stats_qb_adjust import TOTAL_STACK
from gbsv_nfl.pipeline import board
from gbsv_nfl.pipeline.feature_health import _is_outdoor
from gbsv_nfl.pipeline.forecast_weather import fill_missing_forecasts

NOW = datetime(2026, 11, 22, 5, 0, tzinfo=UTC)
KICK = datetime(2026, 11, 22, 18, 0, tzinfo=UTC)


def _record(venue: str, roof: object = None, game_id: str = "g") -> Any:
    return SimpleNamespace(
        game=SimpleNamespace(
            game_id=game_id,
            season=2026,
            week=11,
            status=GameStatus.SCHEDULED,
            scheduled_start_utc=KICK,
            home_team_id="DAL",
            away_team_id="TEN",
        ),
        venue_observation=SimpleNamespace(source_venue_id=venue, roof=roof),
        temp=None,
        wind=None,
        home_score=None,
        away_score=None,
        home_rest=7,
        away_rest=7,
        is_neutral_site=False,
        div_game=False,
    )


def test_maintained_list_is_the_five_retractable_home_stadiums() -> None:
    assert frozenset({"PHO00", "ATL97", "DAL00", "HOU00", "IND00"}) == (
        RETRACTABLE_ROOF_STADIUM_IDS
    )
    rows = json.loads(resources.read_text("gbsv_nfl.canonical", "venues_data.json"))
    known = {r["source_stadium_id"] for r in rows}
    for sid in RETRACTABLE_ROOF_STADIUM_IDS:
        assert sid in known
        assert not resolve_venue(sid).is_unresolved


@pytest.mark.parametrize(
    ("roof", "venue", "expected"),
    [
        (None, "DAL00", "closed"),
        ("", "ATL97", "closed"),
        (None, "PHO00", "closed"),
        (None, "hou00", "closed"),
        (RoofType.OPEN, "IND00", "open"),  # realized/announced roof always wins
        ("closed", "DAL00", "closed"),
        (None, "MET00", None),  # blank outdoor venue stays outdoors
        (RoofType.DOME, "DET00", "dome"),
        ("outdoors", "BUF00", "outdoors"),
        (None, None, None),
    ],
)
def test_pregame_roof_value(roof: object, venue: str | None, expected: str | None) -> None:
    assert pregame_roof_value(roof, venue) == expected


def test_board_roof_model_rows_and_weather_status_treat_blank_retractable_as_closed() -> None:
    rec = _record("DAL00")
    assert board._roof(rec) == "closed"
    assert board._roof(_record("MET00")) is None
    rows = board._to_rows([rec])
    assert rows[0].roof == "closed"  # stats_ensemble indoor -> dome=1, wind=0
    entry: dict[str, Any] = {
        "game": {"kickoff_utc": KICK.isoformat()},
        "prediction": {"weather_input": {}},
    }
    board._apply_weather_integrity(entry, board._roof(rec), NOW)
    assert entry["prediction"]["weather_integrity"]["status"] == "NOT_APPLICABLE_INDOOR"
    outdoor: dict[str, Any] = {
        "game": {"kickoff_utc": KICK.isoformat()},
        "prediction": {"weather_input": {}},
    }
    board._apply_weather_integrity(outdoor, board._roof(_record("MET00")), NOW)
    assert outdoor["prediction"]["weather_integrity"]["status"] == "BLOCKED"
    assert _is_outdoor(board._roof(rec)) is False
    assert _is_outdoor(board._roof(_record("MET00"))) is True


class _Blobs:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def download_blob(self, name: str) -> bytes | None:
        return self.store.get(name)

    def upload_blob(self, name: str, data: bytes) -> None:
        self.store[name] = data


class _NoFetch:
    def __init__(self) -> None:
        self.calls = 0

    def fetch_hourly(self, *args: Any) -> Any:
        self.calls += 1
        raise RuntimeError("offline")


def test_weather_fill_skips_blank_retractable_but_not_outdoor(tmp_path: Path) -> None:
    fetch = _NoFetch()
    summary = fill_missing_forecasts(
        [_record("DAL00", game_id="dal"), _record("MET00", roof="outdoors", game_id="nyg")],
        data_dir=tmp_path,
        container=_Blobs(),
        fetcher=fetch,
        now_utc=NOW,
    )
    assert summary["candidates"] == 1  # only the outdoor MET00 game


def test_closed_roof_total_effect_matches_research() -> None:
    """TEN@DAL 2026-11-22: dome 0 -> 1 and wind_excess 6.8 -> 0 added 1.775 to the served total
    under the pre-round-2 stack; 4.363 since the stack is the identity."""
    base = {
        k: 0.0
        for k in (
            "od_t",
            "po_t",
            "epa_t",
            "sr_t",
            "cold",
            "qb_h",
            "qb_a",
            "div",
            "qb_epa_s",
            "cont_s",
        )
    }
    outdoor = stats_joint.v3_total({**base, "dome": 0.0, "wind": 6.8})
    closed = stats_joint.v3_total({**base, "dome": 1.0, "wind": 0.0})
    assert closed - outdoor == pytest.approx(4.3630, abs=1e-3)
    # The research figure (1.775) used the pre-round-2 total stack slope 0.406899. Since
    # 2026-11-29 (ADR_MODEL_FIXES_ROUND2) the stack is the identity, so the served effect is
    # the v3 effect itself.
    assert 0.406899 * (closed - outdoor) == pytest.approx(1.775, abs=1e-3)
    assert TOTAL_STACK["total"] == 1.0
    assert TOTAL_STACK["total"] * (closed - outdoor) == pytest.approx(4.3630, abs=1e-3)
