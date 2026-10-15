from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from gbsv_nfl.props import rec_yds_over as r


def test_to_american_and_median_convert_decimal() -> None:
    assert r.to_american(1.91) == pytest.approx(-109.9, abs=0.1)
    assert r.to_american(2.5) == 150.0
    assert r.to_american(-115) == -115.0
    assert r.median_price([1.8, 1.88, 1.88]) == pytest.approx(-113.6, abs=0.1)


def _store(tmp_path: Path) -> Any:
    store = r._Store.__new__(r._Store)
    store.container = None
    store.data_dir = tmp_path
    return store


def test_v1_ledger_reprices_unstarted_and_keeps_audit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 10, 15, 1, 0, tzinfo=UTC)
    old = {"game_id": "g-future", "kickoff_utc": "2026-10-16T00:15:00+00:00", "status": "pending"}
    done = {"game_id": "g-past", "kickoff_utc": "2026-10-10T00:15:00+00:00", "status": "won"}
    ledger: dict[str, Any] = {
        "season": 2026,
        "picks": {"a": old, "b": done},
        "games_priced": {"g-future": "x", "g-past": "y"},
    }
    assert r._reprice_unstarted_games(store, ledger, 2026, now)
    assert set(ledger["picks"]) == {"b"}
    assert ledger["superseded_v1"] == {"a": old}
    assert "g-future" not in ledger["games_priced"] and "g-past" in ledger["games_priced"]
    audit = store.get(f"{r.PREFIX}/audit/ledger_2026_pricing_v1.json")
    assert audit is not None and set(audit["picks"]) == {"a", "b"}
    assert not r._reprice_unstarted_games(store, ledger, 2026, now)
