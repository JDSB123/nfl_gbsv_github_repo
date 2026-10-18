import json
from pathlib import Path
from typing import Any

from gbsv_nfl.evaluation import picks


def test_disagreeing_family_side_is_flagged_not_hidden(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    board = {
        "games": [
            {
                "game": {"game_id": "g1"},
                "preview": {
                    "total_edge_pts": -2.1,
                    "spread_edge_pts": 1.0,
                    "segments": {"1H": {"predicted_margin": 3.0}},
                },
            }
        ]
    }
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "latest.json").write_text(json.dumps(board))
    over = {"game_id": "g1", "segment": "FG", "market": "total", "side": "over", "decision": "LEAN"}
    home = {
        "game_id": "g1",
        "segment": "FG",
        "market": "spread",
        "side": "home",
        "decision": "LEAN",
    }
    dog = {
        "game_id": "g1",
        "segment": "1H",
        "market": "moneyline",
        "side": "away",
        "decision": "BET",
    }
    leans, bets = picks._annotate_family_agreement(tmp_path, [over, home, dog], [over, home], [dog])
    assert leans == [over, home] and bets == [dog]  # nothing is hidden
    assert over["family_conflict"] and over["board_direction"] == "under"
    assert not home["family_conflict"] and dog["family_conflict"]


def test_no_board_keeps_rows(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("gbsv_nfl.storage.blob_sync.open_container", lambda: None)
    row = {"game_id": "g1", "segment": "FG", "market": "total", "side": "over", "decision": "LEAN"}
    assert picks._annotate_family_agreement(tmp_path, [row], [row], []) == ([row], [])
