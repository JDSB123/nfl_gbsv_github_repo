import csv
import io

from gbsv_nfl.models.player_production_research import (
    REQUIRED_COLUMNS,
    PlayerGame,
    aggregate_players,
    player_form_features,
)
from gbsv_nfl.models.stats_ensemble import GameRow


def test_player_aggregation_counts_ids_and_not_turnover_tackles() -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=sorted(REQUIRED_COLUMNS))
    writer.writeheader()
    common = {"game_id": "g", "posteam": "LAR", "defteam": "BUF", "play_type": "pass"}
    writer.writerow({
        **common, "pass_attempt": "1", "receiver_player_id": "r1", "receiving_yards": "12",
        "solo_tackle_1_player_id": "d1", "assist_tackle_1_player_id": "d1",
    })
    writer.writerow({
        **common, "pass_attempt": "1", "receiver_player_id": "r2", "receiving_yards": "0",
        "interception": "1", "solo_tackle_1_player_id": "d2",
    })
    writer.writerow({
        **common, "play_type": "run", "rush_attempt": "1", "rusher_player_id": "b1",
        "rushing_yards": "-2", "solo_tackle_1_player_id": "d3",
    })
    games = aggregate_players(buf.getvalue().encode())
    assert games[("g", "LA")].targets.total() == 2
    assert sum(games[("g", "LA")].receiving.values()) == 12
    assert sum(games[("g", "LA")].rushing.values()) == -2
    assert games[("g", "BUF")].tackles == {"d1": 1, "d3": 1}


def _player_game(yards: int) -> PlayerGame:
    row = PlayerGame()
    row.targets.update({"r1": 3, "r2": 1})
    row.receiving.update({"r1": yards, "r2": 10})
    row.rushes.update({"b1": 5})
    row.rushing.update({"b1": 20})
    row.tackles.update({"d1": 3, "d2": 1})
    return row


def test_player_features_exclude_target_week_and_missing_games() -> None:
    history = [GameRow(str(w), 2026, w, "LA", "BUF", 20, 10) for w in range(1, 7)]
    target = GameRow("6", 2026, 6, "LAR", "BUF")
    games = {(str(w), team): _player_game(w * 10) for w in range(1, 7)
             for team in ("LA", "BUF")}
    result = player_form_features(target, history, games)
    assert result["player_home_receiving_yards_per_game"] == 40
    assert result["player_home_top_receiver_yards_per_game"] == 30
    assert result["player_home_target_hhi"] == 0.625
    games[("6", "LA")] = _player_game(9999)
    assert player_form_features(target, history, games) == result
    del games[("3", "LA")]
    result = player_form_features(target, history, games)
    assert result["player_home_target_hhi"] is None
    assert result["player_away_target_hhi"] == 0.625


def test_missing_schema_is_not_a_zero_stat() -> None:
    assert aggregate_players(b"game_id,posteam\ng,LA\n") == {}
