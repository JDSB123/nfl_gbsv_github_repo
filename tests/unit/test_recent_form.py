from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.pipeline.recent_form import recent_team_form
from gbsv_nfl.providers.nflverse_pbp_efficiency import TeamGameEfficiency


def test_recent_form_uses_actual_prior_games_and_reports_pbp_missingness() -> None:
    played = [
        GameRow("g1", 2026, 1, "LA", "BUF", 20, 10),
        GameRow("g3", 2026, 3, "BUF", "LA", 21, 28),
        GameRow("g4", 2026, 4, "LA", "BUF", 35, 14),
        GameRow("future", 2026, 6, "LA", "BUF", 100, 0),
    ]
    target = GameRow("target", 2026, 6, "LAR", "BUF")
    pbp = [
        TeamGameEfficiency(2026, 3, "LA", "BUF", 0.2, 0.5, 50),
        TeamGameEfficiency(2026, 4, "LAR", "BUF", 0.4, 0.6, 100),
        TeamGameEfficiency(2026, 4, "BUF", "LA", -0.1, 0.4, 60),
        TeamGameEfficiency(2026, 6, "LA", "BUF", 10.0, 1.0, 100),
    ]
    form = recent_team_form([target], played, pbp)["target"]
    home = form["teams"]["home"]["windows"]["3"]
    assert home["game_ids"] == ["g4", "g3", "g1"]
    assert home["points_for_per_game"] == 27.67
    assert home["offense"]["games"] == 2
    assert home["offense"]["epa_per_play"] == 0.3333
    assert home["defense_allowed"]["games"] == 1
    assert form["teams"]["home"]["windows"]["8"]["games"] == 3


def test_recent_form_does_not_impute_absent_or_ambiguous_pbp() -> None:
    target = GameRow("t", 2026, 2, "LA", "BUF")
    history = [GameRow("g", 2026, 1, "LA", "BUF", 20, 10)]
    row = TeamGameEfficiency(2026, 1, "LA", "BUF", 0.2, 0.5, 50)
    result = recent_team_form([target], history, [row, row])["t"]
    home = result["teams"]["home"]["windows"]["3"]
    assert home["games"] == 1
    assert home["offense"]["games"] == 0
    assert home["offense"]["epa_per_play"] is None
