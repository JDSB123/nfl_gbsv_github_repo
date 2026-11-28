from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.dashboard.render import write_cells_csv, write_cells_html
from gbsv_nfl.domain.markets import EXPECTED_CELLS_PER_GAME
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.evaluation.cells import build_game_cells


def test_unquoted_game_emits_fifteen_unavailable_cells() -> None:
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 20, 20, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
    )
    cells = build_game_cells(game, ())
    assert len(cells) == EXPECTED_CELLS_PER_GAME
    assert {cell.availability.value for cell in cells} == {"UNAVAILABLE"}
    assert {cell.decision.value for cell in cells} == {"UNAVAILABLE"}


def test_dashboard_writes_html_and_csv(tmp_path: Path) -> None:
    game = CanonicalGame(
        game_id="game-1",
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=datetime(2026, 9, 10, 20, 20, tzinfo=UTC),
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 30, tzinfo=UTC),
    )
    cells = build_game_cells(game, ())
    html_path = tmp_path / "dashboard.html"
    csv_path = tmp_path / "live_cells.csv"
    write_cells_html(
        html_path,
        [(game, cells)],
        title="test",
        generated_at_utc="2026-08-30T00:00:00+00:00",
    )
    write_cells_csv(csv_path, [(game, cells)])
    html = html_path.read_text(encoding="utf-8")
    assert "quoted 0/15" in html
    assert "UNAVAILABLE" in html
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.count("\n") == 16
