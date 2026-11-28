"""Static HTML and CSV operator views. No fabricated quotes."""

import csv
import html
from collections.abc import Sequence
from pathlib import Path

from gbsv_nfl.domain.markets import EXPECTED_CELLS
from gbsv_nfl.domain.models import CanonicalGame, MarketState


def write_cells_csv(
    path: Path,
    rows: Sequence[tuple[CanonicalGame, tuple[MarketState, ...]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "game_id",
                "season",
                "week",
                "kickoff_utc",
                "home_team_id",
                "away_team_id",
                "status",
                "segment",
                "market",
                "availability",
                "decision",
                "provider",
                "bookmaker",
                "reason",
            ]
        )
        for game, cells in rows:
            for cell in cells:
                writer.writerow(
                    [
                        game.game_id,
                        game.season,
                        game.week,
                        game.scheduled_start_utc.isoformat(),
                        game.home_team_id,
                        game.away_team_id,
                        game.status.value,
                        cell.segment.value,
                        cell.market.value,
                        cell.availability.value,
                        cell.decision.value,
                        cell.provider or "",
                        cell.bookmaker or "",
                        cell.reason or "",
                    ]
                )


def write_cells_html(
    path: Path,
    rows: Sequence[tuple[CanonicalGame, tuple[MarketState, ...]]],
    *,
    title: str,
    generated_at_utc: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [_game_block(game, cells) for game, cells in rows]
    body = "\n".join(blocks) if blocks else "<p>No games in this snapshot.</p>"
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 24px; color: #102033; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #526070; margin-bottom: 24px; }}
    .game {{ border: 1px solid #d5dee7; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #e6edf3; text-align: left; padding: 6px 8px; }}
    .AVAILABLE {{ color: #0b6e4f; font-weight: 600; }}
    .UNAVAILABLE {{ color: #9b2335; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="meta">Generated {html.escape(generated_at_utc)}. 15 cells/game.</p>
  {body}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def _game_block(game: CanonicalGame, cells: tuple[MarketState, ...]) -> str:
    quoted = sum(cell.availability.value == "AVAILABLE" for cell in cells)
    rows = []
    by_key = {(cell.segment, cell.market): cell for cell in cells}
    for expected in EXPECTED_CELLS:
        cell = by_key[(expected.segment, expected.market)]
        status_class = html.escape(cell.availability.value)
        rows.append(
            "<tr>"
            f"<td>{html.escape(cell.segment.value)}</td>"
            f"<td>{html.escape(cell.market.value)}</td>"
            f"<td class=\"{status_class}\">{status_class}</td>"
            f"<td>{html.escape(cell.decision.value)}</td>"
            f"<td>{html.escape(cell.reason or '')}</td>"
            "</tr>"
        )
    return (
        f'<section class="game"><h2>{html.escape(game.away_team_id)} @ '
        f"{html.escape(game.home_team_id)}</h2>"
        f"<p>{html.escape(game.game_id)} · week {game.week} · "
        f"{html.escape(game.scheduled_start_utc.isoformat())} · quoted {quoted}/15</p>"
        "<table><thead><tr><th>Segment</th><th>Market</th><th>Availability</th>"
        "<th>Decision</th><th>Reason</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></section>"
    )
