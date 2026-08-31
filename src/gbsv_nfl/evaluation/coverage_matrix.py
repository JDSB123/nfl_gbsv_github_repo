"""Book-by-cell coverage. Union-across-books is not book-complete."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, OddsObservation


@dataclass(frozen=True, slots=True)
class CellBookCoverage:
    season: int | None
    bookmaker: str
    segment: Segment
    market: Market
    games_with_quote: int
    two_print_games: int


@dataclass(frozen=True, slots=True)
class CoverageMatrix:
    observation_count: int
    game_count: int
    book_count: int
    full_15_book_game_count: int
    max_quoted_cells_by_book: int
    max_quoted_cells_union: int
    rows: tuple[CellBookCoverage, ...]


def _season_for_game(
    game_id: str,
    games: Mapping[str, CanonicalGame],
) -> int | None:
    game = games.get(game_id)
    return game.season if game is not None else None


def build_coverage_matrix(
    observations: Sequence[OddsObservation],
    games: Sequence[CanonicalGame] = (),
) -> CoverageMatrix:
    game_index = {game.game_id: game for game in games}
    stamps: dict[tuple[int | None, str, str, Segment, Market], set[datetime]] = defaultdict(set)
    cells_by_book_game: dict[tuple[str, str], set[tuple[Segment, Market]]] = defaultdict(set)
    union_cells: dict[str, set[tuple[Segment, Market]]] = defaultdict(set)
    for observation in observations:
        season = _season_for_game(observation.game_id, game_index)
        key = (
            season,
            observation.bookmaker,
            observation.game_id,
            observation.segment,
            observation.market,
        )
        stamps[key].add(observation.provider_timestamp_utc)
        cells_by_book_game[(observation.bookmaker, observation.game_id)].add(
            (observation.segment, observation.market)
        )
        union_cells[observation.game_id].add((observation.segment, observation.market))

    quoted: dict[tuple[int | None, str, Segment, Market], set[str]] = defaultdict(set)
    two_print: dict[tuple[int | None, str, Segment, Market], set[str]] = defaultdict(set)
    for (season, bookmaker, game_id, segment, market), times in stamps.items():
        quoted[(season, bookmaker, segment, market)].add(game_id)
        if len(times) >= 2:
            two_print[(season, bookmaker, segment, market)].add(game_id)

    books = sorted({bookmaker for _, bookmaker, _, _, _ in stamps})
    seasons = sorted(
        {season for season, _, _, _, _ in stamps},
        key=lambda item: (item is None, item),
    )
    rows: list[CellBookCoverage] = []
    for season in seasons:
        for bookmaker in books:
            for cell in EXPECTED_CELLS:
                cell_key = (season, bookmaker, cell.segment, cell.market)
                rows.append(
                    CellBookCoverage(
                        season=season,
                        bookmaker=bookmaker,
                        segment=cell.segment,
                        market=cell.market,
                        games_with_quote=len(quoted.get(cell_key, set())),
                        two_print_games=len(two_print.get(cell_key, set())),
                    )
                )

    book_game_counts = [len(cells) for cells in cells_by_book_game.values()]
    union_counts = [len(cells) for cells in union_cells.values()]
    full_15 = sum(count == 15 for count in book_game_counts)
    return CoverageMatrix(
        observation_count=len(observations),
        game_count=len({observation.game_id for observation in observations}),
        book_count=len(books),
        full_15_book_game_count=full_15,
        max_quoted_cells_by_book=max(book_game_counts, default=0),
        max_quoted_cells_union=max(union_counts, default=0),
        rows=tuple(rows),
    )


def matrix_dict(matrix: CoverageMatrix) -> dict[str, object]:
    return {
        "observation_count": matrix.observation_count,
        "game_count": matrix.game_count,
        "book_count": matrix.book_count,
        "full_15_book_game_count": matrix.full_15_book_game_count,
        "max_quoted_cells_by_book": matrix.max_quoted_cells_by_book,
        "max_quoted_cells_union": matrix.max_quoted_cells_union,
        "rows": [
            {
                "season": row.season,
                "bookmaker": row.bookmaker,
                "segment": row.segment.value,
                "market": row.market.value,
                "games_with_quote": row.games_with_quote,
                "two_print_games": row.two_print_games,
            }
            for row in matrix.rows
        ],
    }
