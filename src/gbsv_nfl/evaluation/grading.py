"""Settle all 15 cells. Pushes and missing period scores stay unlabeled."""

from enum import StrEnum

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import FrozenModel
from gbsv_nfl.evaluation.predictions import PredictionCell


class GradeResult(StrEnum):
    WIN = "WIN"
    LOSS = "LOSS"
    PUSH = "PUSH"
    VOID = "VOID"
    UNGRADED = "UNGRADED"


class CellGrade(FrozenModel):
    game_id: str
    segment: Segment
    market: Market
    grade: GradeResult
    home_score: int | None = None
    away_score: int | None = None
    line: float | None = None
    reason: str


def _require_scores(home: int | None, away: int | None) -> str | None:
    if home is None or away is None:
        return "missing period or final scores"
    return None


def _moneyline(home: int, away: int) -> GradeResult:
    if home == away:
        return GradeResult.PUSH
    return GradeResult.WIN if home > away else GradeResult.LOSS


def _spread(home: int, away: int, line: float | None) -> tuple[GradeResult, str]:
    if line is None:
        return GradeResult.UNGRADED, "no spread line"
    margin = home + line - away
    if margin == 0:
        return GradeResult.PUSH, "landed on spread"
    return (GradeResult.WIN if margin > 0 else GradeResult.LOSS), "home-cover grading"


def _total(home: int, away: int, line: float | None) -> tuple[GradeResult, str]:
    if line is None:
        return GradeResult.UNGRADED, "no total line"
    combined = home + away
    if combined == line:
        return GradeResult.PUSH, "landed on total"
    return (GradeResult.WIN if combined > line else GradeResult.LOSS), "over grading"


def _team_total(
    scored: int | None, line: float | None, *, label: str
) -> tuple[GradeResult, str]:
    if scored is None:
        return GradeResult.UNGRADED, f"missing {label} score"
    if line is None:
        return GradeResult.UNGRADED, f"no {label} line"
    if scored == line:
        return GradeResult.PUSH, f"landed on {label}"
    return (GradeResult.WIN if scored > line else GradeResult.LOSS), f"{label} over grading"


def grade_cell(
    cell: PredictionCell,
    *,
    fg_home: int | None,
    fg_away: int | None,
    h1_home: int | None = None,
    h1_away: int | None = None,
    q1_home: int | None = None,
    q1_away: int | None = None,
    void: bool = False,
) -> CellGrade:
    if void:
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=GradeResult.VOID,
            reason="game voided or cancelled",
        )
    if cell.segment is Segment.FULL_GAME:
        home, away = fg_home, fg_away
    elif cell.segment is Segment.FIRST_HALF:
        home, away = h1_home, h1_away
    else:
        home, away = q1_home, q1_away
    missing = _require_scores(home, away)
    if missing and cell.market not in {Market.HOME_TEAM_TOTAL, Market.AWAY_TEAM_TOTAL}:
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=GradeResult.UNGRADED,
            home_score=home,
            away_score=away,
            line=cell.line,
            reason=missing,
        )
    if cell.market is Market.MONEYLINE:
        assert home is not None and away is not None
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=_moneyline(home, away),
            home_score=home,
            away_score=away,
            line=cell.line,
            reason="home-win grading; ties are PUSH",
        )
    if cell.market is Market.SPREAD:
        assert home is not None and away is not None
        grade, reason = _spread(home, away, cell.line)
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=grade,
            home_score=home,
            away_score=away,
            line=cell.line,
            reason=reason,
        )
    if cell.market is Market.TOTAL:
        assert home is not None and away is not None
        grade, reason = _total(home, away, cell.line)
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=grade,
            home_score=home,
            away_score=away,
            line=cell.line,
            reason=reason,
        )
    if cell.market is Market.HOME_TEAM_TOTAL:
        grade, reason = _team_total(home, cell.line, label="home team total")
        return CellGrade(
            game_id=cell.game_id,
            segment=cell.segment,
            market=cell.market,
            grade=grade,
            home_score=home,
            away_score=away,
            line=cell.line,
            reason=reason,
        )
    grade, reason = _team_total(away, cell.line, label="away team total")
    return CellGrade(
        game_id=cell.game_id,
        segment=cell.segment,
        market=cell.market,
        grade=grade,
        home_score=home,
        away_score=away,
        line=cell.line,
        reason=reason,
    )


def grade_board(
    cells: tuple[PredictionCell, ...],
    *,
    fg_home: int | None,
    fg_away: int | None,
    h1_home: int | None = None,
    h1_away: int | None = None,
    q1_home: int | None = None,
    q1_away: int | None = None,
    void: bool = False,
) -> tuple[CellGrade, ...]:
    grades = tuple(
        grade_cell(
            cell,
            fg_home=fg_home,
            fg_away=fg_away,
            h1_home=h1_home,
            h1_away=h1_away,
            q1_home=q1_home,
            q1_away=q1_away,
            void=void,
        )
        for cell in cells
    )
    if len(grades) != len(EXPECTED_CELLS):
        raise RuntimeError("grading must cover every emitted cell")
    return grades
