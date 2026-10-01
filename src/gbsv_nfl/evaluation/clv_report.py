"""Read-only closing-line-value reporting across captured games and books.

This module drives the strict :func:`gbsv_nfl.evaluation.clv.same_book_two_sided_clv`
primitive over every captured game, segment-market cell, and bookmaker, then
aggregates honest beat-close rates. It is diagnostic only: nothing here is wired
into model promotion or any gate. CLV is reported exactly where two comparable
same-book, two-sided no-vig prints exist and is reported unavailable otherwise;
no line-value equivalence is assumed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from statistics import fmean, median

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.clv import SelectionSide, same_book_two_sided_clv

_BASE_TO_MARKET: dict[str, Market] = {
    "home_win": Market.MONEYLINE,
    "home_cover": Market.SPREAD,
    "over": Market.TOTAL,
    "away_team_total": Market.AWAY_TEAM_TOTAL,
    "home_team_total": Market.HOME_TEAM_TOTAL,
}

_VALID_SELECTIONS: frozenset[str] = frozenset({"home", "away", "over", "under"})


@dataclass(frozen=True, slots=True)
class GameMeta:
    home_team_id: str
    away_team_id: str
    kickoff_utc: datetime


@dataclass(frozen=True, slots=True)
class CellClvSummary:
    segment: str
    market: str
    games_with_meta: int
    games_scored: int
    beat_close_games: int
    beat_close_rate: float | None
    mean_signed_clv: float | None
    median_signed_clv: float | None


@dataclass(frozen=True, slots=True)
class ClvReport:
    cells: tuple[CellClvSummary, ...]
    games_with_meta: int
    games_scored: int
    beat_close_games: int
    beat_close_rate: float | None
    mean_signed_clv: float | None


def target_to_cell(target: str) -> tuple[Segment, Market]:
    """Resolve a prediction target name to its segment-market cell.

    Raises ``KeyError`` for an unrecognised target so callers never silently
    drop a cell from the 15-cell scope.
    """
    if target.endswith("_1q"):
        segment, base = Segment.FIRST_QUARTER, target[:-3]
    elif target.endswith("_1h"):
        segment, base = Segment.FIRST_HALF, target[:-3]
    else:
        segment, base = Segment.FULL_GAME, target
    return segment, _BASE_TO_MARKET[base]


def _index_observations(
    observations: Sequence[OddsObservation],
) -> dict[tuple[str, Segment, Market], list[OddsObservation]]:
    index: dict[tuple[str, Segment, Market], list[OddsObservation]] = defaultdict(list)
    for observation in observations:
        if observation.is_live:
            continue
        index[(observation.game_id, observation.segment, observation.market)].append(observation)
    return index


def game_signed_clv_across_books(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    meta: GameMeta,
    selection_side: SelectionSide,
) -> float | None:
    """Median signed CLV across every book that yields a computable same-book value.

    Each book's value is an independent strict same-book, two-sided measurement.
    Returns ``None`` when no book has two comparable same-line pre-kickoff prints.
    """
    bookmakers = sorted({observation.bookmaker for observation in observations})
    per_book: list[float] = []
    for bookmaker in bookmakers:
        result = same_book_two_sided_clv(
            observations,
            game_id=game_id,
            segment=segment,
            market=market,
            bookmaker=bookmaker,
            home_team_id=meta.home_team_id,
            away_team_id=meta.away_team_id,
            kickoff_utc=meta.kickoff_utc,
            selection_side=selection_side,
        )
        if result.available and result.signed_clv is not None:
            per_book.append(result.signed_clv)
    if not per_book:
        return None
    return float(median(per_book))


def build_clv_report(
    predictions: Sequence[Mapping[str, object]],
    game_meta: Mapping[str, GameMeta],
    observations: Sequence[OddsObservation],
) -> ClvReport:
    """Aggregate strict same-book CLV across all predictions, cells, and books."""
    index = _index_observations(observations)
    cell_scored: dict[tuple[Segment, Market], list[float]] = defaultdict(list)
    cell_with_meta: dict[tuple[Segment, Market], int] = defaultdict(int)

    for prediction in predictions:
        target = prediction.get("target")
        side = prediction.get("side")
        game_id = prediction.get("game_id")
        if not isinstance(target, str) or not isinstance(game_id, str):
            continue
        if side not in _VALID_SELECTIONS:
            continue
        meta = game_meta.get(game_id)
        if meta is None:
            continue
        segment, market = target_to_cell(target)
        cell_with_meta[(segment, market)] += 1
        observations_for_cell = index.get((game_id, segment, market), [])
        if not observations_for_cell:
            continue
        signed = game_signed_clv_across_books(
            observations_for_cell,
            game_id=game_id,
            segment=segment,
            market=market,
            meta=meta,
            selection_side=side,  # type: ignore[arg-type]
        )
        if signed is not None:
            cell_scored[(segment, market)].append(signed)

    cells: list[CellClvSummary] = []
    all_signed: list[float] = []
    total_with_meta = 0
    for segment in Segment:
        for market in Market:
            key = (segment, market)
            with_meta = cell_with_meta.get(key, 0)
            scored_values = cell_scored.get(key, [])
            total_with_meta += with_meta
            all_signed.extend(scored_values)
            beat = sum(1 for value in scored_values if value > 0.0)
            cells.append(
                CellClvSummary(
                    segment=segment.value,
                    market=market.value,
                    games_with_meta=with_meta,
                    games_scored=len(scored_values),
                    beat_close_games=beat,
                    beat_close_rate=(beat / len(scored_values)) if scored_values else None,
                    mean_signed_clv=(fmean(scored_values)) if scored_values else None,
                    median_signed_clv=(float(median(scored_values))) if scored_values else None,
                )
            )

    beat_total = sum(1 for value in all_signed if value > 0.0)
    return ClvReport(
        cells=tuple(cells),
        games_with_meta=total_with_meta,
        games_scored=len(all_signed),
        beat_close_games=beat_total,
        beat_close_rate=(beat_total / len(all_signed)) if all_signed else None,
        mean_signed_clv=(fmean(all_signed)) if all_signed else None,
    )


def report_to_dict(report: ClvReport) -> dict[str, object]:
    return {
        "games_with_meta": report.games_with_meta,
        "games_scored": report.games_scored,
        "beat_close_games": report.beat_close_games,
        "beat_close_rate": report.beat_close_rate,
        "mean_signed_clv": report.mean_signed_clv,
        "cells": [asdict(cell) for cell in report.cells],
    }
