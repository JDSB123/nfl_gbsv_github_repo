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
from gbsv_nfl.evaluation.clv import TIE_TOLERANCE, SelectionSide, same_book_two_sided_clv

_BASE_TO_MARKET: dict[str, Market] = {
    "home_win": Market.MONEYLINE,
    "home_cover": Market.SPREAD,
    "over": Market.TOTAL,
    "away_team_total": Market.AWAY_TEAM_TOTAL,
    "home_team_total": Market.HOME_TEAM_TOTAL,
}

_VALID_SELECTIONS: frozenset[str] = frozenset({"home", "away", "over", "under"})

# Stable buckets for why a game-cell could not be scored ("missingness is data").
REASON_NO_OBSERVATIONS = "no_observations"
REASON_INSUFFICIENT_SNAPSHOTS = "insufficient_snapshots"
REASON_LINE_CHANGED = "line_changed"
REASON_NO_DECISION_SNAPSHOT = "no_snapshot_at_decision_time"
REASON_OTHER = "other"


def _classify_reason(reason: str | None) -> str:
    if reason is None:
        return REASON_OTHER
    if "fewer than two" in reason:
        return REASON_INSUFFICIENT_SNAPSHOTS
    if "line changed" in reason:
        return REASON_LINE_CHANGED
    if "at or before the decision time" in reason:
        return REASON_NO_DECISION_SNAPSHOT
    return REASON_OTHER


@dataclass(frozen=True, slots=True)
class GameMeta:
    home_team_id: str
    away_team_id: str
    kickoff_utc: datetime
    # When the pick was decided (feature as-of). CLV entry price is taken at this time;
    # None falls back to the earliest captured snapshot (legacy, market drift only).
    entry_as_of_utc: datetime | None = None


@dataclass(frozen=True, slots=True)
class GameClvOutcome:
    signed_clv: float | None
    unavailable_reason: str | None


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
    unavailable_reasons: dict[str, int]
    tie_close_games: int = 0
    lose_close_games: int = 0
    # beat / (beat + lose): ties (unchanged price) are neither a beat nor a loss.
    beat_rate_excluding_ties: float | None = None
    # decision_time | earliest_snapshot | mixed, over the predictions in this cell.
    entry_anchor: str | None = None


def _anchor_label(anchors: set[bool]) -> str | None:
    """Summarise which entry method produced a set of scored values."""
    if not anchors:
        return None
    if anchors == {True}:
        return "decision_time"
    if anchors == {False}:
        return "earliest_snapshot"
    return "mixed"


@dataclass(frozen=True, slots=True)
class ClvReport:
    cells: tuple[CellClvSummary, ...]
    games_with_meta: int
    games_scored: int
    beat_close_games: int
    beat_close_rate: float | None
    mean_signed_clv: float | None
    unavailable_reasons: dict[str, int]
    tie_close_games: int = 0
    lose_close_games: int = 0
    beat_rate_excluding_ties: float | None = None
    entry_anchor: str = "earliest_snapshot"


def _outcome_counts(values: Sequence[float]) -> tuple[int, int, int, int, float | None]:
    """(legacy strict beats, beats, ties, losses, beat rate excluding ties).

    ``legacy`` is the pre-registered ``signed > 0`` count that feeds ``beat_close_*``
    (identical to ``models/quality.py``); the tolerance-based beat/tie/lose split is
    reported alongside it and never changes the gate.
    """
    legacy = sum(1 for v in values if v > 0.0)
    beat = sum(1 for v in values if v > TIE_TOLERANCE)
    lose = sum(1 for v in values if v < -TIE_TOLERANCE)
    tie = len(values) - beat - lose
    return legacy, beat, tie, lose, (beat / (beat + lose)) if beat + lose else None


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


def game_clv_outcome_across_books(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    meta: GameMeta,
    selection_side: SelectionSide,
) -> GameClvOutcome:
    """Median signed CLV across books, plus the dominant reason when unavailable.

    Each book's value is an independent strict same-book, two-sided measurement.
    When no book is computable, the most common per-book unavailability reason is
    reported so missingness is surfaced rather than hidden.
    """
    bookmakers = sorted({observation.bookmaker for observation in observations})
    per_book: list[float] = []
    reason_counts: dict[str, int] = defaultdict(int)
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
            entry_as_of_utc=meta.entry_as_of_utc,
        )
        if result.available and result.signed_clv is not None:
            per_book.append(result.signed_clv)
        else:
            reason_counts[_classify_reason(result.reason)] += 1
    if per_book:
        return GameClvOutcome(signed_clv=float(median(per_book)), unavailable_reason=None)
    if not reason_counts:
        return GameClvOutcome(signed_clv=None, unavailable_reason=REASON_NO_OBSERVATIONS)
    dominant = max(sorted(reason_counts), key=lambda reason: reason_counts[reason])
    return GameClvOutcome(signed_clv=None, unavailable_reason=dominant)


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

    Thin wrapper over :func:`game_clv_outcome_across_books` that drops the reason.
    """
    return game_clv_outcome_across_books(
        observations,
        game_id=game_id,
        segment=segment,
        market=market,
        meta=meta,
        selection_side=selection_side,
    ).signed_clv


def per_prediction_clv(
    predictions: Sequence[Mapping[str, object]],
    game_meta: Mapping[str, GameMeta],
    observations: Sequence[OddsObservation],
) -> dict[tuple[str, str], GameClvOutcome]:
    """Real per-``(game_id, target)`` signed CLV from captured same-book prints.

    Drives the strict :func:`same_book_two_sided_clv` primitive (via
    :func:`game_clv_outcome_across_books`) for every prediction that carries a
    valid picked side and game metadata. Rows without a valid side or metadata
    are omitted so callers keep their existing value. Rows with metadata but no
    captured prints are returned with ``REASON_NO_OBSERVATIONS`` so missingness
    is surfaced rather than hidden. No line-value equivalence is assumed.
    """
    index = _index_observations(observations)
    outcomes: dict[tuple[str, str], GameClvOutcome] = {}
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
        observations_for_cell = index.get((game_id, segment, market), [])
        if not observations_for_cell:
            outcomes[(game_id, target)] = GameClvOutcome(
                signed_clv=None, unavailable_reason=REASON_NO_OBSERVATIONS
            )
            continue
        outcomes[(game_id, target)] = game_clv_outcome_across_books(
            observations_for_cell,
            game_id=game_id,
            segment=segment,
            market=market,
            meta=meta,
            selection_side=side,  # type: ignore[arg-type]
        )
    return outcomes


def build_clv_report(
    predictions: Sequence[Mapping[str, object]],
    game_meta: Mapping[str, GameMeta],
    observations: Sequence[OddsObservation],
) -> ClvReport:
    """Aggregate strict same-book CLV across all predictions, cells, and books."""
    index = _index_observations(observations)
    cell_scored: dict[tuple[Segment, Market], list[float]] = defaultdict(list)
    cell_with_meta: dict[tuple[Segment, Market], int] = defaultdict(int)
    cell_reasons: dict[tuple[Segment, Market], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    cell_anchors: dict[tuple[Segment, Market], set[bool]] = defaultdict(set)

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
            cell_reasons[(segment, market)][REASON_NO_OBSERVATIONS] += 1
            continue
        outcome = game_clv_outcome_across_books(
            observations_for_cell,
            game_id=game_id,
            segment=segment,
            market=market,
            meta=meta,
            selection_side=side,  # type: ignore[arg-type]
        )
        if outcome.signed_clv is not None:
            cell_scored[(segment, market)].append(outcome.signed_clv)
            cell_anchors[(segment, market)].add(meta.entry_as_of_utc is not None)
        else:
            cell_reasons[(segment, market)][outcome.unavailable_reason or REASON_OTHER] += 1

    cells: list[CellClvSummary] = []
    all_signed: list[float] = []
    overall_reasons: dict[str, int] = defaultdict(int)
    total_with_meta = 0
    for segment in Segment:
        for market in Market:
            key = (segment, market)
            with_meta = cell_with_meta.get(key, 0)
            scored_values = cell_scored.get(key, [])
            reasons = dict(cell_reasons.get(key, {}))
            total_with_meta += with_meta
            all_signed.extend(scored_values)
            for reason, count in reasons.items():
                overall_reasons[reason] += count
            beat, _beat_tol, tie, lose, beat_ex_ties = _outcome_counts(scored_values)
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
                    unavailable_reasons=reasons,
                    tie_close_games=tie,
                    lose_close_games=lose,
                    beat_rate_excluding_ties=beat_ex_ties,
                    entry_anchor=_anchor_label(cell_anchors.get(key, set())),
                )
            )

    beat_total, _beat_tol, tie_total, lose_total, beat_ex_ties_total = _outcome_counts(
        all_signed
    )
    entry_anchor = (
        _anchor_label(set().union(*cell_anchors.values()) if cell_anchors else set())
        or "earliest_snapshot"
    )
    return ClvReport(
        cells=tuple(cells),
        games_with_meta=total_with_meta,
        games_scored=len(all_signed),
        beat_close_games=beat_total,
        beat_close_rate=(beat_total / len(all_signed)) if all_signed else None,
        mean_signed_clv=(fmean(all_signed)) if all_signed else None,
        unavailable_reasons=dict(overall_reasons),
        tie_close_games=tie_total,
        lose_close_games=lose_total,
        beat_rate_excluding_ties=beat_ex_ties_total,
        entry_anchor=entry_anchor,
    )


def report_to_dict(report: ClvReport) -> dict[str, object]:
    return {
        "games_with_meta": report.games_with_meta,
        "games_scored": report.games_scored,
        "beat_close_games": report.beat_close_games,
        "beat_close_rate": report.beat_close_rate,
        "tie_close_games": report.tie_close_games,
        "lose_close_games": report.lose_close_games,
        "beat_rate_excluding_ties": report.beat_rate_excluding_ties,
        "entry_anchor": report.entry_anchor,
        "mean_signed_clv": report.mean_signed_clv,
        "unavailable_reasons": report.unavailable_reasons,
        "cells": [asdict(cell) for cell in report.cells],
    }
