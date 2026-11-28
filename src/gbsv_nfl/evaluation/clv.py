"""Strict same-book, two-sided closing-line-value calculations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from gbsv_nfl.canonical.clock import ensure_utc
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.pricing.odds import proportional_no_vig
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side

SelectionSide = Literal["home", "away", "over", "under"]
ClvOutcome = Literal["beat", "tie", "lose"]
EntryAnchor = Literal["decision_time", "earliest_snapshot"]
# Probabilities closer than this are an unchanged price (tie), not a beat or a loss.
TIE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class ClvResult:
    available: bool
    reason: str | None
    bookmaker: str
    segment: str
    market: str
    selection_side: SelectionSide
    open_timestamp_utc: str | None = None
    close_timestamp_utc: str | None = None
    line: float | None = None
    open_no_vig_probability: float | None = None
    close_no_vig_probability: float | None = None
    signed_clv: float | None = None
    beat_close: bool | None = None
    clv_outcome: ClvOutcome | None = None
    entry_anchor: EntryAnchor | None = None


def clv_outcome(signed: float) -> ClvOutcome:
    """Beat / tie / lose. An unchanged closing price is a tie, not a missed beat."""
    if signed > TIE_TOLERANCE:
        return "beat"
    if signed < -TIE_TOLERANCE:
        return "lose"
    return "tie"


def same_book_two_sided_clv(
    observations: Sequence[OddsObservation],
    *,
    game_id: str,
    segment: Segment,
    market: Market,
    bookmaker: str,
    home_team_id: str,
    away_team_id: str,
    kickoff_utc: datetime,
    selection_side: SelectionSide,
    entry_as_of_utc: datetime | None = None,
) -> ClvResult:
    """Compute probability CLV only from two distinct comparable same-book prints.

    The entry price is the price available when the pick was made: with
    ``entry_as_of_utc`` it is the latest complete two-sided snapshot at or before that
    decision time (``entry_anchor="decision_time"``). Without it, the earliest captured
    snapshot is used (``"earliest_snapshot"``, legacy), which measures the market's
    drift rather than the pick. The close is the last complete snapshot before kickoff.

    Both entry and closing snapshots must quote both sides at the same line. A changed
    spread/total line is not converted to probability-equivalent value; that requires a
    separate line-value model and is reported unavailable instead of being assumed.
    """
    expected_sides = _market_sides(market)
    if selection_side not in expected_sides:
        raise ValueError(
            f"selection_side={selection_side!r} is invalid for market={market.value}"
        )
    snapshots: dict[datetime, dict[SideKey, OddsObservation]] = {}
    for observation in observations:
        if observation.game_id != game_id:
            continue
        if observation.segment is not segment or observation.market is not market:
            continue
        if observation.bookmaker != bookmaker:
            continue
        if not is_pre_event_available(
            observation,
            as_of_utc=kickoff_utc,
            kickoff_utc=kickoff_utc,
        ):
            continue
        side = classify_quote_side(
            observation,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
        )
        if side not in expected_sides:
            continue
        snapshots.setdefault(observation.provider_timestamp_utc, {})[side] = observation

    complete = [
        (timestamp, snapshot)
        for timestamp, snapshot in sorted(snapshots.items())
        if all(side in snapshot for side in expected_sides)
        and _comparable_lines(snapshot, expected_sides, market)
    ]
    if len(complete) < 2:
        return _unavailable(
            bookmaker,
            segment,
            market,
            selection_side,
            "fewer than two complete same-book two-sided pre-kickoff snapshots",
        )
    anchor: EntryAnchor = "earliest_snapshot"
    if entry_as_of_utc is None:
        open_timestamp, opening = complete[0]
    else:
        anchor = "decision_time"
        entry_at = ensure_utc(entry_as_of_utc, "entry_as_of_utc")
        # The entry snapshot must have been locally observable at the decision time
        # (provider AND ingestion/availability <= decision), not merely carry an older
        # provider timestamp; the close keeps the kickoff availability cutoff.
        at_or_before = [
            (timestamp, snapshot)
            for timestamp, snapshot in complete
            if timestamp <= entry_at
            and all(
                is_pre_event_available(quote, as_of_utc=entry_at, kickoff_utc=kickoff_utc)
                for quote in snapshot.values()
            )
        ]
        if not at_or_before:
            return _unavailable(
                bookmaker,
                segment,
                market,
                selection_side,
                "no complete same-book two-sided snapshot at or before the decision time",
            )
        open_timestamp, opening = at_or_before[-1]
    close_timestamp, closing = complete[-1]
    if close_timestamp <= open_timestamp:
        return _unavailable(
            bookmaker,
            segment,
            market,
            selection_side,
            "fewer than two complete same-book two-sided pre-kickoff snapshots "
            "(no snapshot after the decision time)",
        )
    open_line = _primary_line(opening, expected_sides, market)
    close_line = _primary_line(closing, expected_sides, market)
    if open_line != close_line:
        return _unavailable(
            bookmaker,
            segment,
            market,
            selection_side,
            f"line changed from {open_line} to {close_line}; no line-value equivalence assumed",
        )

    primary, secondary = expected_sides
    open_probabilities = proportional_no_vig(
        (opening[primary].decimal_price, opening[secondary].decimal_price)
    )
    close_probabilities = proportional_no_vig(
        (closing[primary].decimal_price, closing[secondary].decimal_price)
    )
    selected_index = 0 if selection_side == primary else 1
    open_probability = open_probabilities[selected_index]
    close_probability = close_probabilities[selected_index]
    signed = close_probability - open_probability
    return ClvResult(
        available=True,
        reason=None,
        bookmaker=bookmaker,
        segment=segment.value,
        market=market.value,
        selection_side=selection_side,
        open_timestamp_utc=open_timestamp.isoformat(),
        close_timestamp_utc=close_timestamp.isoformat(),
        line=open_line,
        open_no_vig_probability=open_probability,
        close_no_vig_probability=close_probability,
        signed_clv=signed,
        # Pre-registered definition (matches models/quality.py): strictly positive.
        beat_close=signed > 0.0,
        clv_outcome=clv_outcome(signed),
        entry_anchor=anchor,
    )


def _market_sides(market: Market) -> tuple[SideKey, SideKey]:
    if market in {Market.MONEYLINE, Market.SPREAD}:
        return "home", "away"
    return "over", "under"


def _comparable_lines(
    snapshot: dict[SideKey, OddsObservation],
    sides: tuple[SideKey, SideKey],
    market: Market,
) -> bool:
    first, second = (snapshot[side].line for side in sides)
    if market is Market.MONEYLINE:
        return first is None and second is None
    if first is None or second is None:
        return False
    if market is Market.SPREAD:
        return abs(first + second) <= 1e-9
    return abs(first - second) <= 1e-9


def _primary_line(
    snapshot: dict[SideKey, OddsObservation],
    sides: tuple[SideKey, SideKey],
    market: Market,
) -> float | None:
    if market is Market.MONEYLINE:
        return None
    return snapshot[sides[0]].line


def _unavailable(
    bookmaker: str,
    segment: Segment,
    market: Market,
    selection_side: SelectionSide,
    reason: str,
) -> ClvResult:
    return ClvResult(
        available=False,
        reason=reason,
        bookmaker=bookmaker,
        segment=segment.value,
        market=market.value,
        selection_side=selection_side,
    )
